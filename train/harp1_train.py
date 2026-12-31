"""Train a HARP-1 head on frozen DINOv3 features. Never reads the test ratings.

  python harp1_train.py --head pooled
  python harp1_train.py --head attn
Run from C:\\Users\\ckamjith\\Downloads\\HARP-1.
"""
import argparse, os, sys, json
import numpy as np, pandas as pd, torch
import harp1_models as M

SUB = ["sharp_mean", "heavy_mean", "fragile_mean", "hot_mean", "other_mean"]


def rank_corr(a, b):
    a, b = pd.Series(np.asarray(a, float)).rank(), pd.Series(np.asarray(b, float)).rank()
    return float(np.corrcoef(a, b)[0, 1])


def make_split(lab, seed=0, frac=0.10):
    """Stratified by source and score bin, same split for every head and every run."""
    bins = pd.cut(lab.risk_mean, [-1, 10, 20, 30, 50, 101], labels=False)
    rng = np.random.default_rng(seed)
    val = np.zeros(len(lab), bool)
    for _, g in lab.groupby([lab.source, bins]):
        idx = g.index.to_numpy().copy()
        rng.shuffle(idx)
        val[idx[: max(1, int(round(len(idx) * frac)))]] = True
    return np.where(val, "val", "train")


def load_feats(d, tag, need_patches):
    cls = np.load(f"{d}/{tag}_cls.npy").astype(np.float32)
    mean = np.load(f"{d}/{tag}_mean.npy").astype(np.float32)
    P = np.load(f"{d}/{tag}_patches.npy", mmap_mode="r") if need_patches else None
    return cls, mean, P


def batch(cls, mean, P, idx, dev):
    idx = np.sort(idx)
    c = torch.from_numpy(cls[idx]).to(dev)
    m = torch.from_numpy(mean[idx]).to(dev)
    p = torch.from_numpy(np.ascontiguousarray(P[idx])).to(dev).float() if P is not None else None
    return idx, c, m, p


@torch.no_grad()
def predict(model, cls, mean, P, rows, dev, bs=256):
    model.eval()
    out = []
    for i in range(0, len(rows), bs):
        _, c, m, p = batch(cls, mean, P, rows[i:i + bs], dev)
        out.append(M.risk(model(c, m, p)).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", choices=["pooled", "attn"], default="pooled")
    ap.add_argument("--feat", default="features")
    ap.add_argument("--hri", default="features_hri")
    ap.add_argument("--labels", default=os.path.join("pool_labels", "labels.csv"))
    ap.add_argument("--dev-targets", default="hri_dev_targets.csv")
    ap.add_argument("--out", default="heads")
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--aux-weight", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=0)
    ap.add_argument("--patience", type=int, default=12)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    attn = a.head == "attn"
    epochs = a.epochs or (30 if attn else 60)
    lr = a.lr or (5e-4 if attn else 1e-3)
    bs = 128 if attn else 256

    # ---- data + sanity checks
    lab = pd.read_csv(a.labels)
    idx_pool = pd.read_csv(f"{a.feat}/pool_index.csv")
    if list(idx_pool["id"]) != list(lab["key"]):
        sys.exit("pool_index.csv does not match labels.csv (different keys or order).")
    cls, mean, P = load_feats(a.feat, "pool", attn)
    n = len(lab)
    assert cls.shape == (n, 1280) and mean.shape == (n, 1280), (cls.shape, mean.shape)
    if P is not None:
        assert P.shape == (n, 256, 1280), P.shape
    bad = ~np.isfinite(cls).all(1) | ~np.isfinite(mean).all(1) | (np.abs(cls).sum(1) == 0)
    if bad.any():
        sys.exit(f"{bad.sum()} pool rows have NaN or all-zero features, e.g. row {np.where(bad)[0][0]}")
    if P is not None:
        for r in np.random.default_rng(0).choice(n, 200, replace=False):
            if not np.isfinite(P[r]).all() or np.abs(P[r]).sum() == 0:
                sys.exit(f"patch features look broken at row {r}")
    print(f"features ok: {n} rows")

    y = lab.risk_mean.to_numpy(np.float32) / 100.0
    aux = lab[SUB].to_numpy(np.float32) / 100.0
    assert y.max() <= 1 and aux.max() <= 1.001, "labels are not on a 0-100 scale"
    split = make_split(lab)
    pd.DataFrame({"key": lab.key, "split": split}).to_csv(f"{a.out}/split.csv", index=False)
    tr, va = np.where(split == "train")[0], np.where(split == "val")[0]
    print(f"train {len(tr)}  val {len(va)}  val>=50: {(lab.risk_mean.iloc[va] >= 50).sum()}")

    # dev HRI images (sanity check only, never used to pick epochs or heads)
    hi = pd.read_csv(f"{a.hri}/hri_index.csv")
    dt = pd.read_csv(a.dev_targets)
    rows = [int(hi.index[hi.id == f][0]) for f in dt.new_name]
    hcls, hmean, hP = load_feats(a.hri, "hri", attn)

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    model = M.build(a.head).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    steps = epochs * int(np.ceil(len(tr) / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    huber = torch.nn.HuberLoss(delta=0.1)
    best, best_state, bad_ep = (-9, 9e9), None, 0

    for ep in range(epochs):
        model.train()
        perm = rng.permutation(tr)
        tot = 0.0
        for i in range(0, len(perm), bs):
            ids, c, m, p = batch(cls, mean, P, perm[i:i + bs], dev)
            if p is not None:  # patch dropout: random 75% of the patches
                p = p[:, torch.randperm(256, device=dev)[:192]]
            out = model(c, m, p)
            yt = torch.from_numpy(y[ids]).to(dev)
            loss = huber(torch.sigmoid(out[:, 0]), yt)
            if a.aux_weight > 0:
                loss = loss + a.aux_weight * huber(torch.sigmoid(out[:, 1:]), torch.from_numpy(aux[ids]).to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(ids)
        pv = predict(model, cls, mean, P, va, dev)
        rho = rank_corr(pv, y[va])
        mae = float(np.abs(pv - y[va] * 100).mean())
        print(f"ep {ep + 1:3d}  loss {tot / len(tr):.4f}  val rho {rho:.3f}  val MAE {mae:.2f}", flush=True)
        if (rho, -mae) > (best[0], -best[1]):
            best, bad_ep = (rho, mae), 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad_ep += 1
            if bad_ep >= a.patience:
                print("early stop")
                break

    model.load_state_dict(best_state)
    tag = f"{a.head}_seed{a.seed}"
    torch.save({"head": a.head, "state": best_state, "val_rho": best[0], "val_mae": best[1]}, f"{a.out}/{tag}.pt")
    pv = predict(model, cls, mean, P, va, dev)
    pd.DataFrame({"key": lab.key.iloc[va].values, "haiku": y[va] * 100, "pred": pv}).to_csv(f"{a.out}/{tag}_val.csv", index=False)

    pd_ = predict(model, hcls, hmean, hP, np.array(rows), dev)
    d = dt.assign(pred=pd_)
    d.to_csv(f"{a.out}/{tag}_dev_preds.csv", index=False)
    o = d.groupby("obj").agg(pred=("pred", "mean"), human=("human", "first"))
    print(f"\nBEST  val rho vs Haiku {best[0]:.3f}  MAE {best[1]:.2f}")
    print(f"dev ({len(o)} objects) rho vs humans {rank_corr(o.pred, o.human):.3f}  (sanity check only; n is small)")
    print(f"dev mean pred {o.pred.mean():.1f}  mean human {o.human.mean():.1f}")
    print(f"saved {a.out}/{tag}.pt")


if __name__ == "__main__":
    main()
