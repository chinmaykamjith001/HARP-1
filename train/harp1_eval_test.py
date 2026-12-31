"""FINAL evaluation on the 112 HRI test objects. Run it once, after you have picked the head.

  python harp1_eval_test.py --ckpt heads\\pooled_seed0.pt --confirm-final
Calibration (a straight line) is fitted on the dev objects only, never on the test objects.
"""
import argparse, sys, json
import numpy as np, pandas as pd, torch
import harp1_models as M
from harp1_train import rank_corr, load_feats, predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--hri", default="features_hri")
    ap.add_argument("--test-targets", default="hri_test_targets.csv")
    ap.add_argument("--dev-preds", default=None, help="default: <ckpt without .pt>_dev_preds.csv")
    ap.add_argument("--out", default="results")
    ap.add_argument("--confirm-final", action="store_true")
    a = ap.parse_args()
    if not a.confirm_final:
        sys.exit("This touches the frozen test set. Re-run with --confirm-final when you are done tuning.")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.ckpt, map_location="cpu")
    head = ck["head"]
    model = M.build(head).to(dev)
    model.load_state_dict(ck["state"])
    cls, mean, P = load_feats(a.hri, "hri", head == "attn")
    hi = pd.read_csv(f"{a.hri}/hri_index.csv")
    tt = pd.read_csv(a.test_targets)
    rows = np.array([int(hi.index[hi.id == f][0]) for f in tt.new_name])
    assert len(rows) == 112, f"expected 112 test images, got {len(rows)}"
    pred = predict(model, cls, mean, P, rows, dev)
    h = tt.human.to_numpy(float)

    # straight-line calibration fitted on dev objects (prediction -> human mean)
    dp = pd.read_csv(a.dev_preds or a.ckpt.replace(".pt", "_dev_preds.csv"))
    o = dp.groupby("obj").agg(pred=("pred", "mean"), human=("human", "first"))
    slope, icpt = np.polyfit(o.pred, o.human, 1)
    if slope <= 0:
        slope, icpt = 1.0, 0.0  # never flip the ranking
    cal = np.clip(slope * pred + icpt, 0, 100)

    rho = rank_corr(pred, h)
    rng = np.random.default_rng(0)
    bs = [rank_corr(pred[i], h[i]) for i in (rng.integers(0, len(h), len(h)) for _ in range(2000))]
    lo, hi_ = np.percentile(bs, [2.5, 97.5])
    res = {"n": len(h), "spearman": rho, "ci95": [lo, hi_], "pearson": float(np.corrcoef(pred, h)[0, 1]),
           "mae_raw": float(np.abs(pred - h).mean()), "mae_cal": float(np.abs(cal - h).mean()),
           "mean_human": float(h.mean()), "mean_pred_raw": float(pred.mean()), "mean_pred_cal": float(cal.mean()),
           "cal_slope": float(slope), "cal_intercept": float(icpt)}
    print(json.dumps(res, indent=1))
    print("\nby human score range (calibrated MAE):")
    for lo_, hi2 in [(0, 20), (20, 40), (40, 60), (60, 101)]:
        m = (h >= lo_) & (h < hi2)
        if m.any():
            print(f"  {lo_:3d}-{hi2 - 1 if hi2 < 101 else 100:3d}  n={m.sum():3d}  MAE {np.abs(cal[m] - h[m]).mean():5.1f}  mean pred {cal[m].mean():5.1f}  mean human {h[m].mean():5.1f}")
    import os
    os.makedirs(a.out, exist_ok=True)
    tag = os.path.basename(a.ckpt)[:-3]
    tt.assign(pred_raw=pred, pred_cal=cal).to_csv(f"{a.out}/{tag}_test_preds.csv", index=False)
    json.dump(res, open(f"{a.out}/{tag}_test_results.json", "w"), indent=1)
    print(f"\nsaved to {a.out}/")


if __name__ == "__main__":
    main()
