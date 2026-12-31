"""Time HARP-1 end to end: load image -> pad/resize -> DINOv3 H+ -> head -> score.

  python harp1_latency.py                       (GPU, bf16: batch 1 and batch 32)
  python harp1_latency.py --cpu                 (CPU, fp32, batch 1; slow, 10 images)
Close other GPU programs first. Uses 64 pool images.
"""
import argparse, os, time, statistics
import numpy as np, pandas as pd, torch
from transformers import AutoImageProcessor, AutoModel
import harp1_models as M
from harp1_extract import MODEL, SIDE, load_square


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join("heads", "pooled_seed1.pt"))
    ap.add_argument("--labels", default=os.path.join("pool_labels", "labels.csv"))
    ap.add_argument("--pool-root", default=r"C:\Users\ckamjith\Downloads\handover_image_sources")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    dev = "cpu" if a.cpu else "cuda"
    DT = torch.float32 if a.cpu else torch.bfloat16
    n_img = 10 if a.cpu else 64
    keys = pd.read_csv(a.labels).key.tolist()[:n_img]
    paths = [os.path.join(a.pool_root, *k.split("/")) for k in keys]
    proc = AutoImageProcessor.from_pretrained(MODEL)
    bb = AutoModel.from_pretrained(MODEL, torch_dtype=DT).to(dev).eval()
    ck = torch.load(a.ckpt, map_location="cpu")
    head = M.build(ck["head"]).to(dev).eval()
    head.load_state_dict(ck["state"])
    if ck["head"] != "pooled":
        raise SystemExit("this timing script is for the pooled head")

    def prep(ps):
        ims = [load_square(p) for p in ps]
        return proc(images=ims, size={"height": SIDE, "width": SIDE}, return_tensors="pt")["pixel_values"].to(dev).to(DT)

    @torch.inference_mode()
    def score(x):
        h = bb(pixel_values=x).last_hidden_state
        cls, mean = h[:, 0].float(), h[:, 5:].float().mean(1)
        return M.risk(head(cls, mean))

    def sync():
        if dev == "cuda":
            torch.cuda.synchronize()

    for bs in ([1] if a.cpu else [1, 32]):
        for _ in range(3):  # warm-up
            score(prep(paths[:bs])); sync()
        if dev == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t_all, t_model = [], []
        for i in range(0, len(paths) - bs + 1, bs):
            t0 = time.perf_counter(); x = prep(paths[i:i + bs]); sync(); t1 = time.perf_counter()
            score(x); sync(); t2 = time.perf_counter()
            t_all.append((t2 - t0) / bs); t_model.append((t2 - t1) / bs)
        med, p95 = statistics.median(t_all) * 1000, np.percentile(t_all, 95) * 1000
        mem = f", peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB" if dev == "cuda" else ""
        print(f"{dev} batch {bs:2d}: {med:7.1f} ms/image end-to-end (p95 {p95:.1f}), "
              f"model only {statistics.median(t_model) * 1000:.1f} ms, {1000 / med:.1f} images/s{mem}")
    print("\nreference: Haiku via API cost about $0.00014 per image in our labeling run (tokens measured, not latency)")


if __name__ == "__main__":
    main()
