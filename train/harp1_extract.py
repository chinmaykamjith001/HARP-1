"""HARP-1 feature extraction: frozen DINOv3 ViT-H+/16 at 256 px.

Saves, per image: class token, mean patch token, and all 256 patch tokens (fp16).
Run from C:\\Users\\ckamjith\\Downloads\\HARP-1 (same folder as pool_labels).

  python harp1_extract.py --hri-dir "<folder with the HRI-Objects photos>"
  python harp1_extract.py --pool-only            (skip the HRI photos)
  python harp1_extract.py --hri-only --hri-dir "<First 50 folder>" --out features_dev
  python harp1_extract.py --flip                 (also extract a mirrored view)
"""
import argparse, os, sys
import numpy as np, pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoImageProcessor, AutoModel

MODEL = "facebook/dinov3-vith16plus-pretrain-lvd1689m"
SIDE = 256
PAD = (124, 116, 104)  # about the ImageNet mean colour, so padding is ~0 after normalising
EXT = {".jpg", ".jpeg", ".png", ".webp"}


def load_square(path, flip=False):
    """Long side -> 256, keep aspect, pad to 256x256."""
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = SIDE / max(w, h)
    im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
    if flip:
        im = im.transpose(Image.FLIP_LEFT_RIGHT)
    canvas = Image.new("RGB", (SIDE, SIDE), PAD)
    canvas.paste(im, ((SIDE - im.size[0]) // 2, (SIDE - im.size[1]) // 2))
    return canvas


class DS(Dataset):
    """Module-level so Windows worker processes can pickle it."""

    def __init__(self, items, flip):
        self.items, self.flip, self.proc = items, flip, None

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        if self.proc is None:
            self.proc = AutoImageProcessor.from_pretrained(MODEL)
        im = load_square(self.items[i][1], self.flip)
        return self.proc(images=im, size={"height": SIDE, "width": SIDE}, return_tensors="pt")["pixel_values"][0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=r"pool_labels\labels.csv")
    ap.add_argument("--pool-root", default=r"C:\Users\ckamjith\Downloads\handover_image_sources")
    ap.add_argument("--hri-dir", default=None)
    ap.add_argument("--pool-only", action="store_true")
    ap.add_argument("--hri-only", action="store_true", help="skip the pool, extract only --hri-dir")
    ap.add_argument("--flip", action="store_true", help="also extract mirrored views")
    ap.add_argument("--out", default="features")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16", help="compute precision (fp16 gave NaN)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="only the first N images per set (quick test)")
    a = ap.parse_args()

    if not torch.cuda.is_available():
        sys.exit("CUDA not available - check the torch install.")
    os.makedirs(a.out, exist_ok=True)

    # ---- what to extract
    sets = {}
    lab = pd.read_csv(a.labels) if not a.hri_only else None
    if not a.hri_only:
        sets["pool"] = [(k, os.path.join(a.pool_root, *k.split("/"))) for k in lab["key"]]
    if a.hri_dir and not a.pool_only:
        fs = sorted(f for f in os.listdir(a.hri_dir) if os.path.splitext(f)[1].lower() in EXT)
        sets["hri"] = [(f, os.path.join(a.hri_dir, f)) for f in fs]
    if a.limit:
        sets = {k: v[: a.limit] for k, v in sets.items()}
    for name, items in sets.items():
        missing = [p for _, p in items if not os.path.exists(p)]
        if missing:
            sys.exit(f"{name}: {len(missing)} files missing, e.g. {missing[0]}")
        print(f"{name}: {len(items)} images")

    DT = torch.bfloat16 if a.dtype == "bf16" else torch.float32
    model = AutoModel.from_pretrained(MODEL, torch_dtype=DT).cuda().eval()
    n_reg = getattr(model.config, "num_register_tokens", 4)
    n_patch = (SIDE // 16) ** 2
    dim = model.config.hidden_size
    print(f"registers={n_reg} patches={n_patch} dim={dim}")

    for name, items in sets.items():
        for flip in ([False, True] if a.flip else [False]):
            tag = f"{name}{'_flip' if flip else ''}"
            n = len(items)
            cls_a = np.lib.format.open_memmap(f"{a.out}/{tag}_cls.npy", "w+", np.float16, (n, dim))
            mean_a = np.lib.format.open_memmap(f"{a.out}/{tag}_mean.npy", "w+", np.float16, (n, dim))
            pat_a = np.lib.format.open_memmap(f"{a.out}/{tag}_patches.npy", "w+", np.float16, (n, n_patch, dim))
            dl = DataLoader(DS(items, flip), batch_size=a.batch, num_workers=a.workers)
            r = 0
            with torch.inference_mode():
                for bi, px in enumerate(dl):
                    assert px.shape[1:] == (3, SIDE, SIDE), f"unexpected pixel shape {tuple(px.shape)}"
                    h = model(pixel_values=px.cuda().to(DT)).last_hidden_state
                    if not torch.isfinite(h).all():
                        sys.exit(f"NaN/inf in batch {bi} with --dtype {a.dtype}. Try --dtype fp32.")
                    assert h.shape[1] == 1 + n_reg + n_patch, f"unexpected token count {h.shape[1]}"
                    cls = h[:, 0]
                    pat = h[:, 1 + n_reg:]
                    b = h.shape[0]
                    c16, m16, p16 = (t.float().to(torch.float16).cpu().numpy() for t in (cls, pat.float().mean(1), pat))
                    if not (np.isfinite(c16).all() and np.isfinite(m16).all() and np.isfinite(p16).all()):
                        sys.exit(f"values too large for fp16 storage in batch {bi}")
                    cls_a[r:r + b], mean_a[r:r + b], pat_a[r:r + b] = c16, m16, p16
                    r += b
                    if bi % 20 == 0:
                        print(f"{tag}: {r}/{n}", flush=True)
            for m in (cls_a, mean_a, pat_a):
                m.flush()
            pd.DataFrame({"row": range(n), "id": [k for k, _ in items], "path": [p for _, p in items]}).to_csv(
                f"{a.out}/{tag}_index.csv", index=False)
            print(f"{tag}: done")


if __name__ == "__main__":
    main()
