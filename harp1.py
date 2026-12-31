"""HARP-1: image of one object -> hazard risk score 0-100 (risk of a robot handing it to a person).

  python harp1.py photo1.jpg photo2.png
  python harp1.py --loop            (stays loaded; type image paths one at a time)
  from harp1 import HARP1; m = HARP1(); m.score(["a.jpg"])

Needs: torch, transformers, pillow, and access to the gated DINOv3 weights
(accept the license at huggingface.co/facebook/dinov3-vith16plus-pretrain-lvd1689m, then `hf auth login`).
Built with DINOv3.
"""
import os, sys
import torch, torch.nn as nn
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

BACKBONE = "facebook/dinov3-vith16plus-pretrain-lvd1689m"
SIDE, PAD, N_REG = 256, (124, 116, 104), 4
HERE = os.path.dirname(os.path.abspath(__file__))
# optional straight-line correction, fitted on 41 dev objects (prediction -> human mean); does not change rankings
CAL = {"slope": 0.9636043932762608, "intercept": 9.990417555001779}


class Head(nn.Module):  # MLP on [class token, mean patch token]
    def __init__(self, d=1280, hid=512):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, hid), nn.GELU(),
                                 nn.Dropout(0.2), nn.Linear(hid, 6))  # output 0 = risk, 1-5 = training-only subscores

    def forward(self, cls, mean):
        return self.net(torch.cat([cls, mean], -1))


def load_square(path):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = SIDE / max(w, h)
    im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
    c = Image.new("RGB", (SIDE, SIDE), PAD)
    c.paste(im, ((SIDE - im.size[0]) // 2, (SIDE - im.size[1]) // 2))
    return c


class HARP1:
    def __init__(self, device=None):
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dt = torch.bfloat16 if self.dev == "cuda" else torch.float32  # fp16 gives NaN on this backbone
        self.proc = AutoImageProcessor.from_pretrained(BACKBONE)
        self.bb = AutoModel.from_pretrained(BACKBONE, torch_dtype=self.dt).to(self.dev).eval()
        ck = torch.load(os.path.join(HERE, "harp1_head.pt"), map_location="cpu", weights_only=True)
        self.head = Head().to(self.dev).eval()
        self.head.load_state_dict(ck["state"])
        self.cal = CAL

    @torch.inference_mode()
    def score(self, paths, calibrated=False, batch=16):
        out = []
        for i in range(0, len(paths), batch):
            ims = [load_square(p) for p in paths[i:i + batch]]
            x = self.proc(images=ims, size={"height": SIDE, "width": SIDE}, return_tensors="pt")["pixel_values"]
            h = self.bb(pixel_values=x.to(self.dev).to(self.dt)).last_hidden_state
            r = torch.sigmoid(self.head(h[:, 0].float(), h[:, 1 + N_REG:].float().mean(1))[:, 0]) * 100
            out += r.cpu().tolist()
        if calibrated:
            out = [min(100.0, max(0.0, self.cal["slope"] * v + self.cal["intercept"])) for v in out]
        return out


if __name__ == "__main__":
    args = sys.argv[1:]
    loop = "--loop" in args
    files = [a for a in args if a != "--loop"]
    if not files and not loop:
        sys.exit(__doc__)
    m = HARP1()

    def show(fs):
        for f, raw, cal in zip(fs, m.score(fs), m.score(fs, calibrated=True)):
            print(f"{f}: risk {raw:.1f}  (calibrated {cal:.1f})")

    if files:
        show(files)
    while loop:  # model stays loaded; paste an image path (or drag the file in), blank line to quit
        p = input("image path> ").strip().strip('"')
        if not p:
            break
        try:
            show([p])
        except Exception as e:
            print("could not score:", e)
