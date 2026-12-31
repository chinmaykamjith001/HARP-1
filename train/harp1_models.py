"""HARP-1 heads. Shared by harp1_train.py and harp1_eval_test.py."""
import torch
import torch.nn as nn

N_AUX = 5  # sharp, heavy, fragile, hot, other


class Pooled(nn.Module):
    """MLP on [class token, mean patch token]."""

    def __init__(self, d=1280, hid=512, p=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, hid), nn.GELU(),
                                 nn.Dropout(p), nn.Linear(hid, 1 + N_AUX))

    def forward(self, cls, mean, patches=None):
        return self.net(torch.cat([cls, mean], -1))


class AttnPool(nn.Module):
    """One learned query attends over the patch tokens; concatenated with the class token."""

    def __init__(self, d=1280, k=384, heads=6, hid=512, p=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.proj = nn.Linear(d, k)
        self.cproj = nn.Linear(d, k)
        self.q = nn.Parameter(torch.randn(1, 1, k) * 0.02)
        self.attn = nn.MultiheadAttention(k, heads, batch_first=True, dropout=p)
        self.mlp = nn.Sequential(nn.LayerNorm(2 * k), nn.Linear(2 * k, hid), nn.GELU(),
                                 nn.Dropout(0.2), nn.Linear(hid, 1 + N_AUX))

    def forward(self, cls, mean, patches):
        x = self.proj(self.norm(patches))
        o, _ = self.attn(self.q.expand(x.shape[0], -1, -1), x, x, need_weights=False)
        return self.mlp(torch.cat([o[:, 0], self.cproj(self.norm(cls))], -1))


def build(head):
    return {"pooled": Pooled, "attn": AttnPool}[head]()


def risk(out):
    """Raw network output -> risk in 0..100."""
    return torch.sigmoid(out[:, 0]) * 100.0
