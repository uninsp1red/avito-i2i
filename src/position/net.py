"""DeepFM with shared embeddings for the linear, pairwise and neural components."""

import torch
import numpy as np
from torch import nn

torch.set_num_threads(3)
SIZES = [2048, 512, 8192, 2, 4, 8, 2, 8]
D = 4


def cats(df):
    # Fixed hashing, no vocabulary or target encoding fitted on evaluation rows.
    a = [df[k].to_numpy(dtype=np.int64) % n for k, n in zip(["qcat", "qregion", "qloc"], SIZES)]
    a.extend(
        [
            df.same_loc,
            df.last_type + 1,
            df.views.clip(0, 7),
            df.favorites.gt(0),
            df.breadth.clip(0, 7),
        ]
    )
    c = np.stack(a, 1).astype("int64")
    assert ((c >= 0) & (c < np.array(SIZES))).all()
    return torch.from_numpy(c + np.cumsum([0] + SIZES[:-1]))


def numeric(df, names, stats=None):
    x = torch.from_numpy(np.ascontiguousarray(df[names].values, dtype="float32"))
    x = x.sign() * x.abs().log1p()
    if stats is None:
        sd, mu = torch.std_mean(x, dim=0)
        stats = (mu, sd.clamp_min(0.05))
    return x.sub_(stats[0]).div_(stats[1]).clamp_(-6, 6), stats


class RankNet(nn.Module):
    def __init__(self, n):
        super().__init__()

        self.emb = nn.Embedding(sum(SIZES), D)
        nn.init.normal_(self.emb.weight, std=0.05)
        size = n + len(SIZES) * D
        self.deep = nn.Sequential(
            nn.Linear(size, 64), nn.SiLU(), nn.Dropout(0.1), nn.Linear(64, 32), nn.SiLU()
        )

        self.linear = nn.Linear(n, 1)
        self.bias = nn.Embedding(sum(SIZES), 1)
        nn.init.zeros_(self.bias.weight)
        self.v = nn.Parameter(torch.randn(n, D) * 0.01)
        self.out = nn.Linear(32, 1)

    def forward(self, x, c):
        e = self.emb(c)
        x0 = torch.cat((x, e.flatten(1)), 1)
        d = self.deep(x0)

        # FM over numeric and categorical fields, categorical embeddings shared with DNN.
        # Квадрат суммы минус сумма квадратов учитывает каждую пару дважды.
        # Множитель 0,5 ниже оставляет один вклад на пару без явного перебора.
        pair = (x @ self.v + e.sum(1)).square() - x.square() @ self.v.square() - e.square().sum(1)
        z = self.linear(x) + self.bias(c).sum(1) + 0.5 * pair.sum(1, keepdim=True) + self.out(d)
        return z.flatten()
