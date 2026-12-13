"""Small market-specific retrieval models. Zero is reserved for padding."""

import torch
from torch import nn
from torch.nn import functional as F


class AutoRec(nn.Module):
    """User AutoRec for implicit data with weighted reconstruction and denoising."""

    def __init__(self, n, d=32, drop=0.3):
        super().__init__()
        self.enc = nn.Embedding(n + 1, d, padding_idx=0)
        self.dec = nn.Linear(d, n + 1)
        self.drop = nn.Dropout(drop)
        nn.init.normal_(self.enc.weight, std=0.10)
        nn.init.zeros_(self.dec.bias)

    def encode(self, i, e):
        # Sparse multiplication by the encoder matrix; duplicate events accumulate.
        weights = torch.tensor([0.0, 1.0, 3.0, 1.0])[e]
        vec = (self.enc(i) * self.drop(weights).unsqueeze(-1)).sum(1)
        return torch.tanh(vec / weights.square().sum(1, keepdim=True).clamp_min(1).sqrt())

    def score(self, i, e):
        return self.dec(self.encode(i, e))

    def loss(self, i, e, negatives):
        # Exact weighted squared reconstruction via the decoder Gram matrix.
        # Avoid materializing a [batch, catalog] tensor and its gradient.
        h = self.encode(i, e)
        z = F.pad(h, (0, 1), value=1.0)
        w = torch.cat([self.dec.weight, self.dec.bias[:, None]], 1)
        all_squares = ((z @ (w.T @ w)) * z).sum(1)
        ids = i.sort(1).values
        distinct = (ids != F.pad(ids[:, :-1], (1, 0))) & (ids != 0)
        row, col = distinct.nonzero(as_tuple=True)
        pred = (z[row] * w[ids[row, col]]).sum(1)
        return all_squares.mean() + (40 * (pred - 1).square() - pred.square()).sum() / len(i)
