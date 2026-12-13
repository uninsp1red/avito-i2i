"""Train on completed future-contact windows, search each frozen weekly market."""

from pathlib import Path
import json
import duckdb
import numpy as np
import torch
from torch import nn

B = Path(__file__).resolve().parent
C = B.parent / "cache"
L = B / "logs"
H = 3600000000
train_dates = [192, 144, 96]
test_dates = [48, 24]
assert min(train_dates) - 24 >= max(test_dates) + 6
torch.set_num_threads(3)
torch.manual_seed(42)
rng = np.random.default_rng(42)


class Towers(nn.Module):
    # Output consists of two scaled graph vectors and eight metadata dimensions.
    def __init__(self):
        super().__init__()

        def net(d):
            return nn.Sequential(nn.Linear(d, 32), nn.SiLU(), nn.Linear(32, 10))

        self.user = net(5)
        self.item = net(7)

    def forward(self, u, x, dots):
        a = self.user(u)[:, None, :]
        b = self.item(x)
        return (a[:, :, :2] * b[:, :, :2] * dots).sum(-1) + (a[:, :, 2:] * b[:, :, 2:]).sum(-1)


def norm(v):
    return v / max(np.linalg.norm(v), 1e-7)


def markets(h, train):
    db = duckdb.connect(config={"threads": 3})
    root = C / f"sid_{h}" if h in (48, 96) else C / f"rank_{h}"
    start = -(h + 6) * H
    assert (
        db.execute(f"select max(last_t) from '{C}/cg_{h}/graph.parquet' where part=0").fetchone()[0]
        < start
    )
    # Keep complete histories only within user and market, then strictly truncate for each anchor.
    hist = {
        (u, m, r): events
        for u, m, r, events in db.execute(f"""select u,m,r,list([i,t,e] order by t,i,e)
        from '{C}/{h}/profiles.parquet' group by u,m,r""").fetchall()
    }
    label = ",truth" if train else ""
    q = {
        (u, a): (m, r, v)
        for u, a, m, r, *v in db.execute(
            f"select u,a,m,r{label} from '{C}/{h}/queries.parquet'"
        ).fetchall()
    }
    stats = db.execute(
        f"""select i,views7,msg7,views24,fav24,msg24,first_age from '{C}/{h}/features.parquet' order by i"""
    ).fetchnumpy()
    print("loaded", h, len(q), flush=True)
    for j, rows in map(json.loads, (root / "markets.jsonl").open()):
        with np.load(root / f"{j}.npz") as dat:
            ids, emb, graph, pop = [dat[k] for k in ("items", "emb", "smooth", "pop")]
        ix = np.searchsorted(stats["i"], ids)
        assert np.array_equal(stats["i"][ix], ids)
        v, m, v1, f, c, age = [stats[k][ix].astype("float32") for k in list(stats)[1:]]
        x = np.stack(
            [
                np.log1p(pop) / 4,
                np.log1p(v) / 5,
                np.log1p(m),
                np.log1p(v1) / 4,
                np.log1p(f),
                np.log1p(c),
                10 * (m + 0.3) / (v + 12),
            ],
            1,
        ).astype("float32")
        lookup = {int(i): k for k, i in enumerate(ids)}

        def profiles():
            for u, a, t, l, ban in rows:
                assert start <= t < -h * H
                cat, region, truth = q[u, a]
                ordered = []
                seen = set()
                blocked = {a}
                for i, ts, e in hist.get((u, cat, region), ()):
                    if ts >= t:
                        break
                    seen.add(i)
                    if e == 2:
                        blocked.add(i)
                    if i in lookup:
                        ordered.append((lookup[i], (t - ts) / H, e))
                assert set(ban) == blocked
                recent = ordered[-40:]
                idx = [k for k, _, _ in recent]
                w = np.array([(1, 3, 1.5)[e] * 2 ** (-dt / 36) for _, dt, e in recent], np.float32)
                if a in lookup:
                    idx.append(lookup[a])
                    w = np.append(w, np.float32(2))
                p = norm(w @ emb[idx])
                g = norm(w @ graph[idx])
                ux = np.array(
                    [
                        1,
                        np.log1p(len(seen)) / 5,
                        sum(e == 1 for _, _, e in recent) / 5,
                        sum(e == 2 for _, _, e in recent) / 5,
                        sum(dt < 1 for _, dt, _ in recent) / 20,
                    ],
                    np.float32,
                )
                yield (u, a), ordered, len(seen), blocked, ux, p, g, truth

        yield ids, lookup, x, emb, graph, profiles()
    db.close()
