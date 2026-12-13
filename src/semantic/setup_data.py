from pathlib import Path
import sys
import time
import json
import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
LOG = HERE / "logs"
sys.path.insert(0, str(HERE.parent / "cangen"))
import graph as g
from graph import H, CACHE, F, AlternatingLeastSquares


def folder(h):
    assert h == 0
    p = CACHE / f"rank_{h}"
    p.mkdir(exist_ok=True)
    return p


def norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def build(h):
    start = -(h + 6) * H
    clock = time.monotonic()
    path = folder(h)
    n = 0
    with threadpool_limits(1), (path / "markets.jsonl").open("w") as f:
        for j, (raw, rows) in enumerate(g.load(h)):
            snap = g.snapshot(raw, 0, start)
            if snap is None:
                continue
            people, items, loc, X = snap
            if len(items) < 64 or len(people) < 32:
                continue
            assert all(start <= r[2] < start + 6 * H for r in rows)
            Q, _, _, ban = g.context(rows, items, people)
            model = AlternatingLeastSquares(
                factors=32, iterations=6, regularization=0.1, num_threads=2, random_state=42
            )
            model.fit(X * 10, show_progress=False)
            emb = norm(model.item_factors)
            pop = np.asarray(X.getnnz(axis=0), dtype=F)
            # One item -> user -> item aggregation of ALS vectors.
            smooth = norm(X.T @ norm(X @ emb))
            np.savez(
                path / f"{j}.npz",
                items=items,
                loc=loc,
                pop=pop,
                emb=emb,
                smooth=smooth,
                indptr=Q.indptr,
                indices=Q.indices,
                vals=Q.data,
            )
            queries = [(u, a, t, l, sorted(b)) for (u, a, t, l, _), b in zip(rows, ban)]
            f.write(json.dumps([j, queries]) + "\n")
            n += len(rows)
            if j < 3 or j % 100 == 99:
                print(h, j, n, round(time.monotonic() - clock, 1), flush=True)
    print("done", h, n, round(time.monotonic() - clock, 1), flush=True)
