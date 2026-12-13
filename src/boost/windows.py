"""Fit static graphs before the window and refresh hourly using only completed hours."""

from pathlib import Path
import sys
import time
import json
import duckdb
import numpy as np
from collections import defaultdict
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
E = HERE.parent
sys.path[:0] = [str(E / "ranking"), str(E / "refine")]
from paths import H, CACHE, folder
import graph as g
import contextual
import setup_data
import retrieve
import events
import live
import ranks
import pool
from compare import timeline
from scipy import sparse

EARLY = (0,)


def graphs(h):
    cut = -(h + 6) * H
    path = CACHE / f"cg_{h}"

    def emit(f, batch, d):
        for k, r in enumerate(batch):
            f.write(
                json.dumps(
                    dict(u=r[0], a=r[1], **{s: v[k] for s, v in d.items()}), separators=(",", ":")
                )
                + "\n"
            )

    start = time.monotonic()
    with (
        threadpool_limits(1, user_api="blas"),
        (path / "static.jsonl").open("w") as f,
        (path / "hourly.jsonl").open("w") as hour,
        (path / "context.jsonl").open("w") as context,
    ):
        for j, (raw, rows) in enumerate(g.load(h)):
            batches = defaultdict(list)
            for row in rows:
                part = (row[2] - cut) // H
                assert 0 <= part < 6
                batches[part].append(row)
            # Срез 0 нужен для статических соседей даже без запросов в первом часу.
            # Для остальных срезов берём только часы, завершившиеся к началу данного часа.
            for part in sorted(set(batches) | {0}):
                snap = g.snapshot(raw, part, cut + part * H)
                if snap is None:
                    continue
                people, items, loc, x = snap
                if part == 0:
                    q, a, users, ban = g.context(rows, items, people)
                    anchor = sparse.csr_matrix(
                        (np.ones((a >= 0).sum(), g.F), (np.flatnonzero(a >= 0), a[a >= 0])),
                        shape=q.shape,
                    )
                    norm = np.sqrt(np.asarray(x.power(2).sum(axis=1)).ravel() + 1)
                    pop = np.asarray(x.getnnz(axis=0), dtype=g.F)
                    mat = g.scaled(
                        g.remove_self(anchor @ x.T, users).multiply((1 / norm)[None, :]) @ x,
                        1 / (pop + 5) ** 0.35,
                    )
                    emit(
                        f,
                        rows,
                        dict(
                            als=g.als(x, q, items, ban), anchor=list(g.candidates(mat, items, ban))
                        ),
                    )
                if part in batches:
                    batch = batches[part]
                    emit(hour, batch, g.generate(snap, batch, True))
                    emit(context, batch, contextual.build_sources(snap, batch))
            if j % 100 == 0:
                print(h, "graphs", j, time.monotonic() - start, flush=True)
    print("done graphs", h, time.monotonic() - start, flush=True)


def embeddings(h):
    setup_data.build(h)
    p = folder(h)
    with threadpool_limits(1), (p / "sources.jsonl").open("w") as f:
        for line in (p / "markets.jsonl").open():
            j, rows = json.loads(line)
            d = dict(np.load(p / f"{j}.npz"))
            retrieve.write_market(f, rows, d, {"graph": d["smooth"]})
    events.extract(h)
    live.build(h)


def base(h):
    p = folder(h)
    db = duckdb.connect(config={"threads": 3, "memory_limit": "2GB"})
    ev = dict(
        db.execute(
            f"SELECT (u,m,r),list((i,t,e) ORDER BY t,i,e) FROM '{CACHE}/{h}/profiles.parquet' GROUP BY 1"
        ).fetchall()
    )
    ctx = {
        (u, a): (t, m, r)
        for u, a, t, m, r in db.execute(
            f"SELECT u,a,t,m,r FROM '{CACHE}/{h}/queries.parquet'"
        ).fetchall()
    }
    db.close()
    raw = [
        ranks.indexed(CACHE / f"cg_{h}/{mode}.jsonl") for mode in ("hourly", "context", "static")
    ]
    auto = {
        (u, a): ids
        for u, a, n, ids, score in map(json.loads, (CACHE / f"neural_{h}/auto8.jsonl").open())
    }
    with (p / "base.jsonl").open("w") as f:
        for u, a, n, long, _ in map(json.loads, (CACHE / f"neural_{h}/long.jsonl").open()):
            t, m, r = ctx.pop((u, a))
            alt, _, blocked = timeline(ev.get((u, m, r), ()), t, a)
            seen = set(alt)
            hourly, context, static = [json.loads(d.pop((u, a), b"{}")) for d in raw]
            sources = [
                long[len(alt) : n],
                hourly.get("user", []),
                hourly.get("rp3", []),
                auto.pop((u, a), []),
                static.get("als", []),
                context.get("live_bm", []),
                context.get("intent", []),
            ]
            # Складываем обратные ранги, так как шкалы источников различаются.
            # Добавка 20 сглаживает отрыв первых позиций. Возвраты оцениваются отдельно.
            votes = {}
            for src in sources:
                assert not blocked.intersection(src)
                for k, i in enumerate((v for v in src if v not in seen), 1):
                    votes[i] = votes.get(i, 0) + 1 / (20 + k)
            f.write(
                json.dumps(
                    [u, a, list(votes), list(votes.values()), alt, long, False, False],
                    separators=(",", ":"),
                )
                + "\n"
            )
    assert not ctx


if __name__ == "__main__":
    h = int(sys.argv[1])
    assert h in EARLY
    for func in (graphs, embeddings, base, pool.run, ranks.run)[
        int(sys.argv[2]) if len(sys.argv) > 2 else 0 :
    ]:
        print("stage", func.__module__, func.__name__, h, time.ctime(), flush=True)
        func(h)
