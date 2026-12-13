"""Incremental neighbours since snapshot and location prototypes for unseen items."""

from paths import folder, sid, CACHE, H
import numpy as np
import json
import time
import duckdb
from collections import defaultdict, Counter
from setup_data import norm, F, threadpool_limits
from scipy.sparse import csr_matrix


def update(events, queries, centroids):
    # Events sorted by (time, item, user). Never consume an event at query time.
    ptr = 0
    profiles = defaultdict(dict)
    buyers = defaultdict(dict)
    fresh = {}
    mass = Counter()
    for u, a, t, l, ban in sorted(queries, key=lambda z: z[2]):
        while ptr < len(events) and events[ptr][0] < t:
            ts, i, v, w, loc, new = events[ptr]
            profiles[v][i] = (ts, w)
            buyers[i][v] = ts
            if new:
                fresh[i] = loc
                mass[i] += w
            ptr += 1
        seeds = sorted(profiles.get(u, {}), key=lambda i: -profiles[u][i][0])[:12]
        seeds = [a] + [i for i in seeds if i != a]
        block = set(ban)
        rel = Counter()
        for k, i in enumerate(seeds):
            vs = buyers.get(i, {})
            if len(vs) > 150:
                vs = sorted(vs, key=vs.get, reverse=True)[:150]
            for v in vs:
                if u != v:
                    rel[v] += 2 ** (-k / 5) / (5 + len(vs)) ** 0.45
        scores = Counter()
        for v, s in rel.most_common(60):
            for i, (ts, w) in profiles[v].items():
                if i not in block:
                    scores[i] += (
                        s
                        * s
                        * w**0.5
                        * 2 ** ((ts - t) / (3 * H))
                        / ((len(profiles[v]) + 2) ** 0.6 * (len(buyers[i]) + 2) ** 0.25)
                    )
        geo = centroids.get((u, a), {})

        # Для новых объявлений без вектора используем сходство с локацией,
        # совпадение с локацией якоря и накопленный к запросу вес событий.
        def key(i):
            loc = fresh[i]
            return (-geo.get(loc, 0) - 0.12 * (l == loc) - 0.08 * np.log1p(mass[i]), i)

        recent = sorted(fresh.keys() - block, key=key)[:100]
        yield [u, a, [i for i, _ in scores.most_common(100)], recent]


def build(h):
    clock = time.monotonic()
    db = duckdb.connect(config={"threads": 3, "memory_limit": "3GB"})
    root = CACHE.parents[1]
    cut = -(h + 6) * H
    db.execute(f"""CREATE TEMP TABLE live AS SELECT x.*,c.location_id l,old.i IS NULL AS new
        FROM (SELECT * FROM '{CACHE}/refine_{h}/events.parquet' WHERE t>={cut}) x
        JOIN '{root}/public_dataset/catalog.parquet' c ON x.i=c.item_id
        LEFT JOIN (SELECT DISTINCT item_id i FROM '{root}/public_dataset/history.parquet'
                 WHERE event_time_offset_us<{cut}) old ON old.i=x.i""")
    keys = {
        (u, a): (m, r)
        for u, a, m, r in db.execute(
            f"SELECT u,a,m,r FROM '{CACHE}/{h}/queries.parquet'"
        ).fetchall()
    }
    batches = defaultdict(list)
    for m, r, *row in db.execute(
        "SELECT m,r,t,i,u,w,l,new FROM live ORDER BY m,r,t,i,u,w"
    ).fetchall():
        batches[m, r].append(row)
    db.close()
    with threadpool_limits(1), (folder(h) / "live.jsonl").open("w") as f:
        for line in (sid(h) / "markets.jsonl").open():
            j, rows = json.loads(line)
            d = dict(np.load(sid(h) / f"{j}.npz"))
            q = csr_matrix(
                (d["vals"], d["indices"], d["indptr"]), shape=(len(rows), len(d["items"]))
            )
            loc, ix = np.unique(d["loc"], return_inverse=True)
            centroid = np.zeros((len(loc), 32), F)
            np.add.at(centroid, ix, d["emb"])
            sims = norm(q @ d["emb"]) @ norm(centroid).T
            geo = {(u, a): dict(zip(loc.tolist(), s.tolist())) for (u, a, *_), s in zip(rows, sims)}
            events = batches.pop(keys[tuple(rows[0][:2])], [])
            for result in update(events, rows, geo):
                f.write(json.dumps(result, separators=(",", ":")) + "\n")
            if j % 200 == 0:
                print(h, j, round(time.monotonic() - clock, 1), flush=True)
    print("done", h, round(time.monotonic() - clock, 1), flush=True)
