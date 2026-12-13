"""Paired retrieval comparisons. No optimization or test-day access."""

from collections import defaultdict
from bisect import bisect_left

import duckdb
from baselines import H, OUT
from retrieval_data import FOLDS

HISTORY = {"base": (24, 3), "fast": (6, 3), "slow": (72, 3), "fav1": (24, 1), "fav6": (24, 6)}


def rank_history(profile, t, a):
    blocked = {a}
    by_item = defaultdict(list)
    for i, ts, e in profile:
        if ts >= t:
            continue
        if e == 2:
            blocked.add(i)
        else:
            by_item[i].append((ts, e))
    for i in blocked:
        by_item.pop(i, None)
    scores = defaultdict(dict)
    for i, events in by_item.items():
        for key, (half, w) in HISTORY.items():
            scores[key][i] = sum((w if e else 1) * 2 ** ((ts - t) / (half * H)) for ts, e in events)
        # One contribution per action type in each 30-minute bucket.
        buckets = {(ts // (H // 2), e): ts for ts, e in events}
        scores["cap"][i] = sum(
            (3 if e else 1) * 2 ** ((ts - t) / (24 * H)) for (_, e), ts in buckets.items()
        )
    ranks = {k: sorted(scores[k], key=lambda i: (-scores[k][i], i)) for k in (*HISTORY, "cap")}
    latest = sorted(by_item, key=lambda i: (-by_item[i][-1][0], i))
    return ranks, blocked, latest


def mix(lists):
    """Round robin with duplicate suppression, returning at most 100 unique items."""
    seen = set()
    result = []
    for pos in range(100):
        more = False
        for items in lists:
            if pos < len(items):
                more = True
                i = items[pos]
                if i not in seen:
                    seen.add(i)
                    result.append(i)
                    if len(result) == 100:
                        return result
        if not more:
            break
    return result


def load(hours):
    assert hours in FOLDS
    folder = OUT / "cache" / str(hours)
    db = duckdb.connect(config={"threads": 4, "memory_limit": "2GB"})
    for p in folder.glob("*.parquet"):
        db.read_parquet(str(p)).create_view(p.stem)

    def lookup(name, keys):
        return {
            k: v
            for k, v in db.execute(
                f"SELECT {keys},list(i ORDER BY pos) FROM {name} GROUP BY 1"
            ).fetchall()
        }

    tables = {
        k: lookup(
            k,
            "(m,r,l)"
            if k in ("hot", "fresh", "local")
            else "(m,r)"
            if k in ("region", "contacts")
            else "a",
        )
        for k in ("hot", "fresh", "local", "region", "contacts", "knn", "cosine", "direct")
    }
    multi = dict(
        db.execute("""SELECT a,list(i ORDER BY pos) FROM multi
        SEMI JOIN profiles p ON multi.a=p.i GROUP BY a""").fetchall()
    )
    profiles = dict(
        db.execute("""SELECT (u,m,r),list((i,t,e) ORDER BY t,i,e)
        FROM profiles GROUP BY 1""").fetchall()
    )
    return db, tables, multi, profiles


def stream(db, tables, multi, profiles):
    for u, a, t, m, r, l, truth, cu, ca in db.execute("FROM queries ORDER BY u,m,r,t,a").fetchall():
        events = profiles.get((u, m, r), [])
        stop = bisect_left(events, t, key=lambda e: e[1])
        ranks, blocked, latest = rank_history(events[:stop], t, a)
        src = {
            k: tab.get(
                (m, r, l)
                if k in ("hot", "fresh", "local")
                else (m, r)
                if k in ("region", "contacts")
                else a,
                [],
            )
            for k, tab in tables.items()
        }
        yield (u, a, t, cu, ca, set(truth)), (ranks, latest, blocked, src, multi)
