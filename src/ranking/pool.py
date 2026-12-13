from paths import folder, sid, CACHE
from score import merge
from combine import extra
import duckdb
import json
import time


def generate(control, base, hist, long, live):
    pred = merge(extra(base, hist, live), hist, long)
    # Сохраняем первую десятку базового пула при расширении. Финальный
    # ранжировщик затем может изменить порядок всех кандидатов.
    return list(dict.fromkeys(control[:10] + pred))[: len(long)]


def run(h):
    p = folder(h)
    start = time.monotonic()
    q = set(duckdb.sql(f"SELECT u,a FROM '{CACHE}/{h}/queries.parquet'").fetchall())
    graph = {
        (u, a): s.get("graph", []) for u, a, s in map(json.loads, (sid(h) / "sources.jsonl").open())
    }
    new = {(u, a): (l, f) for u, a, l, f in map(json.loads, (p / "live.jsonl").open())}
    assert graph.keys() == new.keys()
    with (p / "pool.jsonl").open("w") as f:
        for j, line in enumerate((sid(h) / "base.jsonl").open(), 1):
            u, a, keys, weights, history, long = json.loads(line)
            q.remove((u, a))
            hist = {i: 6 / (20 + r) for r, i in enumerate(history, 1)}
            votes = dict(zip(keys, weights))
            control = merge(votes, hist, long)
            g = graph.pop((u, a), [])
            live, fresh = new.pop((u, a), ([], []))
            extended = extra(votes, hist, g)
            pred = generate(control, extended, hist, long, live)
            assert (
                a not in pred
                and pred[:10] == control[:10]
                and len(set(pred)) == len(pred) == len(long)
            )
            f.write(
                json.dumps(
                    [u, a, pred, control, g, live, fresh, history[:200], keys, weights],
                    separators=(",", ":"),
                )
                + "\n"
            )
            if j % 10000 == 0:
                print(h, j, round(time.monotonic() - start, 1), flush=True)
    assert not q and not graph and not new
