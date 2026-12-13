from paths import folder, sid, HERE, CACHE
from score import merge
from combine import extra
import duckdb
import json
import time

PLANS = ["graph", "live", "fresh", "both"]


def generate(control, base, hist, long, live, fresh, mode):
    if mode in ("live", "both"):
        base = extra(base, hist, live)
    if mode in ("fresh", "both"):
        base = extra(base, hist, fresh)
    pred = merge(base, hist, long, [])
    # Сохраняем первую десятку базового пула при расширении. Финальный
    # ранжировщик затем может изменить порядок всех кандидатов.
    return list(dict.fromkeys(control[:10] + pred))[: len(long)]


def run(h):
    p = folder(h)
    start = time.monotonic()
    q = {
        (u, a): set(y)
        for u, a, y in duckdb.sql(f"SELECT u,a,truth FROM '{CACHE}/{h}/queries.parquet'").fetchall()
    }
    graph = {
        (u, a): s.get("graph", []) for u, a, s in map(json.loads, (sid(h) / "sources.jsonl").open())
    }
    new = {(u, a): (l, f) for u, a, l, f in map(json.loads, (p / "live.jsonl").open())}
    assert graph.keys() == new.keys()
    cfg = HERE / "pool.json"
    choice = json.loads(cfg.read_text())["choice"]
    plans = [choice]
    with (p / "variants.jsonl").open("w") as f:
        for j, line in enumerate((sid(h) / "base.jsonl").open(), 1):
            u, a, keys, weights, history, long, cu, ca = json.loads(line)
            q.pop((u, a))
            hist = {i: 6 / (20 + r) for r, i in enumerate(history, 1)}
            votes = dict(zip(keys, weights))
            control = merge(votes, hist, long, [])
            g = graph.pop((u, a), [])
            live, fresh = new.pop((u, a), ([], []))
            extended = extra(votes, hist, g)
            results = {}

            for name in plans:
                pred = generate(control, extended, hist, long, live, fresh, name)
                assert (
                    a not in pred
                    and pred[:10] == control[:10]
                    and len(set(pred)) == len(pred) == len(long)
                )
                results[name] = pred
            f.write(
                json.dumps(
                    [u, a, results, control, g, live, fresh, history[:200], keys, weights],
                    separators=(",", ":"),
                )
                + "\n"
            )
            if j % 10000 == 0:
                print(h, j, round(time.monotonic() - start, 1), flush=True)
    assert not q and not graph and not new
