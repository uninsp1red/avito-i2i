"""Export source ranks, with 999 for absent candidates. Labels never enter this stage."""

from paths import folder, HERE, CACHE
import json
import time
import numpy as np
import duckdb
import pandas as pd


def indexed(path):
    out = {}
    for line in path.open("rb"):
        # Формат emit фиксирует u и a первыми полями. Читаем только ключ,
        # чтобы не разворачивать все списки соседей в памяти одновременно.
        key = tuple(int(s.split(b":")[-1]) for s in line.split(b",", 2)[:2])
        out[key] = line
    return out


def run(h):
    p = folder(h)
    choice = json.loads((HERE / "pool.json").read_text())["choice"]
    src = [
        ("hourly", ["user", "rp3", "geo"]),
        ("context", ["only_anchor", "only_history", "live_bm", "intent"]),
        ("static", ["als", "anchor"]),
    ]
    raw = [indexed(CACHE / f"cg_{h}/{mode}.jsonl") for mode, _ in src]
    auto = {
        (u, a): ids
        for u, a, n, ids, score in map(json.loads, (CACHE / f"neural_{h}/auto8.jsonl").open())
    }
    names = ["control", "graph", "live", "fresh", "history", "auto"] + [
        k for _, cols in src for k in cols
    ]
    db = duckdb.connect(config={"threads": 2, "memory_limit": "2GB"})
    db.execute(
        "CREATE TEMP TABLE candidates (u INT,a INT,i INT,pos SMALLINT,rrf FLOAT,"
        + ",".join("r_" + k + " SMALLINT" for k in names)
        + ")"
    )
    start = time.monotonic()
    chunk = []

    def flush():
        if not chunk:
            return
        x = np.concatenate(chunk)
        frame = pd.DataFrame(x, columns=["u", "a", "i", "pos", "rrf", *["r_" + k for k in names]])
        db.register("df", frame)
        db.execute("INSERT INTO candidates FROM df")
        db.unregister("df")
        chunk.clear()

    for j, line in enumerate((p / "variants.jsonl").open(), 1):
        u, a, variants, ctrl, graph, live, fresh, hist, keys, weights = json.loads(line)
        ids = variants[choice]
        loc = {i: k for k, i in enumerate(ids)}
        arr = np.full((len(ids), 5 + len(names)), 999.0, dtype=np.float64)
        arr[:, 0] = u
        arr[:, 1] = a
        arr[:, 2] = ids
        arr[:, 3] = np.arange(1, len(ids) + 1)
        w = dict(zip(keys, weights))
        arr[:, 4] = [w.get(i, 0) for i in ids]
        lists = [ctrl, graph, live, fresh, hist, auto.pop((u, a), [])]
        for vals, (_, cols) in zip(raw, src):
            rec = json.loads(vals.pop((u, a), b"{}"))
            lists.extend(rec.get(col, []) for col in cols)
        for k, items in enumerate(lists, 5):
            for rank, i in enumerate(items, 1):
                row = loc.get(i)
                if row is not None:
                    arr[row, k] = rank
        chunk.append(arr)
        if j % 1500 == 0:
            flush()
        if j % 10000 == 0:
            print(h, j, round(time.monotonic() - start, 1), flush=True)
    flush()
    db.execute(f"COPY candidates TO '{p}/ranks.parquet' (FORMAT PARQUET,COMPRESSION ZSTD)")
    db.close()
    print("done", h, round(time.monotonic() - start, 1), flush=True)
