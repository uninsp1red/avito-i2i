from threadpoolctl import threadpool_limits
from catboost import CatBoostClassifier
import sys
import duckdb
import numpy as np
import time
from sources import B, C, candidates, top
import pandas as pd


def work(h):
    d = C / f"rr_{h}"
    d.mkdir(exist_ok=True)
    return d


def assign(orig, li):
    front = list(dict.fromkeys(orig[:88] + li + orig[88:100]))[:100]
    # Из 36 предложений до 12 попадают в сотню. Резервируем ещё 24 места
    # в хвосте исходного пула до удаления дублей. 124 = 100 + 24.
    keep = max(0, len(orig) - 124)
    seen = set(front)
    more = [i for i in orig[100:] if i not in seen]
    return list(dict.fromkeys(front + more[:keep] + li + orig[88:]))[: len(orig)]


def run(h):
    assert h == 0
    m = CatBoostClassifier()
    m.load_model(str(B.parent / "models" / "pre.cbm"))
    db = duckdb.connect(config={"threads": 2, "memory_limit": "800MB"})
    p = work(h)
    # The first 88 slots are protected. The pre-ranker competes for the remaining slots.
    cols = "u,a,i,pos,pre_rank,pre_score,tw_rank,tw_score,anchor_sim,interest,semantic,links,source_count"
    db.execute(
        "create table candidates(u int,a int,i int,pos smallint,pre_rank smallint,pre_score float,tw_rank smallint,tw_score float,anchor_sim float,interest float,semantic float,links float,source_count tinyint)"
    )
    pending = []
    count = 0
    tails = {}

    def flush():
        nonlocal count
        probs = m.predict_proba(np.vstack([v[3] for v in pending]), thread_count=3)[:, 1]
        offset = 0
        rows = []
        for (u, a), orig, union, f, v in pending:
            score = probs[offset : offset + len(f)]
            offset += len(f)
            order = top(score, union, len(f))
            learned = union[order].tolist()
            pool = assign(orig, learned[:36])
            assert len(pool) == len(orig)
            tails[u, a] = pool[:100]

            lookup = {i: j for j, i in enumerate(union.tolist())}
            idx = [lookup[i] for i in pool[88:]]
            # В матрице сходств сначала идут 88 сохранённых позиций, затем объединение
            # кандидатов. Индексы предранжировщика относятся только ко второй части.
            sel = np.r_[np.arange(88), np.array(idx, dtype=int) + 88]
            ranks = np.argsort(order) + 1
            tw = np.where(f[:, 1] <= 48, f[:, 1], 999)
            arr = np.zeros((len(pool), 13), np.float64)
            arr[:, 0] = u
            arr[:, 1] = a
            arr[:, 2] = pool
            arr[:, 3] = np.arange(1, len(pool) + 1)
            # Первые 88 позиций не проходили предранжирование. Значение −1 отмечает
            # пропуск, а 999 означает отсутствие в конкретном источнике.
            arr[:88, 4:7] = -1
            arr[88:, 4] = ranks[idx]
            arr[88:, 5] = score[idx]
            arr[88:, 6] = tw[idx]
            arr[:, 7:11] = v[sel]
            # Порядок столбцов задан в sources.candidates. Столбец 28 хранит вес пары,
            # столбец 9 — число источников, предложивших кандидата.
            arr[88:, 11] = f[idx, 28]
            arr[88:, 12] = f[idx, 9]
            arr[:88, 11:] = -1
            assert np.isfinite(arr).all()
            rows.append(arr)
        frame = pd.DataFrame(np.concatenate(rows), columns=cols.split(","))
        db.register("df", frame)
        db.execute("insert into candidates select * from df")
        db.unregister("df")
        count += len(rows)
        pending.clear()
        if count % 5120 == 0:
            print(h, count, time.ctime(), flush=True)

    for row in candidates(h):
        pending.append(row)
        if len(pending) >= 512:
            flush()
    if pending:
        flush()
    # Include all fallback groups, including short lists and markets without embeddings.
    base = C / f"rank_{h}/ranks.parquet"
    db.execute(
        f"""insert into candidates select u,a,i,pos,-1,-1,-1,-2,-2,-2,-2,-1,-1 from '{base}' anti join (select distinct u,a from candidates) using(u,a) where pos<=200"""
    )
    db.execute(
        f"""copy (from candidates order by u,a,pos) to '{p}/candidates.parquet' (format parquet,compression zstd)"""
    )
    ordered = db.execute(
        f"""select u,a,list(i order by pos) from '{base}' group by u,a order by u,a"""
    ).fetchall()
    mtx = np.zeros((len(ordered), 100), np.int32)
    lengths = []
    for j, (u, a, orig) in enumerate(ordered):
        pool = tails.get((u, a), orig[:100])
        lengths.append(len(pool))
        mtx[j, : len(pool)] = pool
    np.savez_compressed(
        p / "ids.npz",
        ids=mtx,
        n=np.array(lengths, np.int16),
        keys=np.array([(u, a) for u, a, _ in ordered], np.int32),
    )
    db.close()
    print("complete", h, len(ordered), count, time.ctime(), flush=True)


if __name__ == "__main__":
    with threadpool_limits(1, user_api="blas"):
        run(int(sys.argv[1]))
