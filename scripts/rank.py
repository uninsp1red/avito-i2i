"""Score up to 100 candidates per request with the frozen hybrid ranker."""

from pathlib import Path
import sys
import json
import csv
import numpy as np
import pandas as pd
import duckdb
from catboost import CatBoost
import lightgbm as lgb

R = Path(__file__).resolve().parents[1]
E = R / "src"
h = 0
cache = E / "cache"
sys.path[:0] = [str(E / "position"), str(E / "rerank")]
from net import RankNet, torch, numeric, cats
import dataset

db = duckdb.connect(config={"threads": 2, "memory_limit": "1800MB"})
ranks = cache / f"rank_{h}"
db.execute(f"""copy (select *,
    least(r_user,r_geo,r_rp3,r_intent,r_live_bm,r_graph,r_auto,r_als) best,
    ((r_graph<=100)::INT+(r_user<=100)::INT+(r_rp3<=100)::INT+(r_intent<=100)::INT+
         (r_live_bm<=100)::INT+(r_auto<=100)::INT+(r_als<=100)::INT+(r_live<=100)::INT)::TINYINT votes
    from '{ranks}/ranks.parquet' order by u,a,pos) to '{ranks}/data.parquet' (format parquet,compression zstd)""")
z = dict(np.load(cache / f"rr_{h}/ids.npz"))
keys = z["keys"]
ids = z["ids"][:, :100]
n = z["n"].clip(max=100)
assert n.min() > 0
q = db.sql(f"select u,a,m,r,l from '{cache}/0/queries.parquet' order by u,a").df()
assert len(q) == db.sql(f"from '{R}/requests.parquet'").shape[0]
q = pd.DataFrame(keys, columns=["u", "a"]).merge(
    q, on=["u", "a"], validate="one_to_one", how="left"
)
assert np.array_equal(keys, q[["u", "a"]])
cfg = json.loads((E / "ablate/logs/final_full_ndcg.json").read_text())
cols = cfg["columns"]


def read(p, c):
    meta = json.loads(c.read_text())
    # Смещения заданы в часах назад. Последнее 24-часовое окно целей
    # должно закрыться до начала шестичасового окна запросов.
    assert meta["columns"] == cols and min(meta["dates"]) - 24 >= h + 6
    if p.suffix == ".txt":
        m = lgb.Booster(model_file=str(p))
        assert m.feature_name() == cols
    else:
        m = CatBoost()
        m.load_model(str(p))
        assert m.feature_names_ == cols
    return m


models = [
    read(E / f"rerank/final_{tag}.{ext}", E / f"rerank/logs/final_{tag}.json")
    for tag, ext in [("hundred", "cbm"), ("wide", "cbm"), ("lambda", "txt")]
]
netcfg = json.loads((E / "mining/logs/final_pair_random.json").read_text())
assert min(netcfg["dates"]) - 24 >= h + 6 and netcfg["columns"] == cols
stats, state = torch.load(E / "mining/models/final_pair_random.pt", weights_only=True)
net = RankNet(len(cols))
net.load_state_dict(state)
net.eval()


def norm(x, g):
    # g содержит локальный номер запроса для каждой строки. При равных
    # оценках всех кандидатов модель даёт нулевой вклад в порядок.
    v = np.bincount(g)
    mu = np.bincount(g, weights=x) / v
    y = x - mu[g]
    return y / np.sqrt(np.bincount(g, weights=y * y) / v).clip(1e-8)[g]


db.execute(
    f"create temp table req as select request_id,user_id u,anchor_item_id a,anchor_view_offset_us t,microcat_id m,region_id r,location_id l from '{R}/requests.parquet' join '{R}/public_dataset/catalog.parquet' on anchor_item_id=item_id"
)
# Фильтр по всей выданной истории применяется только после расчёта оценок.
# В онлайне список контактов ограничен временем запроса.
db.execute(f"""create temp table ban as select distinct user_id u,item_id i from '{R}/public_dataset/history.parquet'
   semi join req on user_id=req.u where event_type='first_text_message'""")
ban = dict(db.sql("select u,list(i) from ban group by u").fetchall())
ban = {u: set(v) for u, v in ban.items()}
pred = {}
dropped = 0
total = 0
for j, data in enumerate(dataset.blocks(h, limit=100)):
    gid = data["gid"]
    lo, hi = int(gid[0]), int(gid[-1]) + 1
    assert total == lo and np.array_equal(gid, np.repeat(np.arange(lo, hi), n[lo:hi]))
    g = gid - lo
    df = pd.DataFrame({k: data[k] for k in cols})
    x = df.values.astype("float32")
    assert np.isfinite(x).all()
    for k, c in zip(["qcat", "qregion", "qloc"], ["m", "r", "l"]):
        df[k] = q[c].values[gid]
    with torch.inference_mode():
        c = cats(df)
        t, _ = numeric(df, cols, stats)
        deep = torch.cat([net(v, w) for v, w in zip(t.split(8192), c.split(8192))]).numpy()
    df = df.drop(columns=["qcat", "qregion", "qloc"])
    ensemble = (
        sum(
            norm(
                m.predict(
                    x, **({"num_threads": 2} if isinstance(m, lgb.Booster) else {"thread_count": 2})
                ),
                g,
            )
            for m in models
        )
        / 3
    )
    # Standardize within each request before blending scores with different scales.
    scores = 0.75 * norm(ensemble, g) + 0.25 * norm(deep.astype("float64"), g)
    assert np.isfinite(scores).all()
    pos = data["pos"].astype(int) - 1
    # Пустые позиции коротких списков уходят в конец. При равенстве оценок
    # стабильная сортировка сохраняет исходный порядок кандидатов.
    mat = np.full((hi - lo, 100), -np.inf)
    mat[gid - lo, pos] = scores
    for j, order in enumerate(np.argsort(-mat, kind="stable"), lo):
        u, a = map(int, keys[j])
        items = ids[j, order[: n[j]]].tolist()
        assert a not in items and len(set(items)) == len(items)
        block = ban.get(u, ())
        allowed = [i for i in items if i not in block]
        dropped += sum(i in block for i in items[:10])
        pred[u, a] = allowed[:10]
    total = hi
    print("scored", hi, flush=True)
assert total == len(keys)
# Short or missing pools: prioritize known items, then use the supplied active catalog by location.
rows = db.sql("from req").fetchall()
short = [(u, a, t, m, r, l) for rid, u, a, t, m, r, l in rows if len(pred.get((u, a), [])) < 10]
print("requests", len(rows), "removed in top10", dropped, "short before backfill", len(short))
if short:
    db.execute("create temp table short(u int,a int,t bigint,m int,r int,l int)")
    db.executemany("insert into short values (?,?,?,?,?,?)", short)
    # Берём до 20 вариантов, поскольку часть из них уже может быть в десятке.
    # Сначала идут известные к просмотру объявления, затем учитываем локацию.
    fallback = db.sql(f"""with c as (select item_id i,microcat_id m,region_id r,location_id loc
          from '{R}/public_dataset/catalog.parquet' semi join short on microcat_id=short.m and region_id=short.r),
        s as (select item_id i,min(event_time_offset_us) first_ts,countif(event_time_offset_us < -21600000000) popularity
          from '{R}/public_dataset/history.parquet' semi join c on c.i=item_id group by 1)
        select u,a,i from short join c using(m,r) left join s using(i) anti join ban using(u,i)
        where i<>a qualify row_number() over(partition by u,a order by coalesce(first_ts<t,false) desc,(l=loc) desc,coalesce(popularity,0) desc,i)<=20
        order by u,a,coalesce(first_ts<t,false) desc,(l=loc) desc,coalesce(popularity,0) desc,i""").fetchall()
    for u, a, i in fallback:
        v = pred.setdefault((u, a), [])
        if len(v) < 10 and i not in v:
            v.append(i)
with (R / "predictions.csv").open("w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(["request_id", "item_ids"])
    for rid, u, a, *_ in rows:
        writer.writerow([rid, " ".join(map(str, pred.get((u, a), [])))])
