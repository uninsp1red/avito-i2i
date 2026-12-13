"""Build the initial shortlist and fit AutoRec on the week before the request window."""

from pathlib import Path
import sys
import time
import json
import duckdb
from itertools import zip_longest
from argparse import Namespace

E = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(E / "neural"), str(E / "cangen"), str(E)]
import retrieval_data
import data
from baselines import shortlist, H, ROOT
from retrieval import load, stream, mix
from data import CACHE

FOLDS = (0,)


def prepare(hours):
    assert hours in FOLDS
    start = -(hours + 6) * H
    folder = CACHE / f"neural_{hours}"
    folder.mkdir(exist_ok=True)
    t = time.monotonic()
    db = duckdb.connect(config={"threads": 4, "memory_limit": "3GB"})
    db.read_parquet(str(ROOT / "public_dataset/history.parquet")).create_view("history")
    db.read_parquet(str(ROOT / "public_dataset/catalog.parquet")).create_view("catalog")
    for p in (CACHE / str(hours)).glob("*.parquet"):
        db.read_parquet(str(p)).create_view(p.stem)
    db.read_parquet(str(CACHE / f"cg_{hours}/base.parquet")).create_view("baseline")

    def save(name, sql):
        db.execute(f"COPY ({sql}) TO '{folder / name}.parquet' (FORMAT PARQUET, COMPRESSION ZSTD)")
        print(hours, name, round(time.monotonic() - t, 1), flush=True)

    db.execute(f"""CREATE TEMP TABLE past AS
        SELECT user_id u,item_id i,event_time_offset_us t,
        CASE event_type WHEN 'view' THEN 1 WHEN 'favorite' THEN 2 ELSE 3 END::TINYINT e
        FROM history WHERE event_time_offset_us>={start - 168 * H} AND event_time_offset_us<{start}""")
    # AutoRec работает внутри сегмента. Для словаря нужны ≥5 просмотров объявления
    # и ≥100 таких объявлений в сегменте. Остальные обслуживают другие источники.
    db.execute("""CREATE TEMP TABLE vocab AS
        WITH active AS (SELECT i,countif(e=1) n FROM past GROUP BY i HAVING countif(e=1)>=5),
        segmented AS (
         SELECT i,n,microcat_id m,region_id r FROM active JOIN catalog ON i=item_id
         WHERE region_id IS NOT NULL)
        SELECT *,row_number() OVER(PARTITION BY m,r ORDER BY i)::INTEGER idx
        FROM segmented QUALIFY count(*) OVER(PARTITION BY m,r)>=100""")
    save("vocab", "SELECT * FROM vocab ORDER BY m,r,idx")
    save(
        "train",
        """SELECT m,r,u,idx,e,t FROM past JOIN vocab USING(i)
           ORDER BY m,r,u,t,idx,e""",
    )
    save(
        "eval",
        """WITH pred AS (SELECT u,a,list(i ORDER BY pos) base FROM baseline GROUP BY u,a),
        hist AS (
          SELECT p.u,p.m,p.r,list((p.i,p.t,p.e+1) ORDER BY p.t,p.i,p.e) events
          FROM profiles p GROUP BY p.u,p.m,p.r)
        SELECT q.*,base,events FROM queries q JOIN pred USING(u,a)
        LEFT JOIN hist USING(u,m,r) ORDER BY m,r,u,t,a""",
    )
    print("done", db.execute("SELECT count(*),count(DISTINCT (m,r)) FROM vocab").fetchone())


if __name__ == "__main__":
    h = int(sys.argv[1])
    assert h in FOLDS
    if len(sys.argv) == 2:
        data.build(h)
        retrieval_data.build(h)
        db, tables, multi, profiles = load(h)
        folder = CACHE / f"neural_{h}"
        folder.mkdir(exist_ok=True)
        with (folder / "long.jsonl").open("w") as f:
            for (u, a, t, cu, ca, truth), (ranks, latest, blocked, src, graph) in stream(
                db, tables, multi, profiles
            ):
                neighbors = mix([graph.get(i, []) for i in latest[:3]])
                lists = [src["knn"], src["cosine"], neighbors, src["direct"]]
                old = shortlist([ranks["base"], mix(lists), src["local"], src["region"]], blocked)
                mixed = [x for row in zip_longest(*lists) for x in row if x is not None]
                more = [*ranks["base"], *mixed, *src["local"], *src["region"]]
                extended = list(dict.fromkeys(old + [i for i in more if i not in blocked]))[:200]
                f.write(json.dumps([u, a, len(old), extended, list(truth)]) + "\n")
        db.execute(f"""COPY (WITH tmp AS (SELECT json[0]::INT u,json[1]::INT a,
            (json[3]::INT[])[:json[2]::INT] ids FROM read_json_objects('{folder}/long.jsonl',format='newline_delimited'))
            SELECT u,a,unnest(ids) i,generate_subscripts(ids,1) pos FROM tmp)
            TO '{CACHE}/cg_{h}/base.parquet' (FORMAT PARQUET)""")
        db.close()
        prepare(h)
    import train

    train.execute(
        Namespace(
            model="auto",
            hours=h,
            name="auto8",
            shuffle=False,
            seed=42,
            threads=3,
            dim=32,
            epochs=8,
            batch=512,
            length=20,
            negatives=64,
            lr=0.004,
        )
    )
