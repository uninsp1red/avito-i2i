"""Public snapshot. Neither labels nor selected validation users enter the graphs."""

from pathlib import Path
import time
import duckdb

HERE = Path(__file__).parent.resolve()
ROOT = HERE.parents[1]
CACHE = ROOT / "src/cache"
H = 3_600_000_000
FOLDS = (0,)


def build(h):
    assert h in FOLDS
    t = time.monotonic()
    path = CACHE / f"cg_{h}"
    path.mkdir(exist_ok=True)
    start = -(h + 6) * H
    db = duckdb.connect(config={"threads": 4, "memory_limit": "3GB"})
    for name in ("catalog", "history"):
        db.read_parquet(str(ROOT / f"public_dataset/{name}.parquet")).create_view(name)
    db.execute(f"""CREATE TEMP TABLE past AS
        SELECT user_id u,item_id i,event_time_offset_us t,
            CASE event_type WHEN 'view' THEN 1 WHEN 'favorite' THEN 3 ELSE 5 END::TINYINT w
        FROM history WHERE event_time_offset_us>={start - 168 * H} AND event_time_offset_us<{-h * H}""")
    # Keep one row per item per snapshot period. Never truncate a user using later activity.
    db.execute(f"""COPY (
        WITH agg AS (
          SELECT u,i,CASE WHEN t<{start} THEN 0
                          ELSE 1+((t - ({start}))//{H}) END::TINYINT part,
                 max(t) last_t, max(w) w, least(count(*),255)::UTINYINT hits
          FROM past GROUP BY u,i,part
        )
        SELECT microcat_id m,region_id r,location_id l,u,i,part,last_t,w,hits
        FROM agg JOIN catalog ON item_id=i WHERE region_id IS NOT NULL
        ORDER BY m,r,part,u,last_t DESC,i
        ) TO '{path}/graph.parquet' (FORMAT PARQUET,COMPRESSION ZSTD)""")
    report = db.execute(f"""SELECT part,count(*),min(last_t),max(last_t)
        FROM '{path}/graph.parquet' GROUP BY part ORDER BY part""").fetchall()
    for part, _, lo, hi in report:
        assert start + ((part - 1) if part else -168) * H <= lo <= hi < start + part * H
    print(h, round(time.monotonic() - t, 2), report, flush=True)
    db.close()
