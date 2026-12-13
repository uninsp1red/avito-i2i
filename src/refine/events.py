"""Re-read raw timestamps to recover sessions lost by hourly aggregation."""

import time
import duckdb
from common import H, ROOT, folder


def extract(h):
    db = duckdb.connect(config={"threads": 4, "memory_limit": "3GB"})
    for name in ("history", "catalog"):
        db.read_parquet(str(ROOT / f"public_dataset/{name}.parquet")).create_view(name)
    clock = time.monotonic()
    start = -(h + 6) * H
    db.execute(f"""COPY (
        SELECT microcat_id m,region_id r,user_id u,item_id i,t,w
        FROM (SELECT user_id,item_id,event_time_offset_us t,CASE event_type
              WHEN 'view' THEN 1 WHEN 'favorite' THEN 3 ELSE 5 END::TINYINT w
              FROM history WHERE event_time_offset_us >= {start - 168 * H}
              AND event_time_offset_us < {-h * H}) JOIN catalog USING(item_id)
        WHERE region_id IS NOT NULL ORDER BY m,r,u,t,i,w
        ) TO '{folder(h)}/events.parquet' (FORMAT PARQUET,COMPRESSION ZSTD)""")
    print(h, round(time.monotonic() - clock, 2), flush=True)
    db.close()
