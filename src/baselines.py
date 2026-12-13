"""Build local popularity lists and co-view edges for the initial shortlist."""

from pathlib import Path

import time


H = 3_600_000_000
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "src"


def prepare(db, cutoff):
    start = cutoff - 6 * H

    def run(name, query):
        print(name, round(time.monotonic() - begin, 1), flush=True)
        db.execute(f"CREATE TEMP TABLE {name} AS " + query)

    begin = time.monotonic()
    for name in ("history", "catalog"):
        db.read_parquet(str(ROOT / "public_dataset" / f"{name}.parquet")).create_view(name)
    run(
        "events",
        f"""
        SELECT user_id u, item_id i, event_time_offset_us t,
               CASE event_type WHEN 'view' THEN 0 WHEN 'favorite' THEN 1 ELSE 2 END::TINYINT e
        FROM history WHERE event_time_offset_us < {cutoff}""",
    )
    run(
        "items",
        """SELECT item_id i, microcat_id m, region_id r, location_id l
                    FROM catalog WHERE region_id IS NOT NULL""",
    )
    run(
        "queries",
        f"""SELECT user_id u, anchor_item_id a,anchor_view_offset_us t,m,r,l
        FROM '{ROOT}/requests.parquet' JOIN items ON anchor_item_id=i""",
    )
    # Пустое поле сохраняет схему запросов. Истинные цели доступны только в evaluate.py.
    run("labels", "SELECT u,a,[]::INTEGER[] truth FROM queries")
    run("eval_q", "FROM queries")
    run(
        "stats",
        f"""
        SELECT i,min(t) first_t, count(*) FILTER(WHERE e=0 AND t>={start - 7 * 24 * H}
            AND t<{start}) views7,
            count(*) FILTER(WHERE e=2 AND t>={start - 7 * 24 * H} AND t<{start}) msg7
        FROM events GROUP BY i""",
    )
    run(
        "pool",
        """
        SELECT i,m,r,l,views7,msg7,first_t FROM items LEFT JOIN stats USING(i)
        WHERE (m,r) IN (SELECT (m,r) FROM eval_q)""",
    )
    for name, keys, order in [
        ("region", "m,r", "views7 DESC,i"),
        ("local", "m,r,l", "views7 DESC,i"),
        ("contacts", "m,r", "msg7 DESC,views7 DESC,i"),
    ]:
        run(
            name,
            f"""SELECT {keys},i,row_number() OVER(PARTITION BY {keys} ORDER BY {order}) pos
                     FROM pool WHERE views7>0 OR msg7>0 QUALIFY pos<=150""",
        )
    run(
        "cold_pool",
        f"""
        SELECT m,r,l,i,first_t FROM pool WHERE first_t IS NULL OR first_t>={start}
        QUALIFY row_number() OVER(PARTITION BY m,r,l ORDER BY hash(i),i)<=256""",
    )
    run(
        "profiles",
        """
        WITH user_events AS (
          SELECT * FROM events SEMI JOIN (SELECT DISTINCT u FROM eval_q) USING(u)
        )
        SELECT u,i,t,e,m,r FROM user_events LEFT JOIN items USING(i)""",
    )
    run("prior", """SELECT u,min(t) first_u FROM profiles GROUP BY u""")
    # Unique buyers who saw both items among three preceding views within 30 min.
    run(
        "pairs",
        f"""
        WITH seq AS (
          SELECT u,i,t, lag(i,1) OVER w p1, lag(i,2) OVER w p2, lag(i,3) OVER w p3,
                 lag(t,1) OVER w t1, lag(t,2) OVER w t2, lag(t,3) OVER w t3
          FROM events WHERE e=0 AND t>={start - 7 * 24 * H} AND t<{start}
          WINDOW w AS (PARTITION BY u ORDER BY t,i)
        ), edges AS (
          SELECT u,i,t,unnest([p1,p2,p3]) j,unnest([t1,t2,t3]) prev_t FROM seq
        )
        SELECT least(i,j) x,greatest(i,j) y,count(DISTINCT u) buyers
        FROM edges WHERE i<>j AND t-prev_t <= {H // 2}
        GROUP BY x,y""",
    )
    run(
        "knn",
        """
        WITH directed AS (SELECT x a,y i,buyers FROM pairs UNION ALL SELECT y,x,buyers FROM pairs)
        SELECT a,i,row_number() OVER(PARTITION BY a ORDER BY buyers DESC,i) pos
        FROM directed JOIN (SELECT DISTINCT a,m,r FROM eval_q) USING(a)
        JOIN items USING(i,m,r) QUALIFY pos<=150""",
    )
    print("prepared", round(time.monotonic() - begin, 1), flush=True)


def shortlist(sources, blocked):
    seen = blocked.copy()
    result = []
    for source in sources:
        for i in source:
            if i not in seen:
                result.append(i)
                seen.add(i)
                if len(result) == 100:
                    return result
    return result
