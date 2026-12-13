"""Time-safe snapshots for the retrieval src, independent of the last day."""

import time
import duckdb
from baselines import H, OUT, prepare

FOLDS = (0,)


def build(hours):
    assert hours in FOLDS
    start = -(hours + 6) * H
    folder = OUT / "cache" / str(hours)
    folder.mkdir(exist_ok=True, parents=True)
    clock = time.monotonic()
    db = duckdb.connect(config={"threads": 4, "memory_limit": "3GB"})
    prepare(db, -hours * H)

    def save(name, sql):
        db.execute(f"COPY ({sql}) TO '{folder / name}.parquet' (FORMAT PARQUET, COMPRESSION ZSTD)")
        print(hours, name, round(time.monotonic() - clock, 1), flush=True)

    for name in ("local", "region", "knn", "contacts"):
        save(name, "FROM " + name)
    save(
        "queries",
        """SELECT q.*,truth,first_u>=t new_user,first_t>=t new_anchor
        FROM eval_q q JOIN labels USING(u,a) JOIN prior USING(u) JOIN stats ON stats.i=q.a
        ORDER BY u,m,r,t,a""",
    )
    save(
        "profiles",
        """SELECT p.* FROM profiles p SEMI JOIN eval_q USING(u,m,r)
        ORDER BY u,m,r,t,i,e""",
    )
    save(
        "targets",
        f"""
        WITH exploded AS (SELECT u,a,t,unnest(truth) i FROM eval_q JOIN labels USING(u,a))
        SELECT u,a,i,first_t IS NULL OR first_t>=t cold,
               first_t IS NULL unseen_at_cutoff,first_t>={start} AND first_t<t since_snapshot
        FROM exploded LEFT JOIN stats USING(i)""",
    )
    save("n", "SELECT count(*) n FROM queries")
    # A local feed for low-support items: recently observed, with early engagement.
    db.execute(f"""CREATE TEMP TABLE activity AS
        SELECT i,count(*) FILTER(WHERE e=0) v,count(*) FILTER(WHERE e=1) f,
               count(*) FILTER(WHERE e=2) c, count(DISTINCT u) buyers
        FROM events WHERE t >= {start - 24 * H} AND t<{start} GROUP BY i""")
    save(
        "fresh",
        f"""
        SELECT m,r,l,i,row_number() OVER(PARTITION BY m,r,l
        ORDER BY buyers + 2*f + 4*c DESC, i) pos
        FROM activity JOIN pool USING(i) WHERE first_t>={start - 24 * H}
        QUALIFY pos<=100""",
    )
    save(
        "hot",
        """SELECT m,r,l,i,row_number() OVER(PARTITION BY m,r,l
        ORDER BY buyers + 2*f + 4*c DESC, i) pos FROM activity JOIN pool USING(i)
        QUALIFY pos<=100""",
    )
    # Directed transitions from each of the 5 most recent events (views/messages).
    save(
        "direct",
        f"""
        WITH seq AS (
         SELECT u,i,t,e,
            list((i,t,e)) OVER(PARTITION BY u ORDER BY t,i,e ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING) prev
         FROM events WHERE t>={start - 7 * 24 * H} AND t<{start} AND e IN (0,2)
        ), links AS (
         SELECT u,i,t,unnest(prev) p FROM seq WHERE e=2
        ), edges AS (
         SELECT p[1] a,i,count(DISTINCT u) n FROM links
         WHERE p[3]=0 AND p[1]<>i AND t-p[2] BETWEEN 1 AND {H}
         GROUP BY 1,2
        )
        SELECT a,i,row_number() OVER(PARTITION BY a ORDER BY n DESC,i) pos
        FROM edges JOIN (SELECT DISTINCT a,m,r FROM eval_q) USING(a)
        JOIN items USING(i,m,r) QUALIFY pos<=100""",
    )
    # Binary item vectors. Bound the self-join cost per buyer within each market.
    db.execute(f"""CREATE TEMP TABLE binary_ui AS
        WITH ui AS (SELECT u,i,max(t) last_t FROM events
                    WHERE e=0 AND t>={start - 7 * 24 * H} AND t<{start} GROUP BY u,i)
        SELECT u,i,m,r FROM ui JOIN items USING(i)
        QUALIFY row_number() OVER(PARTITION BY u,m,r ORDER BY last_t DESC,i)<=30""")
    save(
        "cosine",
        """
        WITH sizes AS (SELECT i,count(*) n FROM binary_ui GROUP BY i),
        seeds AS (SELECT u,m,r,i a FROM binary_ui SEMI JOIN eval_q ON i=eval_q.a),
        edges AS (SELECT a,i,count(*) overlap_n FROM seeds JOIN binary_ui USING(u,m,r)
                  WHERE a<>i GROUP BY a,i)
        SELECT a,e.i,row_number() OVER(PARTITION BY a
          ORDER BY overlap_n / sqrt((sa.n+5.)*(si.n+5.)) DESC,e.i) pos
        FROM edges e JOIN sizes sa ON sa.i=a JOIN sizes si ON si.i=e.i
        QUALIFY pos<=100""",
    )
    # Precompute neighbors for all items observed in buyer profiles, only on the past snapshot.
    save(
        "multi",
        """
        WITH directed AS (SELECT x a,y i,buyers FROM pairs UNION ALL SELECT y,x,buyers FROM pairs)
        SELECT a,d.i,row_number() OVER(PARTITION BY a ORDER BY buyers DESC,d.i) pos
        FROM directed d JOIN (SELECT DISTINCT i a,m,r FROM profiles WHERE m IS NOT NULL) USING(a)
        JOIN items USING(i,m,r) QUALIFY pos<=20""",
    )
    save(
        "features",
        f"""SELECT i,l,views7,msg7,coalesce(v,0) views24,coalesce(f,0) fav24,
            coalesce(c,0) msg24,coalesce(buyers,0) buyers24,({start}-first_t)/{H} first_age
            FROM pool LEFT JOIN activity USING(i) WHERE first_t<{start}""",
    )
    db.close()
