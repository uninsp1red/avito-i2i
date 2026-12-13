from pathlib import Path
import duckdb
import time

B = Path(__file__).resolve().parent
C = B.parent / "cache"
H = 3600000000
TRAIN = (240,)


def path(h):
    d = C / f"next_{h}" if h <= 144 else C / f"rr_{h}"
    d.mkdir(exist_ok=True)
    return d


def build(h):
    db = duckdb.connect(
        config={"memory_limit": "2400MB", "threads": 3, "preserve_insertion_order": False}
    )
    t0 = -(h + 6) * H
    t = time.monotonic()

    def sql(q):
        db.execute(q)
        print(h, q.split()[3], round(time.monotonic() - t, 1), flush=True)

    # Compute adjacency in the complete market timeline before restricting the anchor keys.
    sql(f"""create temp table ev as select u,i,m,r,t,w,
        row_number() over(partition by m,r,u order by t,i,w)::INT k
        from '{C}/refine_{h}/events.parquet' where t<{t0 + 5 * H}""")
    sql(f"""create temp table src as select u,i a,m,r,t,k,w from ev
        semi join (select distinct a i from '{C}/{h}/queries.parquet') using(i)
        qualify row_number() over(partition by u,i,w order by t,k)=1""")
    # Every window is complete by the selected snapshot, never count instantaneous ties.
    sql(f"""create temp table edges as
        select s.a,e.i,s.w x,e.w y,s.t ts,e.t-s.t dt,e.k-s.k dist
        from src s join ev e using(m,r,u)
        where e.i!=s.a and e.t>s.t and e.t<=s.t+{72 * H}
        and (e.w=5 or (s.w=1 and e.k<=s.k+16 and e.t<=s.t+{H // 2}))
        and (s.w=1 or e.w=5)""")
    # Для каждого горизонта отбираем исходные события, у которых к t0
    # полностью прошло окно наблюдения за сообщениями.
    horizons = [H // 2, 2 * H, 6 * H, 24 * H, 72 * H]
    parts = [
        f"countif(x=1 and y=5 and ts<{t0 - v} and dt<={v})::int msg{k}"
        for k, v in enumerate(horizons)
    ]
    sql(f"""copy (select a,i,{",".join(parts)},
       countif(x=3 and y=5 and ts<{t0 - 24 * H} and dt<={24 * H})::int fm,
       countif(x=5 and y=5 and ts<{t0 - 24 * H} and dt<={24 * H})::int mm,
       countif(x=1 and y=3 and ts<{t0 - H // 2} and dt<={H // 2})::int fav,
       countif(x=1 and y=1 and ts<{t0 - H // 2} and dt<={H // 2})::int vv,
       sum(if(x=1 and ts<{t0 - H // 2} and dt<={H // 2},wgt,0))::float proximity
       from (select *,pow(2.,(ts - ({t0}))/{48 * H})*y/sqrt(dist) wgt from edges)
       where ts<{t0 - H // 2} group by a,i
       having vv+fav+fm+mm+msg0+msg1+msg2+msg3+msg4>0)
       to '{path(h)}/edges.parquet' (format parquet,compression zstd)""")
    # Свежая пара доступна только по окончании 30 минут от первого события.
    # В sources.py время ready дополнительно проверяется относительно среза.
    sql(f"""copy (select a,i,ts+{H // 2} ready,y/sqrt(dist) weight
        from edges where x=1 and dt<={H // 2} and ts>={t0 - H // 2})
        to '{path(h)}/updates.parquet' (format parquet)""")
    sql(f"""copy (select a,countif(w=1 and t<{t0}) n,min(t) filter(t<{t0}) first_seen,
        countif(w=1 and t<{t0} and t>={t0 - 24 * H}) recent from src group by a)
        to '{path(h)}/anchors.parquet' (format parquet)""")
    db.close()


if __name__ == "__main__":
    build(0)
