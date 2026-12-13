"""Stream candidates in user blocks. Compute features from the history preceding each request."""

from pairs import B, C, H
import sys
import time
import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(B.parent / "ranking"))
from train import COLS

E = B.parent


def folder(h):
    return C / f"rr_{h}"


def context(db, h):
    t0 = -(h + 6) * H
    for k in ("queries", "profiles", "features"):
        db.read_parquet(str(C / f"{h}/{k}.parquet")).create_view(k)
    db.read_parquet(str(E.parent / "public_dataset/catalog.parquet")).create_view("cat")
    db.read_parquet(str(E.parent / "public_dataset/history.parquet")).create_view("raw")
    db.execute("create view q as select u,a,t,l,m,r from queries")
    sql = db.execute
    sql(f"""CREATE TEMP TABLE ui AS SELECT q.u,q.a,p.i,
        countif(p.e=0)::INT views,countif(p.e=1)::INT favorites,countif(p.e=2)::INT msgs,
        countif(q.t-p.t<={H // 2})::INT in_session,
        ((q.t-max(p.t))/{H})::FLOAT age,
        ((max(p.t)-min(p.t))/{H})::FLOAT span,
        sum((1+2*p.e)*pow(2,(p.t-q.t)/{24 * H}))::FLOAT score24,
        sum((1+2*p.e)*pow(2,(p.t-q.t)/{72 * H}))::FLOAT score72,
        ((q.t-max(p.t) FILTER(WHERE p.e=1))/{H})::FLOAT fav_age
        FROM queries q JOIN profiles p USING(u,m,r) WHERE p.t<q.t GROUP BY q.u,q.a,p.i,q.t""")
    sql("""CREATE TEMP TABLE profile AS SELECT u,a,count(*)::INT breadth,sum(views)::INT seen,
        sum(favorites)::INT saved,sum(msgs)::INT contacts,sum(in_session)::INT activity,min(age) last_age
        FROM ui GROUP BY u,a""")
    sql("""CREATE TEMP TABLE local AS SELECT u,a,location_id l,sum(views)::INT local_views,
        sum(favorites)::INT local_saved,sum(msgs)::INT local_contacts
        FROM ui JOIN cat ON i=item_id GROUP BY u,a,location_id""")
    db.execute(f"""CREATE TEMP TABLE p AS
        WITH all_events AS (SELECT user_id u,item_id i,event_time_offset_us t,
             CASE event_type WHEN 'view' THEN 0 WHEN 'favorite' THEN 1 ELSE 2 END::TINYINT e
             FROM '{E.parent}/public_dataset/history.parquet'
             SEMI JOIN (SELECT DISTINCT u FROM q) selected ON selected.u=user_id
             WHERE event_time_offset_us<{-h * H})
        SELECT u,i,t,e,microcat_id m,region_id r FROM all_events
        LEFT JOIN '{E.parent}/public_dataset/catalog.parquet' ON i=item_id""")
    db.execute(f"""CREATE TEMP TABLE flow AS
        WITH timeline AS (SELECT u,i,t,e,m,r,
            lead(t) OVER(PARTITION BY u ORDER BY t,i,e) next_t,
            lag(t) OVER(PARTITION BY u ORDER BY t,i,e) prev_t
            FROM p)
        SELECT q.u,q.a,p.i,p.e,p.t ts,(q.t-p.t)/{H} elapsed,
            (least(coalesce(next_t,q.t),q.t)-p.t)/1000000. sec,
            (p.t-prev_t)/1000000. gap,
            row_number() over(partition by q.u,q.a order by p.t desc,p.i desc,p.e desc) depth
        FROM q JOIN timeline p USING(u,m,r) WHERE p.t<q.t""")
    # LEAD is only used through min(next action, t); no future identity enters the features.
    db.execute("""CREATE TEMP TABLE seq AS SELECT u,a,i,
           min(depth)::INT lag_rank,
           sum(least(180,sec))::FLOAT dwell,
           max(least(300,sec))::FLOAT longest,
           arg_min(least(300,sec),depth)::FLOAT last_dwell,
           min(gap)::FLOAT prior_gap,
           countif(gap>1800)::INT new_session,
           count(distinct floor(elapsed/24))::INT active_days,
           countif(elapsed<1)::INT count1,
           countif(elapsed<6)::INT count6,
           countif(elapsed<24)::INT count24,
           min(depth) filter(where e=1)::INT last_save_rank,
           sum((1+2*e)*pow(2,-elapsed/3))::FLOAT interest3,
           sum((1+2*e)*pow(2,-elapsed/168))::FLOAT interest168,
           arg_min(e,depth)::INT last_type
        FROM flow GROUP BY u,a,i""")
    db.execute("""CREATE TEMP TABLE stats AS SELECT u,a,countif(elapsed<1)::INT activity1,
         countif(elapsed<24)::INT activity24,
         min(elapsed) FILTER(WHERE e=2)::FLOAT since_msg,
         min(elapsed) FILTER(WHERE e=1)::FLOAT since_fav,
         median(least(sec,300))::FLOAT typical,avg(least(300,sec))::FLOAT mean_dwell,
         countif(i=a)::INT anchor_repeats, countif(i=a and e=1)::INT anchor_saved
         FROM flow GROUP BY u,a""")
    db.execute("drop table p")
    db.execute("drop table flow")
    # Snapshot accumulated before start. Within-window increments are strict left prefixes.
    db.execute(f"""create temp table snap as select item_id i,
         countif(event_type='view')::int nv,countif(event_type='favorite')::int nf,
         countif(event_type='first_text_message')::int nm,min(event_time_offset_us) first_ts,max(event_time_offset_us) last_ts
         from raw semi join vocab using(item_id) where event_time_offset_us<{t0} group by item_id""")
    db.execute(f"""create temp table live as select item_id i,event_time_offset_us et,
        countif(event_type='view')::int lv,countif(event_type='favorite')::int lf,
        countif(event_type='first_text_message')::int lm from raw
        where event_time_offset_us>={t0} and event_time_offset_us<{-h * H} group by item_id,et""")
    db.execute("""create temp table item_context as select i,microcat_id m,region_id r,location_id l,
          views7,msg7,views24,fav24,msg24,buyers24,first_age,
          nv,nf,nm,first_ts,last_ts from (select item_id i,* from cat semi join vocab using(item_id))
          left join features using(i) left join snap using(i)""")
    db.execute("drop table snap")


def blocks(h, limit=100):
    start = time.monotonic()
    db = duckdb.connect(
        config={"threads": 3, "memory_limit": "3200MB", "preserve_insertion_order": False}
    )
    db.execute("set enable_progress_bar=false")
    db.execute("set max_temp_directory_size='2500MB'")
    z0 = np.load(folder(h) / "ids.npz")
    vocab = pd.DataFrame({"item_id": np.unique(z0["ids"][:, :limit])})
    db.register("vocab", vocab)
    print("vocab", h, len(vocab), flush=True)
    context(db, h)
    print("context", h, time.monotonic() - start, flush=True)
    p = folder(h)
    z = np.load(p / "ids.npz")
    ids = z["ids"]
    lengths = z["n"]
    keys = z["keys"]
    ranks = C / f"rank_{h}/data.parquet"
    origcols = COLS[2:17]
    assert origcols[-1] == "r_anchor"
    parts = ",".join(f"coalesce(b.{k},999) {k}" for k in origcols)
    extra = "pre_rank pre_score tw_rank tw_score anchor_sim interest semantic links source_count".split()
    more = ",".join("c." + col for col in extra)
    # Границы блоков проходят между покупателями. Ни одна группа кандидатов
    # не распадается при расчёте признаков и нормировке оценок.
    grouped = np.r_[0, np.flatnonzero(np.diff(keys[:, 0])) + 1, len(keys)]
    bounds = [0]
    for g in grouped[1:]:
        if g - bounds[-1] >= 2600:
            bounds.append(g)
    if bounds[-1] != len(keys):
        bounds.append(len(keys))
    counts = [0, 0]
    for lo, hi in zip(bounds, bounds[1:]):
        lengths1 = np.minimum(lengths[lo:hi], limit)
        g = np.repeat(np.arange(lo, hi), lengths1)
        pos = (
            np.arange(len(g))
            - np.repeat(np.cumsum(lengths1, dtype=np.int64) - lengths1, lengths1)
            + 1
        )
        frame = pd.DataFrame(
            dict(
                u=keys[g, 0],
                a=keys[g, 1],
                i=ids[g, pos - 1],
                pos=pos.astype("int16"),
                gid=g.astype("int32"),
            )
        )
        db.register("batch", frame)
        db.execute("""create or replace temp table sel as select b.*,q.t,q.m,q.r,q.l
                   from batch b join queries q using(u,a)""")
        assert db.execute("select count(*) from sel").fetchone()[0] == len(g)
        db.execute(f"""create or replace temp table dyn as select gid,pos,min(et) first_live,max(et) last_live,
                  sum(lv)::int lv,sum(lf)::int lf,sum(lm)::int lm,
                  sum(if(et>=t-{H},lv,0))::int views1
                  from sel join live using(i) where et<t group by gid,pos""")
        low, high = map(int, (keys[lo, 0], keys[hi - 1, 0]))
        data = db.execute(f"""with old as (from '{ranks}' where u between {low} and {high}),
                new as (from '{p}/candidates.parquet' where u between {low} and {high}),
                raw_features as (select v.gid,v.pos,
                (it.m is distinct from v.m or it.r is distinct from v.r or v.a=v.i or coalesce(ui.msgs,0)>0
                    or least(it.first_ts,dyn.first_live) is null or least(it.first_ts,dyn.first_live)>=v.t) bad,
                b.pos original_pos,coalesce(b.rrf,0) rrf,{parts},{more},
                (v.l=it.l)::int same_loc, it.views7,it.msg7,it.views24,it.fav24,it.msg24,it.buyers24,it.first_age,
                (it.msg7+.5)/(it.views7+20) conversion,(it.views24+1.)/(it.views7+7) trend,
                coalesce(ui.views,0) views,coalesce(ui.favorites,0) favorites,coalesce(ui.in_session,0) recent,
                ui.age,ui.span,ui.score24,ui.score72,ui.fav_age,pr.breadth,pr.seen,pr.saved,pr.contacts,pr.activity,pr.last_age,
                loc.local_views,loc.local_saved,loc.local_contacts,loc.local_views/(pr.seen+1.) affinity,
                coalesce(b.best,999) best,coalesce(b.votes,0) votes,
                coalesce(nv,0)+coalesce(lv,0) ivall,coalesce(nf,0)+coalesce(lf,0) ifavall,
                coalesce(nm,0)+coalesce(lm,0) imsgall,coalesce(dyn.views1,0) iv1,
                coalesce(lv,0) live_views,coalesce(lm,0) live_messages,
                (v.t-least(it.first_ts,dyn.first_live))/{H} first_seen,
                (v.t-greatest(it.last_ts,dyn.last_live))/{H} since_last,
                s.* exclude(u,a,i),st.* exclude(u,a),
                s.dwell/(st.mean_dwell+1) rel_dwell,ui.views/(1+pr.seen) share_views,
                ui.favorites/(1+pr.saved) share_saves,loc.local_contacts/(1+pr.contacts) share_contacts
                from sel v join item_context it on it.i=v.i left join dyn on dyn.gid=v.gid and dyn.pos=v.pos
                left join old b on v.u=b.u and v.a=b.a and v.i=b.i
                left join new c on v.u=c.u and v.a=c.a and v.i=c.i
                left join ui on ui.u=v.u and ui.a=v.a and ui.i=v.i
                left join profile pr on pr.u=v.u and pr.a=v.a
                left join local loc on loc.u=v.u and loc.a=v.a and loc.l=it.l
                left join seq s on s.u=v.u and s.a=v.a and s.i=v.i
                left join stats st on st.u=v.u and st.a=v.a)
            select *,(imsgall+.3)/(ivall+12) rateall,(ifavall+.8)/(ivall+12) saveall,
              ivall/greatest(first_seen,.5) velocity,live_views/(views24+1) acceleration
            from raw_features order by gid,pos""").fetchnumpy()
        db.unregister("batch")
        bad = data.pop("bad")
        assert not bad.any(), (h, lo, int(bad.sum()))
        assert len(bad) == db.execute("select count(*) from sel").fetchall()[0][0]
        for k, v in data.items():
            if k not in ["gid", "pos"]:
                # Пропуски кодируем тем же значением, что и при обучении. Ноль может
                # означать наблюдаемое отсутствие событий.
                data[k] = np.ma.filled(v.astype("float32"), -1.0)
        counts[0] += len(bad)
        counts[1] += hi - lo
        yield data
    print("processed", h, counts, round(time.monotonic() - start, 1), flush=True)
    db.close()
