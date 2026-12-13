"""Rolling backtest. The inference process sees only the truncated event log."""

import argparse
import csv
import json
from math import log2

import duckdb
import numpy as np

from predict import DATA, WORK, LOG, check_disk, process

H = 3_600_000_000


def prepare(hours):
    # All frozen supervised models finish training by -72 h, before either query window.
    assert hours in (24, 48) and hours + 6 <= 72
    cut = -hours * H
    folder = WORK / f"snapshot_{hours}"
    folder.mkdir(exist_ok=True)
    req = folder / f"eval_{hours}.parquet"
    cat = folder / "catalog.parquet"
    if not cat.exists():
        cat.symlink_to(DATA / "catalog.parquet")
    past = folder / "history.parquet"
    with duckdb.connect(config={"threads": 3, "memory_limit": "2400MB"}) as db:
        db.read_parquet(str(DATA / "history.parquet")).create_view("events")
        db.read_parquet(str(cat)).create_view("active")
        # Shift the origin so inference always sees negative offsets and cutoff zero.
        if not past.exists():
            tmp = past.with_suffix(".tmp")
            db.execute(f"""copy (select * replace(event_time_offset_us-({cut}) as event_time_offset_us)
                from events where event_time_offset_us<{cut}) to '{tmp}' (format parquet,compression zstd)""")
            tmp.replace(past)
        db.read_parquet(str(past)).create_view("past")
        assert db.sql("select max(event_time_offset_us) from past").fetchall()[0][0] < 0
        db.execute(f"""create temp table anchors as
            select user_id, item_id anchor_item_id, min(event_time_offset_us) anchor_view_offset_us,
            microcat_id,region_id
            from (select user_id,item_id,event_time_offset_us from past where event_type='view'
                  and event_time_offset_us>={-6 * H}) join active using(item_id)
            group by all""")
        db.execute(f"""create temp table goals as
            select distinct user_id,item_id,microcat_id,region_id from
            (select user_id,item_id from events where event_type='first_text_message'
             and event_time_offset_us>={cut} and event_time_offset_us<{cut + 24 * H})
            join active using(item_id)
            anti join (select user_id,item_id from past where event_type='first_text_message')
            using(user_id,item_id)""")
        # Condition the metric on nonempty targets. Only request fields go to the model.
        db.execute("""create temp table sample as
            select user_id::varchar || '_' || anchor_item_id::varchar request_id,
              user_id,anchor_item_id,anchor_view_offset_us,list(item_id order by item_id) relevant
            from anchors join goals using(user_id,microcat_id,region_id)
            where anchor_item_id<>item_id group by all""")
        db.execute(f"""copy (select * exclude(relevant) from sample order by user_id,anchor_item_id)
            to '{req}' (format parquet)""")
        truth = {
            rid: set(ids)
            for rid, ids in db.sql("select request_id,relevant from sample").fetchall()
        }
    return req, truth


def metrics(path, truth):
    discounts = [1 / log2(i + 2) for i in range(10)]
    with path.open(encoding="utf-8") as f:
        pred = {r["request_id"]: list(map(int, r["item_ids"].split())) for r in csv.DictReader(f)}
    assert pred.keys() == truth.keys()
    ndcg = []
    for rid, target in truth.items():
        gain = sum(w for w, i in zip(discounts, pred[rid]) if i in target)
        ndcg.append(gain / sum(discounts[: len(target)]))
    recall = []
    with np.load(path.parent / "pool.npz") as z:
        for (u, a), items, n in zip(z["keys"], z["ids"], z["n"], strict=True):
            target = truth[f"{u}_{a}"]
            recall.append(len(target.intersection(items[: min(n, 100)])) / len(target))
    # Missing pools and missed targets both contribute zero.
    return dict(
        queries=len(truth), recall100=sum(recall) / len(truth), ndcg10=sum(ndcg) / len(truth)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=int, choices=(24, 48), default=24)
    hours = parser.parse_args().hours
    LOG.mkdir(exist_ok=True, parents=True)
    check_disk()
    req, truth = prepare(hours)
    print("Evaluable queries", len(truth), flush=True)
    result = process(req, data=req.parent, keep_pool=True)
    report = metrics(result, truth)
    print(report)
    (LOG / f"eval_{hours}.json").write_text(json.dumps(report, indent=2))
