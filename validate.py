"""Read the actual UTF-8 bytes back, independently of the prediction code."""

from pathlib import Path
import sys
import json

R = Path(__file__).resolve().parent
L = R / "outputs"
import csv
import re
import hashlib
import duckdb
from collections import Counter


def check(file, extra=False, requests=None):
    L.mkdir(exist_ok=True)
    suffix = "_extra" if extra else ""
    if not extra:
        assert file.stat().st_size <= 5_000_000
    hist = R / "public_dataset/history.parquet"
    cat = R / "public_dataset/catalog.parquet"
    req = requests or R / f"public_dataset/requests{suffix}.parquet"
    db = duckdb.connect(config={"threads": 3, "memory_limit": "2400MB"})
    db.execute(f"""create temp table q as select request_id rid,user_id u,anchor_item_id a,anchor_view_offset_us t,
        microcat_id m,region_id r from '{req}' left join '{cat}' on anchor_item_id=item_id""")
    keys = {r[0] for r in db.sql("select rid from q").fetchall()}
    assert len(keys) == db.sql(f"select count(*) from '{req}'").fetchall()[0][0]
    seen = set()
    sizes = Counter()
    with file.open("r", encoding="utf-8", newline="") as f:
        assert f.readline().rstrip("\r\n") == "request_id,item_ids"
        for rid, value in csv.reader(f, strict=True):
            assert rid in keys and rid not in seen, rid
            seen.add(rid)
            assert not value or re.fullmatch(r"-?[0-9]+( -?[0-9]+){0,9}", value), rid
            ids = list(map(int, value.split()))
            assert len(ids) == len(set(ids)), rid
            sizes[len(ids)] += 1
    assert keys == seen
    db.execute(f"""create temp table result as select request_id rid,coalesce(item_ids,'') items
      from read_csv('{file}',header=true,all_varchar=true,delim=',')""")
    db.execute("""create temp table chosen as select rid,unnest(string_split(items,' '))::int i
      from result where items<>''""")
    db.execute(
        f"create temp table messages as select distinct user_id u,item_id i from '{hist}' semi join q on user_id=q.u where event_type='first_text_message'"
    )
    stats = db.sql(f"""select count(*) n,countif(i=a) anchor,countif(item_id is null) missing,
        countif(microcat_id is distinct from m) category_mismatch,countif(region_id is distinct from r) region_mismatch,
        countif(msg.i is not null) contacted
        from (select rid,u,a,m,r,i from chosen join q using(rid)) x
        left join '{cat}' on x.i=item_id left join messages msg using(u,i)""")
    names = stats.columns
    counts = dict(zip(names, stats.fetchall()[0]))
    assert counts["n"] == sum(k * v for k, v in sizes.items())
    assert not any(v for k, v in counts.items() if k != "n"), counts
    db.execute("""create temp table short as select q.*,if(items='',0,len(string_split(items,' '))) n
        from result join q using(rid) where items='' or len(string_split(items,' '))<10""")
    # Keep the request even when every item in the market has a prior contact.
    shortages = db.sql(f"""with c as (select item_id i,microcat_id m,region_id r from '{cat}'
         semi join short on microcat_id=short.m and region_id=short.r),
        firsts as (select item_id i,min(event_time_offset_us) ts from '{hist}' semi join c on c.i=item_id group by 1)
        select rid,n,countif(c.i<>a and msg.i is null) catalog_available,
        countif(c.i<>a and msg.i is null and ts<t) seen_before
        from short left join c using(m,r) left join firsts using(i)
        left join messages msg on msg.u=short.u and msg.i=c.i
        group by rid,n order by rid""").fetchall()
    assert len(shortages) == len(keys) - sizes[10] and all(
        n == avail for _, n, avail, prior in shortages
    ), (len(shortages), len(keys) - sizes[10], [row for row in shortages if row[1] != row[2]][:5])
    report = dict(
        requests=len(keys),
        rows_by_length=dict(sorted(sizes.items())),
        **counts,
        short_lists=[
            dict(request_id=k, length=n, catalog_available=avail, known_at_request=prior)
            for k, n, avail, prior in shortages
        ],
        bytes=file.stat().st_size,
        sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
    )
    (L / f"validation{suffix}.json").write_text(json.dumps(report, indent=2))
    print(report.keys(), len(keys), sizes, counts)
    db.close()
    return report


def export(parts, extra=False, *, subset=False):
    """Align predictions to the original Parquet order, validating before publication."""
    L.mkdir(exist_ok=True)
    suffix = "_extra" if extra else ""
    out = L / f"answer{suffix}.csv"
    tmp = out.with_suffix(".tmp")
    how = "inner" if subset else "left"
    with duckdb.connect(config={"threads": 2}) as db:
        src = [str(f) for f in parts]
        db.execute(f"""copy (with q as (select request_id,row_number() over() ord from '{R}/public_dataset/requests{suffix}.parquet')
            select p.request_id,p.item_ids from read_csv({src},header=true,all_varchar=true,delim=',') p
            {how} join q using(request_id) order by ord) to '{tmp}' (format csv,header true)""")
    check(tmp, extra)
    tmp.replace(out)
    return out


def compare(actual, reference):
    """Compare by request_id, keeping rank changes separate from changes of membership."""
    with reference.open(encoding="utf-8") as f:
        ref = {row["request_id"]: row["item_ids"].split() for row in csv.DictReader(f)}
    changed = top1 = composition = 0
    with actual.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            a = ref.pop(row["request_id"])
            b = row["item_ids"].split()
            changed += a != b
            top1 += a[:1] != b[:1]
            composition += set(a) != set(b)
    assert not ref
    identical = hashlib.file_digest
    with actual.open("rb") as a, reference.open("rb") as b:
        same = identical(a, "sha256").digest() == identical(b, "sha256").digest()
    print(
        dict(
            changed=changed, top1_changed=top1, composition_changed=composition, byte_identical=same
        )
    )
    return same


if __name__ == "__main__":
    for name in sys.argv[1:] or ["answer.csv"]:
        path = Path(name)
        check(path, extra="_extra" in path.name)
