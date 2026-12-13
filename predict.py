"""Generate predictions from raw Parquet, with isolated caches per market shard."""

from pathlib import Path
import argparse
import os
import shutil
import sys
import subprocess
import time
import json
from concurrent.futures import ThreadPoolExecutor
import duckdb

ROOT = Path(__file__).resolve().parent
DATA = (ROOT / "public_dataset").resolve()
WORK = ROOT / ".work"
LOG = WORK / "logs"
STAGES = [
    "src/boost/early.py",
    "src/boost/windows.py",
    "src/rerank/pairs.py",
    "src/rerank/generate.py",
    "scripts/rank.py",
]


def split_requests():
    """Never split a market across workers. Keep the 31,038 common rows identical."""
    db = duckdb.connect(config={"threads": 2})
    req = DATA / "requests.parquet"
    extra = DATA / "requests_extra.parquet"
    assert (
        db.sql(f"select count(*) from (from '{req}' except all from '{extra}')").fetchall()[0][0]
        == 0
    )
    db.execute(f"""create temp table extra as select q.*,microcat_id m,region_id r from '{extra}' q
        anti join '{req}' using(request_id) join '{DATA}/catalog.parquet' on anchor_item_id=item_id""")
    markets = db.sql("select m,r,count(*) from extra group by 1,2 order by 3 desc,1,2").fetchall()
    # Каждую следующую пару «микрокатегория, регион» целиком отдаём наименее
    # загруженной части. Так для одного сегмента не приходится дважды строить граф.
    loads = [0] * 12
    assign = []
    for m, r, n in markets:
        j = loads.index(min(loads))
        loads[j] += n
        assign.append((m, r, j))
    db.execute("create temp table mapping(m int,r int,j int)")
    db.executemany("insert into mapping values(?,?,?)", assign)
    parts = []
    for j in range(len(loads)):
        src = WORK / f"part{j:02d}.parquet"
        db.execute(
            f"copy (select * exclude(m,r,j) from extra join mapping using(m,r) where j={j} order by request_id) to '{src}' (format parquet)"
        )
        parts.append(src)
    db.close()
    print("Additional requests", loads, flush=True)
    return parts


def check_disk():
    if shutil.disk_usage(ROOT).free < 20 * 2**30:
        raise RuntimeError("Less than 20 GiB free")


def run_stage(job, script):
    tag = job.name + "_" + Path(script).stem
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        OMP_NUM_THREADS="3",
        PYTHONDONTWRITEBYTECODE="1",
    )
    if sys.platform == "darwin":
        import sysconfig

        lib = Path(sysconfig.get_paths()["purelib"]) / "torch/lib"
        env["DYLD_LIBRARY_PATH"] = str(lib) + os.pathsep + env.get("DYLD_LIBRARY_PATH", "")
    start = time.monotonic()
    print(time.ctime(), tag, flush=True)
    check_disk()
    with (LOG / f"{tag}.log").open("w") as stream:
        cmd = [sys.executable, "-u", str(job / script), "0"]
        with subprocess.Popen(
            cmd, cwd=job, stdout=stream, stderr=subprocess.STDOUT, env=env
        ) as proc:
            try:
                while proc.poll() is None:
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        check_disk()
            finally:
                if proc.poll() is None:
                    proc.terminate()
            if proc.returncode:
                raise RuntimeError(f"See {LOG}/{tag}.log")
    with (LOG / "runs.jsonl").open("a") as f:
        print(
            json.dumps(
                dict(
                    stage=tag,
                    seconds=round(time.monotonic() - start, 2),
                    free_gib=round(shutil.disk_usage(ROOT).free / 2**30, 2),
                )
            ),
            file=f,
        )


def process(src, *, data=DATA, keep_pool=False):
    job = WORK / src.stem
    result = job / "predictions.csv"
    if (job / "done").exists() and result.exists():
        return result
    job.mkdir(exist_ok=True)
    for p, target in [("public_dataset", data), ("requests.parquet", src)]:
        if not (job / p).exists():
            (job / p).symlink_to(target)
    # Modules write market-specific intermediates relative to their own location.
    for folder in ["src", "scripts"]:
        shutil.copytree(
            ROOT / folder,
            job / folder,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("__pycache__", "cache"),
        )
    (job / "src/cache").mkdir(exist_ok=True)
    for k, script in enumerate(STAGES):
        # Метка появляется только после успешного этапа. Кеш относится к одной версии
        # данных, кода и весов. При их смене нужен новый каталог .work.
        flag = job / f"{k}.ok"
        if flag.exists():
            continue
        run_stage(job, script)
        flag.touch()
    assert result.exists()
    if keep_pool:
        shutil.copyfile(job / "src/cache/rr_0/ids.npz", job / "pool.npz")
    (job / "done").touch()
    shutil.rmtree(job / "src/cache")
    return result


def main():
    from validate import compare, export

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--extra", action="store_true", help="Also infer requests_extra.parquet")
    mode.add_argument(
        "--extract",
        action="store_true",
        help="Export the submitted subset from archived predictions without inference",
    )
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    if args.extract:
        out = export([ROOT / "answer_extra.csv"], subset=True)
        if not compare(out, ROOT / "answer.csv"):
            raise RuntimeError("Archived predictions disagree")
        return
    LOG.mkdir(exist_ok=True, parents=True)
    main_part = process(DATA / "requests.parquet")
    out = export([main_part])
    if (ROOT / "answer.csv").exists():
        compare(out, ROOT / "answer.csv")
    if args.extra:
        inputs = split_requests()
        with ThreadPoolExecutor(args.workers) as pool:
            parts = list(pool.map(process, inputs))
        out = export([main_part, *parts], extra=True)
        if (ROOT / "answer_extra.csv").exists():
            compare(out, ROOT / "answer_extra.csv")


if __name__ == "__main__":
    main()
