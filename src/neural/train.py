"""Train locally, write ranked IDs and raw scores for reuse without refitting."""

from pathlib import Path
import time
import json
import hashlib
import platform
import sys
import random
import numpy as np
import duckdb
import torch
from models import AutoRec
from prepare import CACHE

HERE = Path(__file__).parent.resolve()


def packed(i, e, starts, ends, length):
    n = np.minimum(ends - starts, length)
    idx = (ends - n)[:, None] + np.arange(length)
    valid = idx < ends[:, None]
    idx[~valid] = 0
    return tuple(torch.from_numpy(np.where(valid, x[idx], 0).astype(np.int64)) for x in (i, e))


def blocks(u, i, e, length):
    edges = np.r_[0, np.flatnonzero(u[1:] != u[:-1]) + 1, len(u)]
    sizes = np.diff(edges)
    widths = sorted(set([min(5, length), min(11, length), length]))
    low = 1
    data = []
    for w in widths:
        take = (sizes > low) & ((sizes <= w) | (w == length))
        low = w
        if take.any():
            data.append(packed(i, e, edges[:-1][take], edges[1:][take], w))
    return data


def fit(model, data, args):
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, foreach=True)
    stats = []
    for epoch in range(args.epochs):
        total = n = 0
        batches = [(x, e, j) for x, e in data for j in torch.randperm(len(x)).split(args.batch)]
        for b in torch.randperm(len(batches)).tolist():
            x, e, j = batches[b]
            opt.zero_grad(set_to_none=True)
            loss = model.loss(x[j], e[j], args.negatives)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(j)
            n += len(j)
        if not np.isfinite(total):
            raise ArithmeticError("Non-finite training loss")
        stats.append([total, n])
    model.eval()
    return stats


def make_query(a, t, events, idx, length):
    seq = []
    blocked = {a}
    for event in events or []:
        i, ts, e = event.values() if isinstance(event, dict) else event
        if ts >= t:
            break
        if e == 3:
            blocked.add(i)
        if i in idx:
            seq.append((idx[i], e))
    # События с временем t отсекаются выше. Сам просмотр известен из запроса,
    # поэтому явно добавляем только его, если якорь есть в словаре.
    if a in idx:
        seq.append((idx[a], 1))
    return seq[-length:], blocked


@torch.no_grad()
def predict(model, vocab, rows, args):
    idx = {int(i): j + 1 for j, i in enumerate(vocab)}
    for off in range(0, len(rows), 256):
        sample = rows[off : off + 256]
        x = torch.zeros((len(sample), args.length), dtype=torch.long)
        e = x.clone()
        forbidden = []
        for j, (u, a, t, events) in enumerate(sample):
            seq, blocked = make_query(a, t, events, idx, args.length)
            if args.shuffle and seq:
                # Keep the actual anchor fixed. Shuffle only earlier tokens and their event types together.
                end = len(seq) - int(a in idx)
                past = seq[:end]
                random.Random(f"{args.seed}/{u}/{a}").shuffle(past)
                seq = past + seq[end:]
            if seq:
                x[j, : len(seq)], e[j, : len(seq)] = torch.tensor(seq).T
            forbidden.append([idx[i] for i in blocked if i in idx])
        scores = model.score(x, e)
        scores[:, 0] = -torch.inf
        for j, ids in enumerate(forbidden):
            scores[j, ids] = -torch.inf
        vals, ids = scores.topk(100, dim=1)
        for j, (u, a, t, _) in enumerate(sample):
            n = int((x[j] != 0).sum())
            k = int(torch.isfinite(vals[j]).sum()) if n else 0
            yield [u, a, n, vocab[ids[j, :k].numpy() - 1].tolist(), vals[j, :k].tolist()]


def execute(args):
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    folder = CACHE / f"neural_{args.hours}"
    run = f"{args.name}_{args.hours}"
    dest = HERE / "logs"
    dest.mkdir(exist_ok=True)
    start = time.monotonic()
    config = dict(
        args=vars(args),
        versions=dict(
            python=sys.version.split()[0],
            torch=torch.__version__,
            duckdb=duckdb.__version__,
            numpy=np.__version__,
            machine=platform.machine(),
        ),
        command=" ".join(sys.argv),
        sources={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (HERE / "models.py", HERE / "train.py", HERE / "prepare.py")
        },
    )
    (dest / f"{run}.json").write_text(json.dumps(config, indent=2) + "\n")
    print(config, flush=True)
    db = duckdb.connect(config={"threads": 3, "memory_limit": "2GB"})
    for p in ("vocab", "train", "eval"):
        db.read_parquet(str(folder / f"{p}.parquet")).create_view("q" if p == "eval" else p)
    vocab = dict(db.execute("SELECT (m,r),list(i ORDER BY idx) FROM vocab GROUP BY 1").fetchall())
    # Group training data independently of test labels. All partitions are within one market.
    train = db.execute("SELECT m,r,u,idx,e FROM train ORDER BY m,r,u,t,idx,e").fetchnumpy()
    m, r = train.pop("m"), train.pop("r")
    bounds = np.r_[0, np.flatnonzero((m[1:] != m[:-1]) | (r[1:] != r[:-1])) + 1, len(m)]
    ranges = {(int(m[j]), int(r[j])): slice(j, k) for j, k in zip(bounds, bounds[1:])}
    del m, r
    # Retrieve only markets with requests. No targets or baseline positions enter training.
    groups = db.execute(
        "SELECT m,r,count(*) FROM q GROUP BY m,r ORDER BY count(*) DESC,m,r"
    ).fetchall()
    db.execute(
        "SELECT m,r,u,a,t,events FROM q ORDER BY count(*) OVER(PARTITION BY m,r) DESC,m,r,u,t,a"
    )
    counts = np.zeros((args.epochs, 2))
    seen = markets = 0

    print("loaded", round(time.monotonic() - start, 1), flush=True)
    with (folder / f"{args.name}.jsonl").open("w") as f, (dest / f"{run}.csv").open("w") as log:
        print(
            "m,r,items,queries,train_profiles,seconds,"
            + ",".join(f"loss_{j + 1}" for j in range(args.epochs)),
            file=log,
        )
        for j, (m, r, n) in enumerate(groups):
            batch = db.fetchmany(n)
            assert all((m, r) == tuple(row[:2]) for row in batch)
            if (m, r) not in ranges:
                continue
            tick = time.monotonic()
            sl = ranges[m, r]
            items = np.asarray(vocab[m, r])
            torch.manual_seed((args.seed + 31 * m + r) % (2**32))
            model = AutoRec(len(items), args.dim)
            data = blocks(*(train[k][sl] for k in ("u", "idx", "e")), args.length)
            if not data:
                continue
            stats = np.array(fit(model, data, args))
            counts += stats
            for pred in predict(model, items, [row[2:] for row in batch], args):
                f.write(json.dumps(pred, separators=(",", ":")) + "\n")
            seen += n
            markets += 1
            print(
                m,
                r,
                len(items),
                n,
                int(stats[0, 1]),
                round(time.monotonic() - tick, 3),
                *(round(v, 5) for v in stats[:, 0] / stats[:, 1]),
                sep=",",
                file=log,
                flush=True,
            )
            if markets <= 4 or markets % 50 == 0:
                print(run, markets, seen, round(time.monotonic() - start, 1), flush=True)
    config.update(
        seconds=round(time.monotonic() - start, 2),
        trained_markets=markets,
        queries_in_markets=seen,
        train_profiles=int(counts[0, 1]),
        losses=(counts[:, 0] / counts[:, 1]).tolist(),
    )
    (dest / f"{run}.json").write_text(json.dumps(config, indent=2) + "\n")
    print(config, flush=True)
