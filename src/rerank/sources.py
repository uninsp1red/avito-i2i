import sys
import duckdb
import time
from pairs import B, C, H, path

sys.path.insert(0, str(B.parent / "expansion"))
import retrieval as rt

sys.path.insert(0, str(B.parent / "semantic"))
from retrieve import residual
import torch
import numpy as np
from collections import Counter
from itertools import zip_longest

METHODS = ["direct", "multi", "relevance", "pair", "semantic", "mix", "adaptive", "pre"]


def vec(x):
    return x / np.maximum(1e-6, np.linalg.norm(x, axis=-1, keepdims=True))


def interests(seq, emb, g):
    # Weighted spherical clustering on up to 100 distinct items; never collapse centroids for retrieval.
    weights = Counter()
    for i, age, e in seq:
        weights[i] += (1, 4, 2)[e] * 2 ** (-age / 72)
    keys = weights.most_common(100)
    if len(keys) < 3:
        return g[:, None]
    mat = emb[[i for i, w in keys]]
    w = np.array([w for i, w in keys], np.float32)
    k = min(3, 1 + len(w) // 5)
    centers = mat[[0]]
    for _ in range(k - 1):
        idx = np.argmax((1 - (mat @ centers.T).max(1)) * np.sqrt(w))
        centers = np.vstack([centers, mat[idx]])
    for _ in range(4):
        labels = (mat @ centers.T).argmax(1)
        centers = vec(((np.arange(k)[:, None] == labels) * w) @ mat)
    mass = np.bincount(labels, weights=w, minlength=k).astype("float32")
    return centers.T * (0.8 + 0.2 * mass / max(mass))


def blocks(db, h, kind):
    d = db.execute(f"select * from '{path(h)}/{kind}.parquet' order by a,i").fetchnumpy()
    key = d.pop("a")
    starts = np.r_[0, np.flatnonzero(key[1:] != key[:-1]) + 1, len(key)]
    return {int(key[b]): slice(b, e) for b, e in zip(starts, starts[1:])}, d


def top(s, ids, k):
    if len(s) <= k:
        j = np.arange(len(s))
    else:
        cut = np.partition(s, len(s) - k)[-k]
        j = np.flatnonzero(s >= cut)
    return j[np.lexsort((ids[j], -s[j]))][:k]


def combine(lists):
    return list(dict.fromkeys(i for row in zip_longest(*lists) for i in row if i is not None))


def candidates(h):
    assert h == 0
    db = duckdb.connect(config={"threads": 3})
    t0 = -(h + 6) * H
    meta = {
        a: (n, ts, r) for a, n, ts, r in db.execute(f"from '{path(h)}/anchors.parquet'").fetchall()
    }
    groups, edges = blocks(db, h, "edges")
    buckets, updates = blocks(db, h, "updates")
    base = {
        (u, a): (t, items)
        for u, a, t, items in db.execute(f"""select u,a,t,items from '{C}/{h}/queries.parquet'
        join (select u,a,list(i order by pos) items from '{C}/rank_{h}/ranks.parquet' group by u,a) using(u,a)""").fetchall()
    }
    db.close()
    teacher = rt.Towers()
    weights = rt.B
    teacher.load_state_dict(torch.load(weights / "tower.pt", weights_only=True))
    teacher.eval()
    tally = Counter()
    for ids, lookup, x, emb, graph, profiles in rt.markets(h, False):
        code, _ = residual(emb)
        pop = np.expm1(4 * x[:, 0])
        item = teacher.item(torch.from_numpy(x)).detach().numpy()
        attr = 0.4 * x[:, 3] + 0.2 * x[:, 4] + 0.7 * x[:, 6] + 0.1 * x[:, 5]
        # Smoothed click-to-contact proxy at each prefix of the residual code.
        back = np.full(len(ids), attr.mean(), np.float32)
        for level in range(1, 4):
            key = code[:, :level] @ np.array([1024, 32, 1])[:level]
            cnt = np.bincount(key)
            back = ((np.bincount(key, weights=attr)[key] + 10 * back) / (cnt[key] + 10)).astype(
                "float32"
            )

        def locate(items):
            return np.searchsorted(ids, items).clip(max=len(ids) - 1)

        for key, seq, size, blocked, u, p, g, _ in profiles:
            t, orig = base[key]
            if len(orig) < 100:
                continue
            a = key[1]
            n, first, recent = meta.get(a, (0, None, 0))
            # Новые и популярные опоры обновляем ежечасно, остальные раз в три часа.
            # Округляем время вниз, чтобы не использовать незавершённый интервал.
            period = 1 if (recent >= 5 or n >= 40 or first is None or first >= t0 - 24 * H) else 3
            snap = t0 + ((t - t0) // (period * H)) * period * H
            assert t0 <= snap <= t
            tally[f"period{period}"] += 1
            ai = lookup.get(a)
            anchor = emb[ai] if ai is not None else p
            ac = graph[ai] if ai is not None else g
            # При 12 просмотрах вклад опоры и профиля равный. Без вектора опоры
            # семантический канал полностью опирается на профиль и групповые статистики.
            lam = n / (n + 12) if ai is not None else 0
            groupslice = groups.get(a, slice(0, 0))
            old = edges["i"][groupslice]
            update = buckets.get(a, slice(0, 0))
            live = updates["ready"][update] < snap
            fresh = updates["i"][update][live]
            assert np.all(updates["ready"][update][live] < t)
            centers = interests(seq, graph, g)
            z = teacher.user(torch.from_numpy(u)).detach().numpy()
            # Search all snapshot items. Restrict expensive pair scoring to the candidate union.
            sim = graph @ ac
            rel = 0.65 * sim + 0.35 * (emb @ anchor)
            multi = (graph @ centers).max(1)
            tower = (
                z[0] * (emb @ p) * item[:, 0]
                + z[1] * (graph @ g) * item[:, 1]
                + item[:, 2:] @ z[2:]
            )
            sem = 0.5 * (graph @ g) + 0.25 * back + 0.25 * rel
            if ai is not None:
                sem += 0.08 * (code[:, 0] == code[ai, 0]) + 0.08 * (
                    (code[:, :2] == code[ai, :2]).all(1)
                )
            semantic = lam * (0.7 * rel + 0.3 * attr) + (1 - lam) * sem
            exclude = blocked.union(orig[:88])
            banned = [lookup[i] for i in exclude if i in lookup]
            vectors = (tower, rel, multi, semantic)
            old_values = [arr[banned].copy() for arr in vectors]
            for arr in vectors:
                arr[banned] = -np.inf

            def pick(arr, k):
                ii = top(arr, ids, k)
                return ids[ii[np.isfinite(arr[ii])]].tolist()

            tw = pick(tower, 48)
            mi = pick(multi, 36)
            si = pick(semantic, 36)
            near = pick(rel, 120)
            attractive = sorted(near, key=lambda i: -attr[lookup[i]])[:36]

            # Independent directed and session channels, restricted to eligible items.
            def channel(s, ii):
                j = top(s, ii, 36 + len(exclude))
                return [int(ii[k]) for k in j if s[k] > 0 and ii[k] not in exclude][:36]

            cols = [edges["msg" + str(k)][groupslice].astype("float32") for k in range(5)]
            contact = sum(w * np.log1p(c) for w, c in zip([0.1, 0.15, 0.2, 0.4, 0.15], cols))
            vv = edges["vv"][groupslice]
            fav = edges["fav"][groupslice]
            fm = edges["fm"][groupslice]
            mm = edges["mm"][groupslice]
            prox = edges["proximity"][groupslice]
            oi = locate(old)
            freq = np.where(ids[oi] == old, pop[oi], 0)
            directed = contact / (freq + 5) ** 0.28
            direct = channel(directed, old)
            pair = (prox + 0.6 * contact + 0.5 * vv + 1.5 * fav + fm + mm) / (freq + 5) ** 0.35
            static = channel(pair, old)
            if len(fresh):
                values = updates["weight"][update][live]
                merged, inv = np.unique(np.r_[old, fresh], return_inverse=True)
                newscore = np.bincount(
                    inv, weights=np.r_[pair, values / (pop[locate(fresh)] + 5) ** 0.35]
                )
                adaptive = channel(newscore, merged)
                tally["updates"] += 1
            else:
                adaptive = static
            lists = [
                direct,
                mi,
                attractive,
                static,
                si,
                combine(
                    [direct, channel(fav, old), channel(fm + mm, old), channel(vv, old), tw, mi, si]
                )[:36],
                adaptive,
            ]
            assert all(not exclude.intersection(li) for li in lists)
            # Candidate model features use source positions and scores, no target or raw identifiers.
            union = np.array(list(dict.fromkeys(orig[88:] + tw + sum(lists, []))), np.int32)
            j = locate(union)
            # searchsorted возвращает позицию вставки даже для отсутствующего товара.
            # Маска не даёт приписать ему признаки соседнего вектора.
            ok = ids[j] == union
            row = {i: r for r, i in enumerate(union.tolist())}
            ranks = np.full((len(row), 9), 999, np.float32)
            for col, li in enumerate([orig[88:], tw, *lists]):
                for r, i in enumerate(li):
                    ranks[row[i], col] = r + 1
            features = np.column_stack([tower[j], multi[j], semantic[j], rel[j], back[j], x[j]])
            features[~ok] = -2
            extra = np.zeros((len(row), 7), np.float32)
            if len(old):
                k = np.searchsorted(old, union).clip(max=len(old) - 1)
                extra = np.column_stack([vv, fav, fm, mm, prox, contact, pair])[k]
                extra[old[k] != union] = 0
            hist = Counter(i for i, age, e in seq)
            features = np.column_stack(
                [
                    ranks,
                    (ranks < 999).sum(1),
                    features,
                    extra,
                    [hist[i] if valid else 0 for i, valid in zip(j, ok)],
                    np.tile([size, n, recent], (len(j), 1)),
                ]
            ).astype("float32")
            assert np.isfinite(features).all()
            if sum(tally[k] for k in ("period1", "period3")) % 10000 == 0:
                print(h, tally, time.ctime(), flush=True)
            # Restore similarities for the protected prefix after selecting new candidates.
            for arr, saved in zip(vectors, old_values):
                arr[banned] = saved
            whole = np.r_[np.array(orig[:88], np.int32), union]
            ix = locate(whole)
            v = np.column_stack([arr[ix] for arr in vectors])
            v[ids[ix] != whole] = -2
            yield key, orig, union, features, v
    print(h, tally, time.ctime(), flush=True)
