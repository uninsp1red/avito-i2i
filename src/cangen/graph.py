"""Generate independent shortlists, never reading labels for scoring."""

from collections import defaultdict, Counter
import duckdb
import numpy as np
from scipy import sparse
from implicit.cpu.als import AlternatingLeastSquares
from data import CACHE, H

K = 100
F = np.float32


def top(scores, ids, k):
    if len(scores) > k:
        cut = np.partition(scores, -k)[-k]
        best = np.flatnonzero(scores > cut)
        ties = np.flatnonzero(scores == cut)
        left = k - len(best)
        if len(ties) > left:
            ties = ties[np.argpartition(ids[ties], left - 1)[:left]]
        choice = np.r_[best, ties]
    else:
        choice = np.arange(len(scores))
    return choice[np.lexsort((ids[choice], -scores[choice]))]


def sparse_top(mat, k=80):
    mat = mat.tocsr()
    out = []
    for b, e in zip(mat.indptr, mat.indptr[1:]):
        if e - b > k:
            out.append((b, e, top(mat.data[b:e], mat.indices[b:e], k)))
    for b, e, idx in out:
        keep = mat.data[b + idx]
        mat.data[b:e] = 0
        mat.data[b + idx] = keep
    mat.eliminate_zeros()
    return mat


def candidates(mat, items, blocked):
    mat = mat.tocsr()
    for j, (b, e) in enumerate(zip(mat.indptr, mat.indptr[1:])):
        codes = mat.indices[b:e]
        vals = mat.data[b:e]
        best = top(vals, codes, K + len(blocked[j]))
        yield [int(i) for i in items[codes[best]] if i not in blocked[j]][:K]


def market(raw, sl):
    return {k: x[sl] for k, x in raw.items()}


def load(h):
    db = duckdb.connect(config={"threads": 3, "memory_limit": "2GB"})
    db.read_parquet(str(CACHE / f"neural_{h}/eval.parquet")).create_view("q")
    raw = db.execute(f"""SELECT m,r,u,i,l,w,hits,last_t,part
        FROM '{CACHE}/cg_{h}/graph.parquet' ORDER BY m,r,part,u,last_t DESC,i""").fetchnumpy()
    m, r = raw.pop("m"), raw.pop("r")
    bounds = np.r_[0, np.flatnonzero((m[1:] != m[:-1]) | (r[1:] != r[:-1])) + 1, len(m)]
    ranges = {(int(m[j]), int(r[j])): slice(j, k) for j, k in zip(bounds, bounds[1:])}
    groups = db.execute(
        "SELECT m,r,count(*) FROM q GROUP BY m,r ORDER BY count(*) DESC,m,r"
    ).fetchall()
    db.execute(
        "SELECT m,r,u,a,t,l,events FROM q ORDER BY count(*) OVER(PARTITION BY m,r) DESC,m,r,u,t,a"
    )
    for m, r, n in groups:
        rows = db.fetchmany(n)
        assert all(row[:2] == (m, r) for row in rows)
        if (m, r) in ranges:
            yield market(raw, ranges[m, r]), [q[2:] for q in rows]
    db.close()


def snapshot(raw, part, cut):
    end = np.searchsorted(raw["part"], part, side="right")
    if not end:
        return None
    d = market(raw, slice(end))
    assert d["last_t"].max() < cut
    # When hourly aggregates overlap, sum signals, then cap the most recent 60 distinct items.
    order = np.lexsort((-d["last_t"], d["i"], d["u"]))
    u, i = d["u"][order], d["i"][order]
    idx = np.r_[0, np.flatnonzero((u[1:] != u[:-1]) | (i[1:] != i[:-1])) + 1]
    strength = np.maximum.reduceat(d["w"][order], idx)
    freq = np.add.reduceat(d["hits"][order], idx)
    recent = order[idx]
    t = d["last_t"][recent]
    perm = np.lexsort((i[idx], -t, u[idx]))
    buyers = u[idx][perm]
    offsets = np.r_[0, np.flatnonzero(buyers[1:] != buyers[:-1]) + 1, len(buyers)]
    sel = perm[np.arange(len(perm)) - np.repeat(offsets[:-1], np.diff(offsets)) < 60]
    original = recent[sel]
    people, ui = np.unique(d["u"][original], return_inverse=True)
    items, first, ii = np.unique(d["i"][original], return_index=True, return_inverse=True)
    loc = d["l"][original][first]
    # Вес ребра затухает вдвое за 96 часов. Логарифм ограничивает вклад повторов.
    vals = (
        np.sqrt(strength[sel]) * (1 + 0.2 * np.log(freq[sel])) * np.exp2((t[sel] - cut) / (H * 96))
    ).astype(F)
    X = sparse.csr_matrix((vals, (ui, ii)), shape=(len(people), len(items)), dtype=F)
    return people, items, loc, X


def context(rows, items, people):
    idx = {int(i): j for j, i in enumerate(items)}
    uidx = {int(u): j for j, u in enumerate(people)}
    banned, anchors, users = [], [], []
    x, y, v = [], [], []
    for j, (u, a, t, l, events) in enumerate(rows):
        ban = {a}
        history = Counter()
        for event in events or ():
            i, ts, e = event.values() if isinstance(event, dict) else event
            if ts >= t:
                break
            if e == 3:
                ban.add(i)
            if i in idx:
                history[i] += (3 if e == 2 else 1) * 2 ** ((ts - t) / (48 * H))
        # Якорь добавляется один раз с фиксированным весом, даже если его уже смотрели.
        # Веса остальных опор зависят от частоты и давности взаимодействий.
        history.pop(a, None)
        seeds = history.most_common(12)
        if a in idx:
            seeds.append((a, 2.0))
        for i, w in seeds:
            x.append(j)
            y.append(idx[i])
            v.append(min(w, 3.0))
        banned.append(ban)
        anchors.append(idx.get(a, -1))
        users.append(uidx.get(u, -1))
    Q = sparse.csr_matrix((v, (x, y)), shape=(len(rows), len(items)), dtype=F)
    return Q, np.asarray(anchors), np.asarray(users), banned


def scaled(X, w):
    return X.multiply(np.asarray(w, dtype=F)).tocsr()


def remove_self(M, users):
    M = M.tocsr()
    rows = np.repeat(np.arange(len(users)), np.diff(M.indptr))
    M.data[users[rows] == M.indices] = 0
    M.eliminate_zeros()
    return M


def swing(X, anchors):
    # Bounded Swing: up to 24 buyers, preferring short profiles.
    from itertools import combinations

    B = X.tocsc()
    sizes = np.diff(X.indptr)
    cache = {}
    profiles = {}
    for a in set(anchors):
        if a < 0:
            cache[a] = {}
            continue
        us = B.indices[B.indptr[a] : B.indptr[a + 1]]
        us = us[np.argsort(sizes[us], kind="stable")[:24]]
        for u in us:
            if u not in profiles:
                profiles[u] = set(X.indices[X.indptr[u] : X.indptr[u + 1]].tolist())
        score = defaultdict(float)
        for u, v in combinations(us, 2):
            common = profiles[u] & profiles[v]
            if len(common) > 1:
                w = 1 / (1 + len(common))
                for i in common:
                    if i != a:
                        score[i] += w
        cache[a] = score
    ri, ci, val = [], [], []
    for j, a in enumerate(anchors):
        for i, s in cache[a].items():
            ri.append(j)
            ci.append(i)
            val.append(s)
    return sparse.csr_matrix((val, (ri, ci)), shape=(len(anchors), X.shape[1]), dtype=F)


def als(X, Q, items, banned):
    # В ALS допускаем объявления как минимум с тремя покупателями.
    # На малых матрицах пропускаем этот источник, сохраняя строку для каждого запроса.
    active = np.flatnonzero(np.asarray(X.getnnz(axis=0)) >= 3)
    if len(active) < 64 or X.shape[0] < 64:
        return [[] for _ in banned]
    train = X[:, active]
    model = AlternatingLeastSquares(
        factors=32, iterations=6, regularization=0.1, num_threads=2, random_state=42, alpha=1.0
    )
    model.fit(train * 10, show_progress=False)
    q = Q[:, active]
    emb = model.recalculate_user(np.arange(q.shape[0]), q * 10)
    emb = np.atleast_2d(emb)
    result = []
    for b in range(0, len(banned), 128):
        scores = emb[b : b + 128] @ model.item_factors.T
        for j, s in enumerate(scores, b):
            if q.indptr[j] == q.indptr[j + 1]:
                result.append([])
                continue
            pick = top(s, active, K + len(banned[j]))
            result.append([int(i) for i in items[active[pick]] if i not in banned[j]][:K])
    return result


def generate(snap, rows, online=False):
    people, items, loc, X = snap
    Q, A, U, banned = context(rows, items, people)
    degree = np.diff(X.indptr).astype(F)
    pop = np.asarray(X.getnnz(axis=0), dtype=F)
    out = {}

    def emit(name, mat):
        out[name] = list(candidates(mat, items, banned))

    # Weighted user neighbors from a query-time profile, explicitly excluding self.
    norm = np.sqrt(np.asarray(X.power(2).sum(axis=1)).ravel() + 1)
    sim = remove_self(scaled(Q @ (X.T), 1 / norm), U)
    user = sparse_top(sim, 80).power(2) @ X
    emit("user", user)
    emit(
        "geo",
        scaled(user, 1 / (pop + 4) ** 0.18).multiply(
            1.0 + (np.asarray([row[3] for row in rows])[:, None] == loc) * 1.5
        )
        if len(rows) * len(items) < 500000
        else location_boost(user, pop, loc, rows),
    )
    # Three-step random walk with inverse item popularity (RP3beta).
    binary = X.copy()
    binary.data[:] = 1.0
    walk = remove_self(scaled(Q, 1 / (pop + 2)) @ binary.T, U)
    rp = scaled(walk, 1 / degree) @ binary
    emit("rp3", scaled(rp, (pop + 1) ** -0.35))
    if not online:
        emit("p3", rp)
        # BM25 documents are items, terms are buyers.
        bm = X.copy()
        idf = np.log1p((len(items) - degree + 0.5) / (degree + 0.5))
        den = 1.2 * (0.25 + 0.75 * pop / pop.mean())
        bm.data *= 2.2 / (bm.data + den[bm.indices])
        bm = scaled(bm, idf[:, None])
        emit("bm25", remove_self(Q @ bm.T, U) @ bm)
        # Directed high-value transitions from common buyers.
        emit("strong", scaled(user, (pop + 2) ** -0.5))
        emit("swing", swing(X, A))
        out["als"] = als(X, Q, items, banned)
        anchor = sparse.csr_matrix(
            (np.ones((A >= 0).sum(), F), (np.flatnonzero(A >= 0), A[A >= 0])), shape=Q.shape
        )
        emit(
            "anchor",
            scaled(
                remove_self(anchor @ X.T, U).multiply((1 / norm)[None, :]) @ X,
                1 / (pop + 5) ** 0.35,
            ),
        )
    return out


def location_boost(user, pop, loc, rows):
    z = scaled(user, 1 / (pop + 4) ** 0.18)
    same = np.repeat([row[3] for row in rows], np.diff(z.indptr)) == loc[z.indices]
    z.data[same] *= 2.5
    return z
