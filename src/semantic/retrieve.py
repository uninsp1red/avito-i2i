from setup_data import np, g, F, norm, json
from scipy.sparse import csr_matrix


def nearest(x, c):
    return (2 * (x @ c.T) - (c * c).sum(1)).argmax(1)


def residual(x):
    rng = np.random.default_rng(42)
    # Каждый из трёх уровней кодирует остаток после предыдущего уровня.
    # Поэтому общий префикс обозначает сходство разной степени детализации.
    rem = x.copy()
    codes = []
    sample = rng.choice(len(x), min(4096, len(x)), replace=False)
    for _ in range(3):
        data = rem[sample]
        centers = data[rng.choice(len(data), 32, replace=False)].copy()
        for step in range(8):
            idx = nearest(data, centers)
            a = csr_matrix((np.ones(len(idx), F), (idx, np.arange(len(idx)))), shape=(32, len(idx)))
            n = np.bincount(idx, minlength=32)
            centers[n > 0] = (a @ data)[n > 0] / n[n > 0, None]
        c = nearest(rem, centers)
        codes.append(c)
        rem -= centers[c]
    return np.stack(codes, axis=1), norm(x - rem)


def prefix(codes, Q):
    # Each matching prefix contributes the query mass on that prefix.
    out = []
    ids = np.zeros(len(codes), np.int32)
    for k in range(codes.shape[1]):
        ids = ids * 32 + codes[:, k]
        unique, inv = np.unique(ids, return_inverse=True)
        assignment = csr_matrix(
            (np.ones(len(ids), F), (np.arange(len(ids)), inv)), shape=(len(ids), len(unique))
        )
        out.append((inv, Q @ assignment))
    return out


def write_market(f, rows, d, features, pref=None):
    ids = d["items"]
    q = csr_matrix((d["vals"], d["indices"], d["indptr"]), shape=(len(rows), len(ids)))
    pop = d["pop"]
    views = {k: (norm(q @ x), x) for k, x in features.items()}
    codes = prefix(pref, q) if pref is not None else []
    for b in range(0, len(rows), 48):
        batch = rows[b : b + 48]
        out = [{} for _ in batch]

        def add(key, scores):
            for m, (_, a, t, l, ban) in enumerate(batch):
                s = scores[m]
                if not s.max() > 0:
                    continue
                chosen = g.top(s, ids, 100 + len(ban))
                blocked = set(ban)
                out[m][key] = [int(i) for i in ids[chosen] if i not in blocked][:100]

        for k, (ctx, x) in views.items():
            add(k, ctx[b : b + 48] @ x.T)
        if codes:
            score = np.zeros((len(batch), len(ids)), F)
            for level, (idx, w) in enumerate(codes):
                score += (4**level) * w[b : b + 48].toarray()[:, idx]
            # Popularity breaks collisions. No match means no recommendation.
            match = score > 0
            score += match * (0.001 * np.log1p(pop))
            score[~match] = -1
            for m, (_, a, t, l, ban) in enumerate(batch):
                s = score[m]
                chosen = g.top(s, ids, 100 + len(ban))
                blocked = set(ban)
                out[m]["prefix"] = [int(i) for i in ids[chosen[s[chosen] > 0]] if i not in blocked][
                    :100
                ]
        for (u, a, *_), record in zip(batch, out):
            f.write(json.dumps([u, a, record], separators=(",", ":")) + "\n")
