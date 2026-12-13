"""Ablate anchor and history on identical graph snapshots. Additional incremental signals."""

import numpy as np
from scipy import sparse
from graph import context, scaled, remove_self, candidates, F


def build_sources(snap, rows):
    people, items, loc, x = snap
    q, a, users, blocked = context(rows, items, people)
    anchor = sparse.csr_matrix(
        (np.full((a >= 0).sum(), 2.0, F), (np.flatnonzero(a >= 0), a[a >= 0])), shape=q.shape
    )
    # В context якорю присвоен вес 2. Вычитаем его, чтобы разделить
    # сходство с текущим объявлением и интерес к остальной истории.
    profile = q - anchor
    profile.eliminate_zeros()
    num = np.diff(x.indptr).astype(F)
    deg = np.asarray(x.getnnz(axis=0), dtype=F)
    binary = x.copy()
    binary.data[:] = 1.0

    def walk(seeds):
        rel = remove_self(scaled(seeds, 1 / (deg + 2)) @ binary.T, users)
        return scaled(scaled(rel, 1 / num) @ binary, (deg + 1) ** -0.35)

    def shortlist(mat):
        return list(candidates(mat, items, blocked))

    out = {"only_anchor": shortlist(walk(anchor)), "only_history": shortlist(walk(profile))}
    bm = x.copy()
    den = 1.2 * (0.25 + 0.75 * deg / deg.mean())
    bm.data *= 2.2 / (bm.data + den[bm.indices])
    bm = scaled(bm, np.log1p((len(items) - num + 0.5) / (num + 0.5))[:, None])
    out["live_bm"] = shortlist(remove_self(q @ bm.T, users) @ bm)
    # Activity decays with time. Emphasize high-intent actions on the destination item.
    overlap = remove_self(scaled(q, 1 / (deg + 2)) @ binary.T, users)
    strong = scaled(overlap, 1 / num) @ x.power(2)
    out["intent"] = shortlist(scaled(strong, (deg + 4) ** -0.25))
    # Compare higher anchor weight and profile-only within the same graph.
    out["focus"] = shortlist(walk(profile + anchor * 4))
    return out
