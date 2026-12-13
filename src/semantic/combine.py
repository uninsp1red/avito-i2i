def extra(votes, hist, src):
    v = votes.copy()
    for r, i in enumerate((i for i in src if i not in hist), 1):
        v[i] = v.get(i, 0) + 1 / (20 + r)
    return v
