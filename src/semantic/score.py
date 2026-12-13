def merge(votes, hist, long, source):
    scores = votes.copy()
    pos = 0
    for i in source:
        if i not in hist:
            pos += 1
            scores[i] = scores.get(i, 0) + 1 / (20 + pos)
    # Для возвратов используем оценку из истории вместо суммы голосов соседей.
    scores.update(hist)
    seq = sorted(scores, key=scores.get, reverse=True)
    if len(seq) < len(long):
        seq.extend(i for i in long if i not in scores)
    return seq[: len(long)]
