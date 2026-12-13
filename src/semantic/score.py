def merge(votes, hist, long):
    scores = votes.copy()
    # Для возвратов используем оценку из истории вместо суммы голосов соседей.
    scores.update(hist)
    seq = sorted(scores, key=scores.get, reverse=True)
    if len(seq) < len(long):
        seq.extend(i for i in long if i not in scores)
    return seq[: len(long)]
