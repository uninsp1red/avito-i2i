from collections import Counter
from common import H


def timeline(events, t, a):
    scores = Counter()
    blocked = {a}
    strong = set()
    counts = Counter()
    for i, ts, e in events:
        if ts >= t:
            break
        if e == 2:
            blocked.add(i)
        else:
            scores[i] += (3 if e else 1) * 2 ** ((ts - t) / (72 * H))
            if ts >= t - 48 * H:
                counts[i] += 1
                if e == 1 or counts[i] >= 2:
                    strong.add(i)
    order = sorted(scores.keys() - blocked, key=lambda i: (-scores[i], i))
    return order, strong - blocked, blocked
