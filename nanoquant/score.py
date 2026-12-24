"""The contest's score and the comparison of two bots on the same days."""
import numpy as np

CASH, FLOOR = 100_000, 20_000


def wealth(outcomes):
    return np.maximum([o.W for _, o in sorted(outcomes.items())], FLOOR)


def ce(w):
    """CE growth in %: the certainty equivalent of final wealth for a trader with risk aversion 3, over the start cash."""
    return 100 * (np.mean(np.asarray(w, float) ** -2.0, axis=-1) ** -0.5 / CASH - 1)


def _resample(n, times=2000):
    return np.random.default_rng(0).integers(n, size=(times, n))


def score(outcomes):
    """(CE growth, low, high, busts), with a 95% bootstrap interval over days."""
    w = wealth(outcomes)
    low, high = np.percentile(ce(w[_resample(len(w))]), [2.5, 97.5])
    return ce(w), low, high, int((w <= FLOOR).sum())


def difference(a, b):
    """CE growth of a minus b on the days that both played, with a 95% interval. The days are drawn in pairs, which
    removes most of the noise: a day that is hard for one bot is hard for the other."""
    days = sorted(set(a) & set(b))
    wa, wb = (wealth({d: x[d] for d in days}) for x in (a, b))
    i = _resample(len(days))
    low, high = np.percentile(ce(wa[i]) - ce(wb[i]), [2.5, 97.5])
    return ce(wa) - ce(wb), low, high


def table(results):
    """A ranking as text."""
    rows = sorted(((*score(o), name, len(o)) for name, o in results.items()), key=lambda r: -r[0])
    lines = ['| rank | bot | CE growth | 95% interval | busts | days |', '|---|---|---|---|---|---|']
    lines += [f'| {i} | {name} | {c:+.1f}% | [{lo:+.1f}, {hi:+.1f}] | {bust} | {n} |' for i, (c, lo, hi, bust, name, n) in enumerate(rows, 1)]
    return '\n'.join(lines)
