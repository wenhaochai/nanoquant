"""The last selection: many candidates play, the best go on and play more days, until a few are left."""
import secrets

import numpy as np

from . import box, score


def select(candidates, rivals, cuts, workers=None, steps=None, seed=None):
    """cuts = [(days, keep), ...]. Every cut adds days, and each bot is judged on all the days it has played."""
    seed = secrets.randbelow(10**9) if seed is None else seed
    left, days = dict(candidates), {b: {} for b in candidates}
    for n, (more, keep) in enumerate(cuts):
        for bot, got in box.play(left, more, seed + n, rivals, workers, steps).items():
            days[bot].update({(n, d): o for d, o in got.items()})
        order = sorted(left, key=lambda b: -score.score(days[b])[0])
        print(f'\n## {len(left)} bots, {len(days[order[0]])} days each, the best {keep} go on\n\n' + score.table({b: days[b] for b in order}), flush=True)
        left = {b: candidates[b] for b in order[:keep]}
    return {b: days[b] for b in left}


def alike(days):
    """How much two bots have the same good and bad days: the correlation of log wealth. Strong bots that are all alike
    make a dull table, so look at this before you decide."""
    names = list(days)
    w = np.log([score.wealth(days[b]) for b in names])
    c = np.atleast_2d(np.corrcoef(w))
    return '\n'.join(f'{a} and {b}: {c[i, j]:.2f}' for i, a in enumerate(names) for j, b in enumerate(names) if i < j)
