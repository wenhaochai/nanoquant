import numpy as np


def clip(x, lo, hi):
    return min(hi, max(lo, x))


class Bot:
    def __init__(self, **kwargs):
        self.levels = kwargs.get("levels", (0, 1, 2))
        self.lmult = kwargs.get("lmult", (1.0, 1.0, 1.0))

    def on_step(self, api):
        t = api.step
        if t == 1:
            return []
        tr = api.new_trades()
        if t == 2:
            self.mid = self.fast = self.slow = self.sm = api.fv0
            self.hist = []
            self.xx = np.zeros((5, 5))
            self.xy = np.zeros(5)
            self.coeffs = [0.5, 0.16, 0.0, 0.65, 0.0]
            self.prior = np.diag([22000, 48000, 26000, 3500, 29000])
            self.prhs = self.prior @ self.coeffs
            self.sp = 5.0
            self.med = api.fv0
        side = int(tr.side[-1]) if len(tr.side) else 0
        mid = api.mid or self.mid
        mid = clip(mid, self.slow - 88, self.slow + 88)
        self.mid += clip(mid - self.mid, -6, 6)
        if api.mid is not None:
            self.sp += 0.025 * (clip(api.best_ask - api.best_bid, 1, 20) - self.sp)
        self.fast += 1.75 * side + 0.037 * clip(self.mid - self.fast, -30, 30)
        self.slow += 0.003 * (self.fast - self.slow)
        self.sm += 0.045 * (self.mid - self.sm)
        self.med += 0.012 * (self.fast - self.med)
        x = self.fast - self.mid
        y = self.slow - self.mid
        u = self.mid - self.sm
        z = (x, y, u, side, self.med - self.mid)
        self.hist.append((self.mid, z))
        if t % 20 == 0 and t > 120:
            batch = self.hist[-100:-80]
            X = np.array([v for m, v in batch])
            Y = np.array([self.hist[-20 + i][0] - m for i, (m, v) in enumerate(batch)])
            Y = Y.clip(-35, 35)
            self.hist = self.hist[-100:]
            self.xx = 0.993 * self.xx + X.T @ X
            self.xy = 0.993 * self.xy + X.T @ Y
            self.coeffs = np.linalg.solve(self.xx + self.prior, self.xy + self.prhs).tolist()
        pred = sum(i * j for i, j in zip(z, self.coeffs))
        anchor = 0.59 * self.fast + 0.41 * self.slow
        ref = self.mid + 0.58 * clip(pred, -14, 14) + 0.42 * (anchor - self.mid + 0.65 * side)
        ref = clip(ref, anchor - 10, anchor + 10)
        pos = api.position
        equity = api.cash + pos * anchor
        lim = clip((equity - api.bust_level) / 115, 75, 750)
        center = ref - 0.011 * pos * max(1, 500 / lim)
        off = clip(self.sp * 0.39, 1.55, 5)
        qty = min(api.qty_max, round(clip(lim / 10, 6, 40)))
        bid0 = round(center - off)
        ask0 = round(center + off)

        pmin, pmax = api.price_min, api.price_max
        qmax = api.qty_max
        want = {}
        buy_rem = int(lim - pos)
        if buy_rem > 0:
            for d, mult in zip(self.levels, self.lmult):
                px = bid0 - d
                if pmin <= px <= pmax:
                    q = min(qmax, buy_rem, max(1, round(qty * mult)))
                    if q > 0:
                        want[(api.BUY, px)] = q
                        buy_rem -= q
                    if buy_rem <= 0:
                        break
        sell_rem = int(lim + pos)
        if sell_rem > 0:
            for d, mult in zip(self.levels, self.lmult):
                px = ask0 + d
                if pmin <= px <= pmax:
                    q = min(qmax, sell_rem, max(1, round(qty * mult)))
                    if q > 0:
                        want[(api.SELL, px)] = q
                        sell_rem -= q
                    if sell_rem <= 0:
                        break

        ops = []
        have = {}
        mine = api.my_orders()
        for oid, d, p, q in zip(mine.order_id.tolist(), mine.side.tolist(), mine.price.tolist(), mine.remaining.tolist()):
            key = (d, p)
            if key in want:
                cur = have.get(key, 0)
                target = want[key]
                if cur >= target:
                    ops.append(api.cancel(oid))
                elif cur + q > target:
                    ops.append(api.amend(oid, target - cur))
                    have[key] = target
                else:
                    have[key] = cur + q
            else:
                ops.append(api.cancel(oid))
        for (d, p), n in want.items():
            cur = have.get((d, p), 0)
            m = n - cur
            if m >= 5 or (m > 0 and cur == 0):
                ops.append(api.buy(p, m) if d == api.BUY else api.sell(p, m))
        return ops
