import math
import numpy as np

_SQ2 = math.sqrt(2.0)
_ISQ2PI = 1.0 / math.sqrt(2 * math.pi)


def _pdf(a):
    return _ISQ2PI * math.exp(-0.5 * a * a)


def _cdf(a):
    return 0.5 * (1.0 + math.erf(a / _SQ2))


class Bot:
    def __init__(self, **a):
        g = a.get
        self.off = g("off", 2)
        self.lots = g("lots", 20)
        self.maxpos = g("maxpos", 200)
        self.skew = g("skew", 0.1)
        self.S = g("S", 35.0)
        self.lam = g("lam", 0.0)      # fraction of mood term included in center
        self.bb_ = g("b", 18.0)
        self.D = g("D", 450.0)
        self.sig = g("sig", 0.75)
        self.hn = g("hn", 0.5)        # extra obs noise ∝ |u|
        rho = 1 - 2.0 / self.D
        self.rho = rho
        self.Qu = self.bb_ ** 2 * (1 - rho * rho)
        self.Qf = self.sig ** 2
        self.x = np.array([1000.0, 0.0])
        self.P = np.array([[0.0, 0.0], [0.0, self.bb_ ** 2]])
        self.F = np.array([[1.0, 0.0], [0.0, rho]])
        self.Q = np.array([[self.Qf, 0.0], [0.0, self.Qu]])
        self.H = np.array([1.0, 1.0])
        self.dbg = g("dbg", False)
        self.hist = []

    def _update(self, lo, hi):
        H = self.H
        y = self.x[0] + self.x[1]
        PH = self.P @ H
        vy = float(H @ PH)
        S2 = self.S ** 2 + (self.hn * self.x[1]) ** 2
        tot = vy + S2
        sd = math.sqrt(tot)
        al = (lo - y) / sd if lo is not None else -9.0
        be = (hi - y) / sd if hi is not None else 9.0
        Z = _cdf(be) - _cdf(al)
        if Z < 1e-6:
            return
        pa = _pdf(al) if lo is not None else 0.0
        pb = _pdf(be) if hi is not None else 0.0
        mean = (pa - pb) / Z
        apa = al * pa if lo is not None else 0.0
        bpb = be * pb if hi is not None else 0.0
        var = 1.0 + (apa - bpb) / Z - mean * mean
        K = PH / tot
        self.x = self.x + K * (mean * sd)
        self.P = self.P - np.outer(K, K) * tot * (1.0 - var)

    def on_step(self, api):
        bb, ba = api.best_bid, api.best_ask
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        tr = api.new_trades()
        if len(tr.side):
            side = int(tr.side[-1])
            p = float(tr.price[-1])
            if side > 0:
                self._update(p, None)
            else:
                self._update(None, p)
        elif bb is not None and ba is not None and api.step > 1:
            self._update(float(bb), float(ba))
        c = self.x[0] + self.lam * self.x[1]
        if self.dbg:
            self.hist.append((api.step, c, self.x[0], self.x[0] + self.x[1]))
            if api.step % 1000 == 0 or api.step == api.T:
                np.save('/work/dev/est.npy', np.array(self.hist))

        pos = api.position
        cc = c - self.skew * pos
        bpx = max(int(math.floor(cc - self.off)), api.price_min + 1)
        spx = min(int(math.ceil(cc + self.off)), api.price_max - 1)
        lots = min(self.lots, api.qty_max)
        want = {}
        if pos < self.maxpos:
            want[(api.BUY, bpx)] = lots
        if pos > -self.maxpos:
            want[(api.SELL, spx)] = lots
        ops = []
        have = {}
        mine = api.my_orders()
        for oid, side, price, left in zip(mine.order_id, mine.side, mine.price, mine.remaining):
            key = (int(side), int(price))
            if key in want:
                have[key] = have.get(key, 0) + int(left)
            else:
                ops.append(api.cancel(int(oid)))
        for (side, price), n in want.items():
            m = n - have.get((side, price), 0)
            if m > 0:
                ops.append(api.buy(price, m) if side == api.BUY else api.sell(price, m))
        return ops
