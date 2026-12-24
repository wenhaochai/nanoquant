"""Filter-based market maker.

Fair value: a 2-state Gaussian filter over x = [FV, b*m] (FV random walk, mood AR(1)).
Each step the NPC's action gives a censored observation of its valuation
V = FV + b*m + noise: bought -> V > highest price it paid; sold -> V < lowest price;
no trade -> best_bid <= V <= best_ask. Moment-matched (assumed density) update.

Quoting: ladder of limit orders around the FV estimate, skewed by inventory.
Taking: IOC against quotes far on the wrong side of the FV estimate.
"""
import math

SQ2 = math.sqrt(2.0)
SQ2PI = math.sqrt(2.0 * math.pi)


def _pdf(x):
    return math.exp(-0.5 * x * x) / SQ2PI


def _cdf(x):
    return 0.5 * math.erfc(-x / SQ2)


def trunc_moments(mu, sd, lo, hi):
    """Mean and variance of N(mu, sd^2) truncated to [lo, hi] (None = unbounded)."""
    a = -1e9 if lo is None else (lo - mu) / sd
    b = 1e9 if hi is None else (hi - mu) / sd
    if a > 8.0:
        return lo + sd * 0.1, (sd * 0.1) ** 2
    if b < -8.0:
        return hi - sd * 0.1, (sd * 0.1) ** 2
    Z = _cdf(b) - _cdf(a)
    pa = _pdf(a) if a > -1e8 else 0.0
    pb = _pdf(b) if b < 1e8 else 0.0
    if Z < 1e-12:
        if lo is not None and hi is not None:
            m = 0.5 * (lo + hi)
            return m, max((hi - lo) ** 2 / 12.0, 1e-3)
        return mu, sd * sd
    aa = a * pa if a > -1e8 else 0.0
    bb = b * pb if b < 1e8 else 0.0
    m = mu + sd * (pa - pb) / Z
    v = sd * sd * (1.0 + (aa - bb) / Z - ((pa - pb) / Z) ** 2)
    return m, max(v, 1e-6 * sd * sd)


class Bot:
    def __init__(self, **args):
        self.a = dict(
            sigma=0.7, b=17.0, D=450.0, s=33.0,
            half=2, max_half=8, penny=1, sig=1, levels=4, gap=2, lots=21,
            skew=0.10, take_edge=12, take_max=50, pos_cap=400,
        )
        self.a.update(args)
        self.x0 = None
        self.x1 = 0.0
        self.P = None

    # ---------------------------------------------------------------- filter
    def _predict(self):
        a = self.a
        rho = 1.0 - 2.0 / a["D"]
        p00, p01, p11 = self.P
        self.x1 *= rho
        self.P = (p00 + a["sigma"] ** 2, p01 * rho, p11 * rho * rho + a["b"] ** 2 * (1 - rho * rho))

    def _update(self, lo, hi):
        p00, p01, p11 = self.P
        mu = self.x0 + self.x1
        R = self.a["s"] ** 2 + self.x1 * self.x1
        S = p00 + 2 * p01 + p11 + R
        sd = math.sqrt(S)
        ym, yv = trunc_moments(mu, sd, lo, hi)
        c0 = p00 + p01
        c1 = p01 + p11
        k0, k1 = c0 / S, c1 / S
        d = ym - mu
        self.x0 += k0 * d
        self.x1 += k1 * d
        f = (S - yv) / S  # fraction of variance removed
        self.P = (p00 - k0 * c0 * f, p01 - k0 * c1 * f, p11 - k1 * c1 * f)

    def _observe(self, api, bb, ba):
        tr = api.new_trades()
        n = len(tr.side)
        if n == 0:
            if bb is None and ba is None:
                return
            self._update(bb, ba)
            return
        sides = tr.side
        prices = tr.price
        s = int(sides[n - 1])
        ext = int(prices[n - 1])
        i = n - 1
        while i >= 0 and int(sides[i]) == s:
            p = int(prices[i])
            if s > 0:
                if p > ext:
                    ext = p
            else:
                if p < ext:
                    ext = p
            i -= 1
        if s > 0:
            self._update(ext + 0.5, None)
        else:
            self._update(None, ext - 0.5)

    def _sig(self, lots, orders):
        """Level that looks like it is made of our own copies' quotes (full-size orders of `lots`)."""
        if not self.a["sig"]:
            return False
        L = self.a["lots"]
        lots = int(lots)
        return lots % L == 0 and lots // L == int(orders)

    # ---------------------------------------------------------------- step
    def on_step(self, api):
        a = self.a
        if self.x0 is None:
            self.x0 = float(api.fv0)
            self.P = (1.0, 0.0, a["b"] ** 2)
        bb = api.best_bid
        ba = api.best_ask
        self._predict()
        if api.step > 1:
            self._observe(api, bb, ba)

        fv = self.x0
        pos = api.position
        T = api.T
        frac = max(0.05, (T - api.step) / T)
        center = fv - a["skew"] * frac * pos
        ops = []

        # --- take mispriced quotes (from others)
        book = api.book(k=10, exclude_mine=True)
        take_edge = a["take_edge"]
        budget = a["take_max"]
        if len(book.ask_px) and pos < a["pos_cap"]:
            lim = int(math.floor(center - take_edge))
            q = 0
            for px, lots in zip(book.ask_px, book.ask_lots):
                if px > lim:
                    break
                q += int(lots)
            q = min(q, budget, a["pos_cap"] - pos)
            if q > 0:
                ops.append(api.buy_ioc(lim, int(q)))
        if len(book.bid_px) and pos > -a["pos_cap"]:
            lim = int(math.ceil(center + take_edge))
            q = 0
            for px, lots in zip(book.bid_px, book.bid_lots):
                if px < lim:
                    break
                q += int(lots)
            q = min(q, budget, a["pos_cap"] + pos)
            if q > 0:
                ops.append(api.sell_ioc(lim, int(q)))

        # --- quote ladder
        half, gap, L, lots = a["half"], a["gap"], a["levels"], a["lots"]
        pmin, pmax = api.price_min, api.price_max
        want = {}
        maxh = a["max_half"]
        # top-of-book: undercut the best other quote by one tick, but keep at least `half` edge
        bid0 = int(math.floor(center - half))
        ask0 = int(math.ceil(center + half))
        if maxh > half:
            if len(book.bid_px):
                pb = 0 if self._sig(book.bid_lots[0], book.bid_orders[0]) else a["penny"]
                bid0 = min(bid0, max(int(book.bid_px[0]) + pb, int(math.floor(center - maxh))))
            else:
                bid0 = int(math.floor(center - maxh))
            if len(book.ask_px):
                pa = 0 if self._sig(book.ask_lots[0], book.ask_orders[0]) else a["penny"]
                ask0 = max(ask0, min(int(book.ask_px[0]) - pa, int(math.ceil(center + maxh))))
            else:
                ask0 = int(math.ceil(center + maxh))
        if pos < a["pos_cap"]:
            for j in range(L):
                p = bid0 - j * gap
                if pmin <= p <= pmax:
                    want[(1, p)] = lots
        if pos > -a["pos_cap"]:
            for j in range(L):
                p = ask0 + j * gap
                if pmin <= p <= pmax:
                    want[(-1, p)] = lots
        mine = api.my_orders()
        have = {}
        for oid, side, price, left in zip(mine.order_id, mine.side, mine.price, mine.remaining):
            key = (int(side), int(price))
            if key in want:
                have[key] = have.get(key, 0) + int(left)
            else:
                ops.append(api.cancel(int(oid)))
        for (side, price), n in want.items():
            h = have.get((side, price), 0)
            if h < n // 2 or h == 0:
                miss = n - h
                ops.append(api.buy(price, miss) if side == 1 else api.sell(price, miss))
        return ops
