"""Market maker around a filtered estimate of the NPC consensus price (FV + mood).
Estimate: Gaussian assumed-density filter on each step's NPC action seen as a censored observation of V.
Quotes: top of book pennying others (never nearer than 1.5 ticks to the centre) plus a deeper ladder.
Inventory: centre skewed toward a target that bets against mood (consensus minus its slow average),
scaled down with a hard position cap as equity falls; below 70k equity it flattens and stops.
"""
import math

SQ2 = math.sqrt(2.0)
INV_SQ2PI = 1.0 / math.sqrt(2.0 * math.pi)


def _pdf(x):
    return INV_SQ2PI * math.exp(-0.5 * x * x)


def _cdf(x):
    return 0.5 * (1.0 + math.erf(x / SQ2))


class Bot:
    S = 30.0          # assumed NPC valuation noise around the consensus
    Q = 2.0           # per-step diffusion of the consensus (FV + mood)
    HMIN = 1.5          # never quote closer than this to the centre
    HMAX = 6          # half-spread when nobody else is quoting
    TOP_LOTS = 64
    LADDER = ((10, 55), (17, 79), (27, 79))   # (distance from centre, lots)
    SKEW = 0.02       # centre shift per lot of inventory
    MAX_POS = 990
    TAU = 900.0       # time constant of the slow FV estimate (mood averages out)
    TGT_K = 15.8       # target inventory per tick of (consensus - slow FV estimate)
    CAP_TICKS = 90.0  # position cap = (equity - bust line) / CAP_TICKS
    STOP_EQ = 70000.0
    SNIPE = 1.5
    UNWIND_EDGE = 15.0  # max ticks beyond the consensus estimate paid when unwinding
    MU_STOP = 45000.0  # second stop on equity at the (fast) consensus price  # below this equity: flatten and stop trading for the day (a bust counts as 20,000)

    def __init__(self, **args):
        self.mu = None
        self.P = 100.0
        self.fv = None
        self.maxpos = 0
        self.stopped = False

    # ---- filter -------------------------------------------------------------------
    def _update_above(self, p, sign):
        """Condition on sign*(V - p) > 0."""
        tot = self.P + self.S * self.S
        sd = math.sqrt(tot)
        a = sign * (p - self.mu) / sd
        tail = 1.0 - _cdf(a)
        if tail < 1e-9:
            lam = a + 1.0 / max(a, 1.0)
        else:
            lam = _pdf(a) / tail
        k = self.P / sd
        self.mu += sign * k * lam
        self.P = max(1.0, self.P - self.P * self.P / tot * lam * (lam - a))

    def _update_between(self, lo, hi):
        tot = self.P + self.S * self.S
        sd = math.sqrt(tot)
        a = (lo - self.mu) / sd
        b = (hi - self.mu) / sd
        z = _cdf(b) - _cdf(a)
        if z < 1e-9:
            return
        pa, pb = _pdf(a), _pdf(b)
        m1 = (pa - pb) / z
        v1 = 1.0 + (a * pa - b * pb) / z - m1 * m1
        k = self.P / sd
        self.mu += k * m1
        self.P = max(1.0, self.P - self.P * self.P / tot * (1.0 - v1))

    def _observe(self, api):
        tr = api.new_trades()
        n = len(tr.side)
        if n:
            sides = tr.side
            last = int(sides[-1])
            i = n - 1
            while i > 0 and int(sides[i - 1]) == last:
                i -= 1
            prices = tr.price[i:]
            if last > 0:
                self._update_above(float(prices.max()), 1)
            else:
                self._update_above(float(prices.min()), -1)
        else:
            bb, ba = api.best_bid, api.best_ask
            if bb is not None and ba is not None and api.step > 2:
                self._update_between(float(bb), float(ba))

    # ---- quoting ------------------------------------------------------------------
    def on_step(self, api):
        if self.mu is None:
            self.mu = float(api.fv0)
        else:
            self.P += self.Q
            self._observe(api)

        if self.fv is None:
            self.fv = self.mu
        self.fv += (self.mu - self.fv) / self.TAU
        pos = api.position
        tgt = -self.TGT_K * (self.mu - self.fv)
        tgt = max(-0.6 * self.MAX_POS, min(0.6 * self.MAX_POS, tgt))
        # bust guard: shrink risk when equity falls
        eq = api.cash + pos * self.fv
        scale = min(1.0, max(0.1, (eq - api.bust_level) / (api.initial_cash - api.bust_level)))
        tgt *= scale
        q = self.mu - self.SKEW / scale * (pos - tgt)
        # hard position cap shrinking with equity (keeps a loss of CAP_TICKS ticks above the bust line)
        cap = max(20.0, min(self.MAX_POS, (min(eq, api.cash + pos * self.mu) - api.bust_level) / self.CAP_TICKS))
        pmin, pmax = api.price_min, api.price_max

        others = api.book(k=1, exclude_mine=True)
        obb = int(others.bid_px[0]) if len(others.bid_px) else None
        oba = int(others.ask_px[0]) if len(others.ask_px) else None

        eq_mu = api.cash + pos * self.mu
        if self.stopped or eq < self.STOP_EQ or eq_mu < self.MU_STOP:
            return self._stop(api, pos, obb, oba)

        bid = math.floor(q - self.HMIN)
        bid = min(bid, obb + 1) if obb is not None else math.floor(q - self.HMAX)
        ask = math.ceil(q + self.HMIN)
        ask = max(ask, oba - 1) if oba is not None else math.ceil(q + self.HMAX)

        want = {}
        lots_cap = api.qty_max
        if pos < cap:
            room = int(cap - pos)
            levels = [(bid, self.TOP_LOTS)] + [(math.floor(q - d), l) for d, l in self.LADDER]
            for px, l in levels:
                l = min(l, room, lots_cap)
                if l <= 0 or px < pmin or px > pmax:
                    continue
                want[(1, px)] = want.get((1, px), 0) + l
                room -= l
        if pos > -cap:
            room = int(cap + pos)
            levels = [(ask, self.TOP_LOTS)] + [(math.ceil(q + d), l) for d, l in self.LADDER]
            for px, l in levels:
                l = min(l, room, lots_cap)
                if l <= 0 or px < pmin or px > pmax:
                    continue
                want[(-1, px)] = want.get((-1, px), 0) + l
                room -= l

        ops = []
        have = {}
        mine = api.my_orders()
        for oid, side, price, left in zip(mine.order_id, mine.side, mine.price, mine.remaining):
            key = (int(side), int(price))
            if key in want and have.get(key, 0) < want[key]:
                have[key] = have.get(key, 0) + int(left)
            else:
                ops.append(api.cancel(int(oid)))
        for (side, price), n in want.items():
            missing = min(n - have.get((side, price), 0), lots_cap)
            if missing > 0:
                ops.append(api.buy(price, missing) if side == 1 else api.sell(price, missing))
        # snipe rival quotes that are far through the skewed centre
        if oba is not None and oba < q - self.SNIPE and pos < cap:
            n = min(lots_cap, int(cap - pos), int(others.ask_lots[0]) if len(others.ask_lots) else lots_cap)
            if n > 0:
                ops.append(api.buy_ioc(oba, n))
        if obb is not None and obb > q + self.SNIPE and pos > -cap:
            n = min(lots_cap, int(cap + pos), int(others.bid_lots[0]) if len(others.bid_lots) else lots_cap)
            if n > 0:
                ops.append(api.sell_ioc(obb, n))
        # emergency unwind when the position exceeds the cap
        if abs(pos) > cap * 1.15:
            n = min(lots_cap, int(abs(pos) - cap))
            if pos > 0 and obb is not None and obb >= self.mu - self.UNWIND_EDGE:
                ops.append(api.sell_ioc(max(pmin, obb - 2, math.floor(self.mu - self.UNWIND_EDGE)), n))
            elif pos < 0 and oba is not None and oba <= self.mu + self.UNWIND_EDGE:
                ops.append(api.buy_ioc(min(pmax, oba + 2, math.ceil(self.mu + self.UNWIND_EDGE)), n))
        return ops

    def _stop(self, api, pos, obb, oba):
        """Stop mode: cancel everything and unwind the position with IOC orders."""
        self.stopped = True
        mine = api.my_orders()
        ops = [api.cancel(int(oid)) for oid in mine.order_id]
        n = min(api.qty_max, abs(int(pos)))
        if n > 0:
            # never chase a thin book: unwind only within UNWIND_EDGE ticks of the consensus estimate
            if pos > 0 and obb is not None:
                px = max(obb - 8, math.floor(self.mu - self.UNWIND_EDGE))
                if px <= obb:
                    ops.append(api.sell_ioc(max(api.price_min, px), n))
            elif pos < 0 and oba is not None:
                px = min(oba + 8, math.ceil(self.mu + self.UNWIND_EDGE))
                if px >= oba:
                    ops.append(api.buy_ioc(min(api.price_max, px), n))
        return ops
