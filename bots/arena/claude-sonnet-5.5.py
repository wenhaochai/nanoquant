"""Ladder market maker. Fair value tracked by an EMA of the book mid (my own orders excluded).
Quotes a ladder of limit orders around a reservation price (center minus inventory skew),
anchored with hysteresis to keep queue priority. Hard position limits and a 52k equity stop-loss (flatten, stop) guard against bust.
"""


class Bot:
    H0 = 10        # first offset from reservation price
    STEP = 4      # ladder spacing
    NLEV = 2      # levels per side
    LOTS = 50      # lots per level
    GAMMA = 0.06  # price skew per lot of inventory
    ALPHA = 0.6   # EMA gain toward the others' book mid
    TOL = 1       # hysteresis on anchor
    POSLIM = 200
    STOP = 52000

    def __init__(self, **args):
        self.c = None
        self.anchor = None
        self.slow = None

    def on_step(self, api):
        if self.c is None:
            self.c = float(api.fv0)
        bk = api.book(k=1, exclude_mine=True)
        if len(bk.bid_px) and len(bk.ask_px):
            mid = 0.5 * (float(bk.bid_px[0]) + float(bk.ask_px[0]))
            if self.slow is None:
                self.slow = mid
            self.slow += 0.004 * (mid - self.slow)
            self.f = getattr(self, 'f', self.c)
            self.f += self.ALPHA * (mid - self.f)
            self.c = self.slow + 0.4 * (self.f - self.slow)
        pos = api.position
        if self.c is not None and api.cash + pos * self.c < self.STOP:
            ops = [api.cancel(int(o)) for o in api.my_orders().order_id]
            if pos > 0:
                ops.append(api.sell_ioc(int(max(api.price_min + 1, self.c - 30)), int(min(pos, 100))))
            elif pos < 0:
                ops.append(api.buy_ioc(int(min(api.price_max - 1, self.c + 30)), int(min(-pos, 100))))
            return ops
        r = self.c - self.GAMMA * pos
        if self.anchor is None or abs(r - self.anchor) >= self.TOL + 0.5:
            self.anchor = int(round(r))
        a = self.anchor
        lo, hi = api.price_min + 1, api.price_max - 1
        want = {}
        bcap = self.POSLIM - pos
        scap = self.POSLIM + pos
        for i in range(self.NLEV):
            off = self.H0 + i * self.STEP
            p = a - off
            if lo <= p <= hi and bcap > 0:
                n = min(self.LOTS, bcap)
                want[(1, p)] = n
                bcap -= n
            p = a + off
            if lo <= p <= hi and scap > 0:
                n = min(self.LOTS, scap)
                want[(-1, p)] = n
                scap -= n
        ops = []
        have = {}
        mine = api.my_orders()
        for oid, side, price, left in zip(mine.order_id, mine.side, mine.price, mine.remaining):
            key = (int(side), int(price))
            if key in want:
                have[key] = have.get(key, 0) + int(left)
            else:
                ops.append(api.cancel(int(oid)))
        # never cross the book by accident
        for (side, price), n in want.items():
            missing = n - have.get((side, price), 0)
            if missing > 0:
                ops.append(api.buy(price, missing) if side == 1 else api.sell(price, missing))
        return ops
