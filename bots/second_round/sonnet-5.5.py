import numpy as np


class Bot:
    LEVELS = (5, 9, 14, 20, 28)
    SIZE = 10
    SKEW = 0.25      # price shift per lot of inventory
    POS_MAX = 100
    ALPHA = 0.1     # EMA weight toward book mid

    def __init__(self, **args):
        self.e = None
        self.ei = None

    def on_step(self, api):
        b = api.book(k=1, exclude_mine=True)
        if len(b.bid_px) and len(b.ask_px):
            m = 0.5 * (float(b.bid_px[0]) + float(b.ask_px[0]))
            if self.e is None:
                self.e = m
            else:
                self.e += self.ALPHA * (m - self.e)
        if self.e is None:
            self.e = float(api.fv0)
        if self.ei is None or abs(self.e - self.ei) >= 1.5:
            self.ei = int(round(self.e))
        pos = api.position
        r = self.ei - self.SKEW * pos
        want = {}
        for d in self.LEVELS:
            if pos < self.POS_MAX:
                p = int(np.floor(r - d))
                want[(1, p)] = want.get((1, p), 0) + self.SIZE
            if pos > -self.POS_MAX:
                p = int(np.ceil(r + d))
                want[(-1, p)] = want.get((-1, p), 0) + self.SIZE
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
            miss = n - have.get((side, price), 0)
            if miss > 0 and api.price_min < price < api.price_max:
                ops.append(api.buy(price, miss) if side == 1 else api.sell(price, miss))
        return ops
