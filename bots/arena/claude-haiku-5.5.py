"""Market maker: quotes a fixed half spread of 5 ticks around the other-book mid,
30 lots per side, position cap 100 lots. No skew, no volatility scaling.
"""


class Bot:
    DMIN = 5     # fixed half spread (ticks)
    LOTS = 30    # size per side
    CAP = 100    # max absolute position before that side stops quoting

    def __init__(self, **args):
        self.c = None

    def on_step(self, api):
        if self.c is None:
            self.c = float(api.fv0)
        bk = api.book(k=1, exclude_mine=True)
        if len(bk.bid_px) and len(bk.ask_px):
            self.c = 0.5 * (float(bk.bid_px[0]) + float(bk.ask_px[0]))
        d = self.DMIN
        lo, hi = api.price_min + 1, api.price_max - 1
        c = min(max(self.c, lo), hi)
        want = {}
        if api.position < self.CAP:
            want[(api.BUY, int(round(c - d)))] = self.LOTS
        if api.position > -self.CAP:
            want[(api.SELL, int(round(c + d)))] = self.LOTS
        ops = []
        have = {}
        mine = api.my_orders()
        for oid, side, price, left in zip(mine.order_id, mine.side, mine.price, mine.remaining):
            key = (int(side), int(price))
            if key in want and key not in have:
                have[key] = int(left)
            else:
                ops.append(api.cancel(int(oid)))
        for (side, price), n in want.items():
            if not (lo <= price <= hi):
                continue
            missing = n - have.get((side, price), 0)
            if missing > 0:
                ops.append(api.buy(price, missing) if side == api.BUY else api.sell(price, missing))
        return ops
