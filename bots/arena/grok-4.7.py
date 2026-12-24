"""做市：多档报价。公允价用成交价的指数滑动平均，而不是被陈旧挂单污染的中间价。

- 每笔公开成交把估值向成交价拉近；没有成交时估值不动；
- 从半价差起两侧各挂多档，持仓反向推移中心；
- 权益偏低时只挂减仓方向，价位不变的单留着保排队。
"""


class Bot:
    HALF = 2
    LEVELS = 14
    LOTS = 10
    MAX_POS = 500
    SKEW = 0.02
    SAFE = 45000
    ALPHA = 1.0

    def __init__(self, **args):
        self.fv = None

    def on_step(self, api):
        if self.fv is None:
            self.fv = float(api.fv0)
        tr = api.new_trades()
        if len(tr.price):
            a = self.ALPHA
            for p in tr.price:
                self.fv += a * (float(p) - self.fv)

        pos = api.position
        center = self.fv - pos * self.SKEW
        equity = api.cash + pos * self.fv
        allow_buy = pos < self.MAX_POS and (equity > self.SAFE or pos < 0)
        allow_sell = pos > -self.MAX_POS and (equity > self.SAFE or pos > 0)

        lo, hi = api.price_min, api.price_max
        want = {}
        for i in range(self.LEVELS):
            off = self.HALF + i
            if allow_buy:
                bp = int(round(center - off))
                if lo < bp < hi:
                    want[(api.BUY, bp)] = self.LOTS
            if allow_sell:
                ap = int(round(center + off))
                if lo < ap < hi:
                    want[(api.SELL, ap)] = self.LOTS

        ops, have = [], {}
        mine = api.my_orders()
        for oid, side, price, left in zip(mine.order_id, mine.side, mine.price, mine.remaining):
            key = (int(side), int(price))
            if key in want:
                have[key] = have.get(key, 0) + int(left)
            else:
                ops.append(api.cancel(int(oid)))
        for (side, price), n in want.items():
            missing = n - have.get((side, price), 0)
            if missing > 0:
                ops.append(api.buy(int(price), int(missing)) if side == api.BUY
                           else api.sell(int(price), int(missing)))
        return ops
