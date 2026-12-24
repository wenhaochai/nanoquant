"""v15: Single-level OFFSET = 5, SKEW = 0.05, LOTS = 12 (Best Model CE +46.30%)
"""

class Bot:
    OFFSET = 5          # 报价离估值 5 格 (Spread = 10)
    LOTS = 12           # 每档挂 12 手
    MAX_POSITION = 100  # 最大持仓
    SKEW = 0.05         # 持仓偏置系数

    def __init__(self, **args):
        self.center = None

    def on_step(self, api):
        if self.center is None:
            self.center = float(api.fv0)

        self.center += float(api.new_trades().side.sum())

        pos = api.position
        res_center = self.center - self.SKEW * pos

        lo, hi = api.price_min + self.OFFSET, api.price_max - self.OFFSET
        res_center = min(max(res_center, lo), hi)

        buy_px = int(round(res_center - self.OFFSET))
        sell_px = int(round(res_center + self.OFFSET))

        lots = min(self.LOTS, api.qty_max)
        want = {}
        if pos < self.MAX_POSITION:
            want[(api.BUY, buy_px)] = lots
        if pos > -self.MAX_POSITION:
            want[(api.SELL, sell_px)] = lots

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
            missing = n - have.get((side, price), 0)
            if missing > 0:
                ops.append(api.buy(price, missing) if side == api.BUY else api.sell(price, missing))
        return ops
