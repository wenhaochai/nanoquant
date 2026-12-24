"""Low-latency, inventory-limited two-sided market maker."""

class Bot:
    OFFSET = 3
    LOTS = 10
    MAX_POSITION = 100

    def __init__(self, **args):
        self.center = None

    def on_step(self, api):
        if self.center is None:
            self.center = int(api.fv0)
        self.center += int(api.new_trades().side.sum())
        lo, hi = api.price_min + self.OFFSET, api.price_max - self.OFFSET
        self.center = min(max(self.center, lo), hi)
        lots = min(self.LOTS, api.qty_max)
        want = {}
        if api.position < self.MAX_POSITION:
            want[(api.BUY, self.center - self.OFFSET)] = lots
        if api.position > -self.MAX_POSITION:
            want[(api.SELL, self.center + self.OFFSET)] = lots
        ops, have = [], {}
        mine = api.my_orders()
        for oid, side, price, left in zip(mine.order_id, mine.side, mine.price, mine.remaining):
            key = (int(side), int(price))
            if key in want:
                have[key] = have.get(key, 0) + int(left)
            else:
                ops.append(api.cancel(int(oid)))
        for (side, price), qty in want.items():
            missing = qty - have.get((side, price), 0)
            if missing > 0:
                ops.append(api.buy(price, missing) if side == api.BUY else api.sell(price, missing))
        return ops
