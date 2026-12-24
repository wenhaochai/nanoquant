class Bot:
    """Conservative market maker based on the contest's robust public-tape signal."""
    OFFSET = 3
    LOTS = 10
    MAX_POSITION = 40

    def __init__(self, **args):
        self.center = None

    def on_step(self, api):
        if self.center is None:
            self.center = int(api.fv0)
        # The baseline signal is deliberately retained: aggregate aggressor flow
        # is more reliable here than trying to infer hidden FV from one trade.
        self.center += int(api.new_trades().side.sum())
        lo = api.price_min + self.OFFSET
        hi = api.price_max - self.OFFSET
        self.center = min(max(self.center, lo), hi)

        lots = min(self.LOTS, api.qty_max)
        want = {}
        if api.position < self.MAX_POSITION:
            want[(api.BUY, self.center - self.OFFSET)] = lots
        if api.position > -self.MAX_POSITION:
            want[(api.SELL, self.center + self.OFFSET)] = lots

        orders = api.my_orders()
        ops = []
        have = {}
        for oid, side, price, left in zip(orders.order_id, orders.side,
                                          orders.price, orders.remaining):
            key = (int(side), int(price))
            if key in want:
                have[key] = have.get(key, 0) + int(left)
            else:
                ops.append(api.cancel(int(oid)))
        for (side, price), target in want.items():
            missing = target - have.get((side, price), 0)
            if missing > 0:
                ops.append(api.buy(price, missing) if side == api.BUY
                           else api.sell(price, missing))
        return ops
