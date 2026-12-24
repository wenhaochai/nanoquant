"""Bot v04: Calibrated volume capture (LOTS=14) with spread OFFSET=4, float alpha=0.8 tracking, and linear inventory skewing.

Key improvements over v03:
- LOTS = 14: perfectly calibrated to capture the bulk of average NPC orders (qbar in [5, 20]),
  taking priority and larger fill volume before competitors while preserving inventory stability.
"""

class Bot:
    OFFSET = 4
    LOTS = 14
    MAX_POSITION = 120
    SKEW_COEFF = 0.05
    ALPHA = 0.8

    def __init__(self, **args):
        self.center_float = None

    def on_step(self, api):
        if self.center_float is None:
            self.center_float = float(api.fv0)

        # Update float center by physical step-volatility scale
        net_flow = int(api.new_trades().side.sum())
        if net_flow > 0:
            self.center_float += self.ALPHA
        elif net_flow < 0:
            self.center_float -= self.ALPHA

        lo = float(api.price_min + self.OFFSET + 10)
        hi = float(api.price_max - self.OFFSET - 10)
        self.center_float = min(max(self.center_float, lo), hi)
        center = int(round(self.center_float))

        # Inventory skewing: shift reservation price to penalize inventory
        skew = int(round(self.SKEW_COEFF * api.position))
        r = center - skew

        want = {}
        if api.position < self.MAX_POSITION:
            want[(api.BUY, r - self.OFFSET)] = self.LOTS
        if api.position > -self.MAX_POSITION:
            want[(api.SELL, r + self.OFFSET)] = self.LOTS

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
