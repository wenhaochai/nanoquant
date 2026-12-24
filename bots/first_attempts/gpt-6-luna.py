class Bot:
    """Adaptive, inventory-aware market maker."""

    def __init__(self, **args):
        self.fair = 1000.0
        self.initialized = False

    def on_step(self, api):
        mid = api.mid
        if mid is not None:
            mid = float(mid)
            if not self.initialized:
                self.fair = mid
                self.initialized = True
            else:
                delta = mid - self.fair
                self.fair += 0.055 * max(-8.0, min(8.0, delta))

        pos = int(api.position)
        # Tighter risk limits; wider passive quotes avoid repeated adverse selection.
        center = self.fair - 0.20 * pos
        bid = max(api.price_min, min(api.price_max, int(round(center - 9))))
        ask = max(api.price_min, min(api.price_max, int(round(center + 9))))
        if ask <= bid:
            ask = min(api.price_max, bid + 1)

        qty = min(8, api.qty_max)
        max_pos = 25
        want = {}
        if pos < max_pos:
            want[(api.BUY, bid)] = qty
        if pos > -max_pos:
            want[(api.SELL, ask)] = qty

        ops = []
        have = {}
        mine = api.my_orders()
        for oid, side, price, left in zip(mine.order_id, mine.side, mine.price, mine.remaining):
            key = (int(side), int(price))
            if key in want:
                have[key] = have.get(key, 0) + int(left)
            else:
                ops.append(api.cancel(int(oid)))
        for (side, price), target in want.items():
            missing = target - have.get((side, price), 0)
            if missing > 0:
                ops.append(api.buy(price, missing) if side == api.BUY else api.sell(price, missing))
        return ops
