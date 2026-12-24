class Bot:
    """Adaptive passive market maker with bounded inventory and responsive fair value."""

    def __init__(self, **args):
        self.fair = None
        self.last_step = 0
        self.cap_base = 22
        self.size = 7

    def on_step(self, api):
        step = int(api.step)
        dt = max(1, step - self.last_step)
        self.last_step = step
        if self.fair is None:
            self.fair = float(api.fv0)
        mid = api.mid
        if mid is not None:
            q = 0.70 * dt
            r = 25.0
            gain = q / (q + r)
            self.fair += gain * (float(mid) - self.fair)

        pos = int(api.position)
        center = self.fair - 0.18 * pos
        remaining = int(api.T) - step
        cap = max(3, int(self.cap_base * min(1.0, max(0.0, remaining / 700.0))))
        edge = 5.5
        bid = max(int(api.price_min), min(int(api.price_max), int(center - edge)))
        ask = max(int(api.price_min), min(int(api.price_max), int(center + edge)))
        if bid >= ask:
            return []

        want = {}
        if pos < cap:
            want[(int(api.BUY), bid)] = min(int(api.qty_max), self.size, max(1, cap - pos))
        if pos > -cap:
            want[(int(api.SELL), ask)] = min(int(api.qty_max), self.size, max(1, cap + pos))

        ops = []
        have = {}
        mine = api.my_orders()
        for oid, side, price, left in zip(mine.order_id, mine.side, mine.price, mine.remaining):
            key = (int(side), int(price))
            if key in want and key not in have:
                have[key] = int(left)
            else:
                ops.append(api.cancel(int(oid)))
        for (side, price), qty in want.items():
            missing = qty - have.get((side, price), 0)
            if missing > 0:
                ops.append(api.buy(price, missing) if side == api.BUY else api.sell(price, missing))
        return ops
