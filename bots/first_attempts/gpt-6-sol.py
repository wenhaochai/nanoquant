"""Conservative flow-based liquidity provider."""

class Bot:
    def __init__(self, **args):
        self.center = None

    def on_step(self, api):
        if self.center is None:
            self.center = int(api.fv0)
        flow = int(api.new_trades().side.sum())
        self.center += 0.55 * max(-3, min(3, flow))
        book = api.book(k=1, exclude_mine=True)
        if len(book.bid_px) and len(book.ask_px):
            mid = (int(book.bid_px[0]) + int(book.ask_px[0])) * 0.5
            self.center += max(-0.35, min(0.35, (mid - self.center) * 0.008))
        self.center = min(max(self.center, api.price_min + 6), api.price_max - 6)
        pos = int(api.position)
        skew = int(pos / 35)
        bid = max(api.price_min, min(api.price_max, int(self.center - 4 - skew)))
        ask = max(api.price_min, min(api.price_max, int(self.center + 4 - skew)))
        qty = min(12, api.qty_max)
        want = {}
        if pos < 90:
            want[(1, bid)] = qty
        if pos > -90:
            want[(-1, ask)] = qty
        have = {}
        ops = []
        orders = api.my_orders()
        for oid, side, price, remaining in zip(orders.order_id, orders.side, orders.price, orders.remaining):
            key = (int(side), int(price))
            if key in want:
                have[key] = have.get(key, 0) + int(remaining)
            else:
                ops.append(("cancel", int(oid)))
        for (side, px), n in want.items():
            missing = n - have.get((side, px), 0)
            if missing > 0:
                ops.append(("buy" if side == 1 else "sell", px, missing))
        return ops
