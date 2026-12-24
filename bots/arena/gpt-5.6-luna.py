"""Market maker anchored by public trade direction and the external midpoint.
Uses trade-count flow, inventory-skewed three-tick quotes, and preserves queue position.
"""
class Bot:
    def __init__(self, **args):
        self.center = None

    def on_step(self, api):
        if self.center is None:
            self.center = int(api.fv0)

        # Each public trade contributes one directional signal, regardless of size.
        self.center += int(api.new_trades().side.sum())

        book = api.book(1, exclude_mine=True)
        if len(book.bid_px) and len(book.ask_px):
            outside_mid = (int(book.bid_px[0]) + int(book.ask_px[0])) / 2
            self.center = int(round(0.4 * self.center + 0.6 * outside_mid))

        offset = 3
        self.center = min(max(self.center, api.price_min + offset),
                          api.price_max - offset)
        skew = max(-12, min(12, int(api.position / 8)))
        bid = max(api.price_min, self.center - offset - skew)
        ask = min(api.price_max, self.center + offset - skew)

        want = {}
        if api.position < 100:
            want[(api.BUY, bid)] = 10
        if api.position > -100:
            want[(api.SELL, ask)] = 10

        operations = []
        held = {}
        for order_id, side, price, remaining in zip(
                api.my_orders().order_id, api.my_orders().side,
                api.my_orders().price, api.my_orders().remaining):
            key = (int(side), int(price))
            if key in want:
                held[key] = held.get(key, 0) + int(remaining)
            else:
                operations.append(api.cancel(int(order_id)))

        for (side, price), target in want.items():
            missing = target - held.get((side, price), 0)
            if missing > 0:
                operations.append(api.buy(price, missing) if side == api.BUY
                                  else api.sell(price, missing))
        return operations
