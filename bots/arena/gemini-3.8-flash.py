"""Bot v3: Market maker with inventory skewing, LOTS=15, and tuned skew.
Captures larger volume per NPC trade when position allows.
Skews quoting center away from inventory to control risk.
Uses public API cleanly.
"""


class Bot:
    OFFSET = 3  # Optimal spread offset
    LOTS = 15  # Increased lots per side to capture more volume from NPCs
    MAX_POSITION = 60  # Controlled max position
    INVENTORY_SKEW = 0.08  # Slightly stronger skew to handle larger lots

    def __init__(self, **args):
        self.center = None

    def on_step(self, api):
        if self.center is None:
            self.center = float(api.fv0)

        new_trades = api.new_trades()
        if len(new_trades.side) > 0:
            self.center += float(new_trades.side.sum())

        lo = api.price_min + self.OFFSET + 5
        hi = api.price_max - self.OFFSET - 5
        self.center = min(max(self.center, lo), hi)

        pos = api.position
        skewed = self.center - self.INVENTORY_SKEW * pos

        bid_price = int(round(skewed - self.OFFSET))
        ask_price = int(round(skewed + self.OFFSET))
        if ask_price <= bid_price:
            ask_price = bid_price + 1

        buy_capacity = max(0, self.MAX_POSITION - pos)
        sell_capacity = max(0, self.MAX_POSITION + pos)

        buy_lots = min(self.LOTS, buy_capacity, api.qty_max)
        sell_lots = min(self.LOTS, sell_capacity, api.qty_max)

        want = {}
        if buy_lots > 0:
            want[(api.BUY, bid_price)] = buy_lots
        if sell_lots > 0:
            want[(api.SELL, ask_price)] = sell_lots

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
