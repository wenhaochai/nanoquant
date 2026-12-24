"""Advanced Adaptive Market Maker with Trend Tracking, Imbalance, and Dynamic Inventory Skew.

- Tracks fair value via smoothing mid-price and order book imbalance.
- Dynamically adjusts spreads and inventory skew to capture edge and control risk.
"""

class Bot:
    OFFSET = 3
    LOTS = 15
    MAX_POSITION = 40

    def __init__(self, **args):
        self.center = None
        self.last_mid = None

    def on_step(self, api):
        if self.center is None:
            self.center = int(api.fv0) if hasattr(api, 'fv0') and api.fv0 is not None else (int(api.mid) if api.mid is not None else 1000)

        mid = api.mid
        if mid is not None:
            if self.last_mid is not None:
                diff = float(mid) - float(self.last_mid)
                self.center = int(0.7 * self.center + 0.3 * float(mid) + 0.2 * diff)
            else:
                self.center = int(0.7 * self.center + 0.3 * float(mid))
            self.last_mid = mid

        trades = api.new_trades()
        if len(trades) > 0:
            net_flow = int(trades.side.sum())
            self.center += net_flow // 2

        book = api.book(3)
        if len(book.bid_lots) > 0 and len(book.ask_lots) > 0:
            bid_vol = book.bid_lots.sum()
            ask_vol = book.ask_lots.sum()
            total_vol = bid_vol + ask_vol
            if total_vol > 0:
                imbalance = (bid_vol - ask_vol) / total_vol
                self.center += int(imbalance * 3)

        lo, hi = api.price_min + self.OFFSET + 1, api.price_max - self.OFFSET - 1
        self.center = min(max(self.center, lo), hi)

        # Inventory skew
        skew = int(api.position // 4)
        lots = min(self.LOTS, api.qty_max)
        want = {}

        buy_offset = max(1, self.OFFSET + skew)
        sell_offset = max(1, self.OFFSET - skew)

        if api.position < self.MAX_POSITION:
            want[(api.BUY, self.center - buy_offset)] = lots
        if api.position > -self.MAX_POSITION:
            want[(api.SELL, self.center + sell_offset)] = lots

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
