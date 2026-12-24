"""Adaptive market maker using public order flow and inventory-skewed quotes.
Tracks the market's trading level and controls risk with bounded inventory.
"""
import math


class Bot:
    def __init__(self, **args):
        self.center = None
        self.flow = 0.0
        self.slow = None

    def on_step(self, api):
        if self.center is None:
            self.center = float(api.fv0)
        trades = api.new_trades()
        if len(trades.side):
            sign = int(trades.side[-1])
            self.center += 1.8 * sign
        book = api.book(k=1, exclude_mine=True)
        if len(book.bid_px) and len(book.ask_px):
            mid = (int(book.bid_px[0]) + int(book.ask_px[0])) * 0.5
            self.center += 0.05 * max(-30.0, min(30.0, mid - self.center))
        pos = int(api.position)
        self.slow = self.center if self.slow is None else self.slow + 0.002 * (self.center - self.slow)
        wealth = api.cash + pos * self.center
        risk = max(0.025, 0.04 * (100000.0 / max(100000.0,wealth))**0.5) * max(1.0, min(4.0, 100000.0 / max(25000.0, wealth)))
        fair = self.center + 0.5 * (self.slow - self.center) - risk * pos
        bid = fair - 30
        ask = fair + 30
        if len(book.bid_px):
            bid = min(fair - 1.0, max(bid, int(book.bid_px[0]) + 1))
        if len(book.ask_px):
            ask = max(fair + 1.0, min(ask, int(book.ask_px[0]) - 1))
        bid = max(api.price_min, min(api.price_max - 1, int(math.floor(bid))))
        ask = max(bid + 1, min(api.price_max, int(math.ceil(ask))))
        lots = min(api.qty_max, 100, max(1, int(0.5 / risk)))
        want = {}
        if pos < 800:
            want[(1, bid)] = min(lots, 800 - pos)
        if pos > -800:
            want[(-1, ask)] = min(lots, 800 + pos)
        for level in range(1, 7):
            deep_bid = max(api.price_min, bid - level * 1)
            deep_ask = min(api.price_max, ask + level * 1)
            if pos < 600 and deep_bid < bid:
                want[(1, deep_bid)] = min(api.qty_max, max(1,int(12*.04/risk)), 800-pos)
            if pos > -600 and deep_ask > ask:
                want[(-1, deep_ask)] = min(api.qty_max, max(1,int(12*.04/risk)), 800+pos)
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
                ops.append(api.buy(price, missing) if side == 1 else api.sell(price, missing))
        return ops
