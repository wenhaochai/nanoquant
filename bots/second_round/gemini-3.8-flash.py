"""Test Bot 7: Refined Pure MM
- Fast consensus FV tracking (alpha=0.15, clamp=1.0)
- Optimal fixed half_spread = 2.5
- Base lots = 8
- Max pos = 50 with hard cutoff at 40 (only quote to flatten when |pos| >= 40)
- End-of-day deterministic unwinding
"""
import math

class Bot:
    def __init__(self, **args):
        self.fv = None
        self.alpha = 0.15          # EMA weight
        self.max_delta = 1.0       # Max step change in FV
        self.gamma = 0.07          # Inventory skew per lot
        self.max_pos = 50          # Max position
        self.cutoff_pos = 38       # Beyond this, only quote to flatten
        self.half_spread = 2.5     # Half spread in ticks
        self.lots = 8              # Lot size

    def on_step(self, api):
        step = api.step
        T = api.T

        # 1. Consensus Fair Value tracking from competitor quotes
        book = api.book(2, exclude_mine=True)
        has_bids = len(book.bid_px) > 0
        has_asks = len(book.ask_px) > 0

        if self.fv is None:
            if has_bids and has_asks:
                self.fv = (float(book.bid_px[0]) + float(book.ask_px[0])) * 0.5
            else:
                self.fv = float(api.fv0)

        if has_bids and has_asks:
            best_bid = float(book.bid_px[0])
            best_ask = float(book.ask_px[0])
            spread = best_ask - best_bid
            if 0 < spread <= 10.0:
                mid = (best_bid + best_ask) * 0.5
                delta = max(-self.max_delta, min(self.max_delta, self.alpha * (mid - self.fv)))
                self.fv += delta

        self.fv = max(float(api.price_min + 10), min(float(api.price_max - 10), self.fv))

        # 2. Risk Tapering near End-of-Day
        if step > T - 1500:
            fraction_left = max(0.02, (T - step) / 1500.0)
            eff_max_pos = max(5, int(self.max_pos * fraction_left))
            eff_gamma = self.gamma * (1.0 + (1.0 - fraction_left) * 3.0)
        else:
            eff_max_pos = self.max_pos
            eff_gamma = self.gamma

        pos = api.position

        # Reservation price
        r = self.fv - eff_gamma * pos

        target_bid = int(math.floor(r - self.half_spread))
        target_ask = int(math.ceil(r + self.half_spread))

        if target_bid >= target_ask:
            target_bid = target_ask - 1

        target_bid = max(api.price_min, min(api.price_max, target_bid))
        target_ask = max(api.price_min, min(api.price_max, target_ask))

        want = {}
        # Only buy if pos < eff_max_pos AND pos < cutoff_pos
        if pos < eff_max_pos and pos < self.cutoff_pos:
            want[(api.BUY, target_bid)] = min(self.lots, eff_max_pos - pos, api.qty_max)
        # Only sell if pos > -eff_max_pos AND pos > -cutoff_pos
        if pos > -eff_max_pos and pos > -self.cutoff_pos:
            want[(api.SELL, target_ask)] = min(self.lots, pos - (-eff_max_pos), api.qty_max)

        # 3. Order Management (preserve queue priority)
        ops = []
        mine = api.my_orders()
        have = {}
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
