"""Aggressive market-making bot.

- EMA price estimate; buy/sell OFFSET ticks away.
- Uses LOT size, stops near bust, skips wide spreads.
"""

class Bot:
    # Tunable parameters (aggressive configuration)
    OFFSET = 3  # tighter offset for more aggressive fills
    MAX_POSITION = 100          # higher inventory for more exposure
    LOT = 300                  # larger order size for more liquidity
    SPREAD_THRESHOLD = 1      # avoid very wide spreads
    AHEAD_THRESHOLD = 50     # more aggressive cancellation of lagging orders
    RISK_BUFFER = 150        # more aggressive risk taking

    LOSS_TOLERANCE = 0.35  # allow up to 35% drawdown before halting
    def __init__(self, **args):
        # initialize EMA state for price smoothing
        self.prev_est = None
        self.start_cash = None  # will be set on first step


    def _price_estimate(self, api):
        # Prefer mid price; fall back to opening FV if mid not available
        price = int(api.mid) if api.mid is not None else int(api.fv0)
        # Update EMA of price estimate
        if self.prev_est is None:
            self.prev_est = price
        else:
            self.prev_est = int(self.prev_est * 0.9 + price * 0.1)
        # Clamp to market bounds respecting offset
        lo = api.price_min + self.OFFSET
        hi = api.price_max - self.OFFSET
        return max(lo, min(self.prev_est, hi))

    def on_step(self, api):
        # Skip trading if the current best spread is too wide
        if api.best_bid is not None and api.best_ask is not None:
            if (api.best_ask - api.best_bid) > self.SPREAD_THRESHOLD:
                return [api.cancel(int(oid)) for oid in api.my_orders().order_id]

        # Initialize start cash on first step
        if self.start_cash is None:
            self.start_cash = api.cash
        price_est = self._price_estimate(api)
        equity = api.cash + api.position * price_est
        # Stop trading if equity falls more than LOSS_TOLERANCE from start cash
        if equity < self.start_cash * (1 - getattr(self, 'LOSS_TOLERANCE', 0)):
            return [api.cancel(int(oid)) for oid in api.my_orders().order_id]
        # Also stop if near bust level
        if equity < api.bust_level + self.RISK_BUFFER:
            return [api.cancel(int(oid)) for oid in api.my_orders().order_id]

        # Desired orders (one buy, one sell) respecting inventory limits
        recent_trades = api.new_my_trades()
        aggressive_vol = int(recent_trades.aggressive.sum()) if hasattr(recent_trades, 'aggressive') else 0
        dynamic_offset = max(1, self.OFFSET - aggressive_vol // 100)
        if api.best_bid is not None and api.best_ask is not None:
            spread = api.best_ask - api.best_bid
            if spread <= 1:
                dynamic_offset = max(1, dynamic_offset - 1)
        if hasattr(api, 'm'):
            sentiment = abs(int(api.m))
            extra = sentiment // 50
            dynamic_offset = min(self.OFFSET, dynamic_offset + extra)

        depth = api.book(k=5, exclude_mine=True)
        total_lots = int(depth.bid_lots.sum() + depth.ask_lots.sum()) if hasattr(depth, 'bid_lots') else 0
        # Scale lot size based on market depth and available equity buffer
        # Base lot
        lot = self.LOT
        # If market depth is shallow, increase lot to provide liquidity (capped by qty_max)
        if total_lots < 200:
            lot = min(api.qty_max, max(1, self.LOT * 2))
        # If market depth is very deep, reduce lot to avoid over‑exposure
        elif total_lots > 800:
            lot = max(1, self.LOT // 2)
        # Further scale by equity buffer: less buffer => smaller orders
        buffer_ratio = max(0.0, (equity - (api.bust_level + self.RISK_BUFFER)) / (api.bust_level + self.RISK_BUFFER))
        # Clamp between 0.2 and 1.0 to keep some activity
        buffer_ratio = max(0.2, min(1.0, buffer_ratio))
        lot = int(lot * buffer_ratio)
        # Ensure a reasonable minimum lot size to stay active
        lot = max(50, lot)

        want = {}
        if api.position < self.MAX_POSITION:
            want[(api.BUY, price_est - dynamic_offset)] = lot
        if api.position > -self.MAX_POSITION:
            want[(api.SELL, price_est + dynamic_offset)] = lot

        ops = []
        # Cancel self‑trade notices
        for nid in api.new_notices().order_id:
            ops.append(api.cancel(int(nid)))

        mine = api.my_orders()
        have = {}
        # Cancel orders far behind in queue
        for oid, side, price, left, ahead in zip(mine.order_id, mine.side, mine.price, mine.remaining, mine.lots_ahead):
            if ahead > self.AHEAD_THRESHOLD:
                ops.append(api.cancel(int(oid)))
                continue
            key = (int(side), int(price))
            if key in want:
                have[key] = have.get(key, 0) + int(left)
            else:
                ops.append(api.cancel(int(oid)))
        # Place missing orders
        for (side, price), needed in want.items():
            missing = needed - have.get((side, price), 0)
            if missing > 0:
                if side == api.BUY:
                    ops.append(api.buy(int(price), int(missing)))
                else:
                    ops.append(api.sell(int(price), int(missing)))
        return ops
