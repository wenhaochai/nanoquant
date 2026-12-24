
import numpy as np

class Bot:
    """
    v06: Final Robust Market Maker
    - Valuation: Weighted combination of immediate flow, smoothed flow momentum,
      and mid-price drift. This provides a balance between responsiveness
      to short-term moves and stability.
    - Inventory Management: Strong non-linear skew and adaptive spread
      to force position neutrality and prevent busts.
    - Sizing: Dynamic lot sizes that decrease as position limits are approached.
    - Risk Control: Strict position limits and bounded center movement.
    """

    def __init__(self, **args):
        self.center = None
        self.flow_ema = 0.0
        self.ema_alpha = 0.04   # Smooth flow momentum
        self.drift_alpha = 0.015 # Mid-price drift speed
        self.base_offset = 3.5   # Base spread half-width
        self.max_position = 70   # Strict limit to avoid busting
        self.momentum_gain = 0.1 # Weight for flow EMA

    def on_step(self, api):
        # 1. Update Valuation (Center)
        if self.center is None:
            self.center = float(api.fv0)

        # Trade flow signal (aggressive buys - aggressive sells)
        trades = api.new_trades()
        flow = np.sum(trades.side) if len(trades.step) > 0 else 0

        # Update Flow EMA for momentum (indirectly tracking market sentiment 'm')
        self.flow_ema = (1 - self.ema_alpha) * self.flow_ema + self.ema_alpha * flow

        # Center movement:
        # - immediate flow: captures sudden shifts
        # - momentum: tracks the prevailing trend
        # - mid-price drift: prevents the bot's valuation from drifting too far from the market
        self.center += (flow + self.momentum_gain * self.flow_ema)

        mid = api.mid
        if mid is not None:
            self.center += self.drift_alpha * (mid - self.center)

        # Clamp center to avoid extreme valuations
        lo, hi = api.price_min + 20, api.price_max - 20
        self.center = max(lo, min(hi, self.center))

        # 2. Inventory-Based Adjustments
        pos = api.position

        # Non-linear skew: Shift center to attract trades that reduce position.
        # The quadratic term increases the pressure to revert at higher positions.
        skew = 0.06 * pos + 0.0015 * (pos**2 * np.sign(pos))
        center = self.center - skew

        # Adaptive Spread: Widen the spread as position increases to reduce
        # the probability of taking on more risk.
        spread_adj = 0.02 * abs(pos)
        buy_offset = self.base_offset + spread_adj
        sell_offset = self.base_offset + spread_adj

        # 3. Determine Quote Prices
        buy_px = int(round(center - buy_offset))
        sell_px = int(round(center + sell_offset))

        # Bound to API price range
        buy_px = max(api.price_min, min(api.price_max, buy_px))
        sell_px = max(api.price_min, min(api.price_max, sell_px))

        # 4. Dynamic Order Sizing
        # Scale lot size based on proximity to max_position.
        # Range: 12 lots at pos=0 down to 6 lots at pos=max_position.
        pos_ratio = abs(pos) / self.max_position
        lots = int(12 - 6 * pos_ratio)
        lots = max(1, min(lots, api.qty_max))

        want = {}
        # Only quote if we have room for the position
        if pos < self.max_position:
            want[(api.BUY, buy_px)] = lots
        if pos > -self.max_position:
            want[(api.SELL, sell_px)] = lots

        # 5. Order Management (Keep existing orders if they match 'want')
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
                if side == api.BUY:
                    ops.append(api.buy(price, missing))
                else:
                    ops.append(api.sell(price, missing))

        return ops
