"""
Adaptive Market Maker v43:
- High-Frequency Valuation: Combines EMA-based valuation with a responsive 'fast-hit' imbalance signal.
- Optimized Reaction: Increased FAST_HIT_SENSITIVITY and IMBALANCE_ALPHA for sharper momentum capture.
- Competitive Pricing: Tightened BASE_OFFSET to 2.8 to maximize turnover and fill rate.
- Smooth Risk Control: Refined non-linear skew with lower SKEW_STRENGTH for stable center adjustments.
- High Capacity: MAX_POSITION set to 100 to allow for meaningful directional capture.
- NaN-Safe: Comprehensive checks for NaN values in API inputs and internal state.
"""
import numpy as np

class Bot:
    BASE_OFFSET = 2.8
    LOTS = 12
    MAX_POSITION = 100
    SKEW_STRENGTH = 0.15
    FAST_ALPHA = 0.5
    TRADE_ALPHA = 0.2
    VOL_ALPHA = 0.1
    IMBALANCE_ALPHA = 0.4
    IMBALANCE_SENSITIVITY = 1.5
    FAST_HIT_ALPHA = 0.5
    FAST_HIT_SENSITIVITY = 1.0

    def __init__(self, **args):
        self.center = None
        self.trade_center = None
        self.imbalance_ema = 0.0
        self.fast_hit_ema = 0.0
        self.vol = 1.0
        self.prev_mid = None

    def on_step(self, api):
        mid = api.mid

        # 1. Handle missing or NaN mid-price
        if mid is None or np.isnan(mid):
            if self.center is None:
                fv0 = float(api.fv0)
                if np.isnan(fv0):
                    fv0 = 1000.0
                self.center = fv0
                self.trade_center = fv0
            return []

        # 2. Update Center EMA
        if self.center is None:
            self.center = mid
            self.trade_center = mid
        else:
            self.center = (self.FAST_ALPHA * mid) + (1 - self.FAST_ALPHA) * self.center

        # 3. Update Trade-weighted and Imbalance Signals
        trades = api.new_trades()
        latest_imbalance = 0.0
        if len(trades) > 0:
            sum_qty = np.sum(trades.qty)
            if sum_qty > 0:
                # Price momentum
                vwap = np.sum(trades.price * trades.qty) / sum_qty
                self.trade_center = (self.TRADE_ALPHA * vwap) + (1 - self.TRADE_ALPHA) * self.trade_center

                # Volume imbalance: (Buy Vol - Sell Vol) / Total Vol
                net_vol = np.sum(trades.side * trades.qty)
                latest_imbalance = net_vol / sum_qty
        else:
            self.trade_center = (0.01 * self.center) + (0.99 * self.trade_center)

        # Update bounded imbalance momentum (Medium-term)
        self.imbalance_ema = (self.IMBALANCE_ALPHA * latest_imbalance) + (1 - self.IMBALANCE_ALPHA) * self.imbalance_ema
        # Update fast-hit imbalance (Short-term)
        self.fast_hit_ema = (self.FAST_HIT_ALPHA * latest_imbalance) + (1 - self.FAST_HIT_ALPHA) * self.fast_hit_ema

        # 4. Blend for Final Valuation
        # EMA-based valuation + responsive 'Fast-Hit' reaction
        ema_valuation = (0.7 * self.center) + (0.3 * self.trade_center) + (self.imbalance_ema * self.IMBALANCE_SENSITIVITY)
        valuation = ema_valuation + (self.fast_hit_ema * self.FAST_HIT_SENSITIVITY)

        # 5. Update Volatility
        if self.prev_mid is not None and not np.isnan(self.prev_mid):
            diff = abs(mid - self.prev_mid)
            self.vol = (self.VOL_ALPHA * diff) + (1 - self.VOL_ALPHA) * self.vol
        self.prev_mid = mid

        # 6. Calculate Spread and Bounds
        offset = self.BASE_OFFSET + (1.5 * self.vol)
        lo, hi = api.price_min + offset, api.price_max - offset
        valuation = min(max(valuation, lo), hi)

        # 7. Inventory Risk Management (Skew)
        pos = api.position
        pos_ratio = pos / self.MAX_POSITION
        # Non-linear skew to prevent excessive exposure at limits
        skew = self.SKEW_STRENGTH * pos * (1.0 + (pos_ratio**2) * 2.0)
        adjusted_center = valuation - skew

        lots = min(self.LOTS, api.qty_max)

        # 8. Order Generation with NaN safety
        want = {}

        if pos < self.MAX_POSITION:
            bid_val = adjusted_center - offset
            if not np.isnan(bid_val):
                bid_px = int(round(bid_val))
                if api.price_min <= bid_px <= api.price_max:
                    want[(api.BUY, bid_px)] = lots

        if pos > -self.MAX_POSITION:
            ask_val = adjusted_center + offset
            if not np.isnan(ask_val):
                ask_px = int(round(ask_val))
                if api.price_min <= ask_px <= api.price_max:
                    want[(api.SELL, ask_px)] = lots

        # 9. Order Management
        ops = []
        have = {}
        mine = api.my_orders()
        if len(mine.order_id) > 0:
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
