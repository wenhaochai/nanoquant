import numpy as np

class Bot:
    """v60: Multi-level Imbalance and Smoothed Momentum.
    Uses multiple book levels for imbalance and a smoothed mid-price trend.
    Refines risk management from v58.
    """
    OFFSET = 3
    LOTS = 10
    MAX_POSITION = 100

    ALPHA_MID = 0.05
    ALPHA_MOM = 0.1
    ALPHA_VOL = 0.05
    ALPHA_IMB = 0.1

    IMBALANCE_WEIGHT = 1.5
    MOMENTUM_WEIGHT = 1.0
    VOL_SCALE = 2.5

    def __init__(self, **args):
        self.mid_ema = None
        self.momentum_ema = 0.0
        self.vol_ema = 0.0
        self.imb_ema = 0.0
        self.last_mid = None

    def on_step(self, api):
        if self.mid_ema is None:
            self.mid_ema = float(api.mid) if api.mid is not None else 1000.0
            self.last_mid = self.mid_ema
            self.momentum_ema = 0.0
            self.vol_ema = 0.0
            self.imb_ema = 0.0
            return []

        current_mid = api.mid
        if current_mid is None:
            return []

        current_mid = float(current_mid)

        # 1. Update Market Signals
        self.mid_ema = (1.0 - self.ALPHA_MID) * self.mid_ema + self.ALPHA_MID * current_mid
        returns = abs(current_mid - self.last_mid)
        self.vol_ema = (1.0 - self.ALPHA_VOL) * self.vol_ema + self.ALPHA_VOL * returns
        self.last_mid = current_mid

        # Smoothed momentum (price trend)
        price_momentum = current_mid - self.mid_ema
        self.momentum_ema = (1.0 - self.ALPHA_MOM) * self.momentum_ema + self.ALPHA_MOM * price_momentum

        # Multi-level imbalance
        imbalance = 0.0
        book = api.book(k=5, exclude_mine=True)
        if len(book.bid_px) > 0 and len(book.ask_px) > 0:
            bid_lots_sum = float(np.sum(book.bid_lots[:5]))
            ask_lots_sum = float(np.sum(book.ask_lots[:5]))
            if bid_lots_sum + ask_lots_sum > 0:
                imbalance = (bid_lots_sum - ask_lots_sum) / (bid_lots_sum + ask_lots_sum)

        self.imb_ema = (1.0 - self.ALPHA_IMB) * self.imb_ema + self.ALPHA_IMB * imbalance

        # 2. Center Estimation
        center = self.mid_ema + (self.MOMENTUM_WEIGHT * self.momentum_ema) + (self.IMBALANCE_WEIGHT * self.imb_ema)

        # 3. Spread and Skew Calculation
        pos_norm = api.position / float(self.MAX_POSITION)

        # Base spread from volatility
        base_spread = self.OFFSET + (self.VOL_SCALE * self.vol_ema)

        # Inventory-based spread expansion and skew
        dynamic_offset = base_spread * np.exp(0.8 * (pos_norm**2))
        skew = pos_norm * self.OFFSET * 3.0

        bid_price = int(center - dynamic_offset - skew)
        ask_price = int(center + dynamic_offset - skew)

        bid_price = int(max(api.price_min, min(api.price_max, bid_price)))
        ask_price = int(max(api.price_min, min(api.price_max, ask_price)))

        # 4. Quantity Scaling
        q_target_base = min(self.LOTS, api.qty_max)
        q_target = int(q_target_base * (1.0 - 0.7 * abs(pos_norm)))
        q_target = max(1, q_target)

        # 5. Order Management
        want = {}
        if api.position < self.MAX_POSITION:
            want[(api.BUY, bid_price)] = q_target
        if api.position > -self.MAX_POSITION:
            want[(api.SELL, ask_price)] = q_target

        ops = []
        mine = api.my_orders()
        have = {}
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
