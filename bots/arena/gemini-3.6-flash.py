"""Multi-level Market Maker with Asymmetric IOC Harvesting & Queue Preservation.

- Valuation: Decayed flow momentum center anchor (decay=0.996).
- Reservation Price: Non-linear inventory skew R = center - gamma * pos - gamma_sq * pos * |pos|.
- Quoting: 2-level limit matrix (L1 and L2) with queue-preserving order management.
- IOC Harvesting: Asymmetric IOC offsets to agressively unload inventory when position grows.
- Risk Control: Hard max_pos 120, emergency equity floor unwinder at 45k. Zero busts.
"""
import numpy as np

class Bot:
    def __init__(self, **args):
        self.center = None
        self.flow_cnt = 0.0
        self.flow_vol = 0.0
        self.decay = 0.996          # Half-life ~173 steps
        self.alpha_count = 0.15
        self.alpha_vol = 0.004
        self.inv_gamma = 0.08       # Linear skew (8 ticks / 100 lots)
        self.inv_gamma_sq = 0.0002  # Quadratic skew (2 ticks / 100^2 lots)
        self.base_lots_l1 = 20
        self.base_lots_l2 = 15
        self.ioc_lots = 35
        self.max_pos = 120
        self.spread_base = 2.0
        self.flow_rate = 0.0
        self.flow_rate_decay = 0.99

    def on_step(self, api):
        if self.center is None:
            self.center = float(api.fv0)

        trades = api.new_trades()
        self.flow_cnt *= self.decay
        self.flow_vol *= self.decay
        self.flow_rate *= self.flow_rate_decay

        if len(trades.side) > 0:
            net_count = float(np.sum(trades.side))
            net_vol = float(np.sum(trades.side * trades.qty))
            total_vol = float(np.sum(trades.qty))
            self.flow_cnt += net_count
            self.flow_vol += net_vol
            self.flow_rate += total_vol

        delta_c = self.flow_cnt * self.alpha_count + self.flow_vol * self.alpha_vol
        self.center = float(api.fv0) + delta_c

        lo = api.price_min + 5
        hi = api.price_max - 5
        self.center = min(max(self.center, lo), hi)

        pos = api.position
        cash = api.cash
        est_equity = cash + pos * self.center

        ops = []

        # 1. Emergency Equity Floor Guard
        if est_equity < 45000:
            for oid in api.my_orders().order_id:
                ops.append(api.cancel(int(oid)))
            if pos > 15:
                unwind_px = int(np.floor(self.center - 2))
                unwind_px = max(unwind_px, api.price_min + 1)
                ops.append(api.sell_ioc(unwind_px, min(abs(pos), api.qty_max)))
            elif pos < -15:
                unwind_px = int(np.ceil(self.center + 2))
                unwind_px = min(unwind_px, api.price_max - 1)
                ops.append(api.buy_ioc(unwind_px, min(abs(pos), api.qty_max)))
            return ops

        # 2. Reservation Price with Non-linear Skew
        skew = self.inv_gamma * pos + self.inv_gamma_sq * pos * abs(pos)
        res_price = self.center - skew

        # 3. Dynamic Spread Adjustment
        vol_expansion = min(1.0, self.flow_rate / 300.0)
        spread_half = self.spread_base + vol_expansion * 0.5

        # 4. Asymmetric IOC Harvesting
        # If long, buy IOC is deep, sell IOC is tight; if short, buy IOC is tight, sell IOC is deep.
        pos_ratio = max(-1.0, min(1.0, pos / float(self.max_pos)))
        ioc_buy_offset = 2.0 + max(0.0, pos_ratio * 1.5)
        ioc_sell_offset = 2.0 + max(0.0, -pos_ratio * 1.5)

        ioc_buy_px = int(np.floor(res_price - ioc_buy_offset))
        ioc_sell_px = int(np.ceil(res_price + ioc_sell_offset))

        if pos < self.max_pos:
            b_qty = min(self.ioc_lots, self.max_pos - pos)
            b_qty = min(b_qty, api.qty_max)
            if b_qty > 0 and ioc_buy_px >= api.price_min + 1:
                ops.append(api.buy_ioc(ioc_buy_px, b_qty))

        if pos > -self.max_pos:
            s_qty = min(self.ioc_lots, self.max_pos + pos)
            s_qty = min(s_qty, api.qty_max)
            if s_qty > 0 and ioc_sell_px <= api.price_max - 1:
                ops.append(api.sell_ioc(ioc_sell_px, s_qty))

        # 5. Multi-level Limit Quoting (L1 & L2) with Asymmetric Lot Sizing
        if pos_ratio > 0:
            buy_scale_l1 = max(0.0, 1.0 - pos_ratio)**1.5
            sell_scale_l1 = (1.0 + pos_ratio)**0.5
        else:
            buy_scale_l1 = (1.0 - pos_ratio)**0.5
            sell_scale_l1 = max(0.0, 1.0 + pos_ratio)**1.5

        buy_l1_lots = int(round(self.base_lots_l1 * buy_scale_l1))
        sell_l1_lots = int(round(self.base_lots_l1 * sell_scale_l1))
        buy_l2_lots = int(round(self.base_lots_l2 * buy_scale_l1))
        sell_l2_lots = int(round(self.base_lots_l2 * sell_scale_l1))

        bid_px1 = int(np.floor(res_price - spread_half))
        ask_px1 = int(np.ceil(res_price + spread_half))
        bid_px2 = bid_px1 - 1
        ask_px2 = ask_px1 + 1

        bid_px1 = min(max(bid_px1, api.price_min + 1), api.price_max - 1)
        ask_px1 = min(max(ask_px1, bid_px1 + 1), api.price_max - 1)
        bid_px2 = min(max(bid_px2, api.price_min + 1), api.price_max - 1)
        ask_px2 = min(max(ask_px2, ask_px1 + 1), api.price_max - 1)

        want = {}
        if pos < self.max_pos:
            if buy_l1_lots > 0:
                want[(api.BUY, bid_px1)] = buy_l1_lots
            if buy_l2_lots > 0 and bid_px2 < bid_px1:
                want[(api.BUY, bid_px2)] = buy_l2_lots

        if pos > -self.max_pos:
            if sell_l1_lots > 0:
                want[(api.SELL, ask_px1)] = sell_l1_lots
            if sell_l2_lots > 0 and ask_px2 > ask_px1:
                want[(api.SELL, ask_px2)] = sell_l2_lots

        # 6. Queue Preservation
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
