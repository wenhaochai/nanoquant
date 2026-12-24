import math
import numpy as np

class Bot:
    HALF_SPREAD = 4.0
    SPREAD_VOL_K = 2.5
    LOTS = 5
    SKEW_SCALE = 2.0
    FLOW_GAIN = 0.35
    VOL_WINDOW = 4000
    VOL_SAMPLE_EVERY = 20
    VOL_BLEND = 0.3
    K_SIGMA = 4.5
    BUFFER_MULT = 1.2
    HARD_CAP = 60.0
    MIN_MAX_POS = 5.0

    def __init__(self, **args):
        self.center = None
        self.sigma_lo = 0.5
        self.sigma_hi = 1.0
        self.sigma_hat = 0.85
        self._mid_hist_step = []
        self._mid_hist_val = []
        self._last_sample_step = 0

    def _update_center_and_vol(self, api):
        t = api.step
        if self.center is None:
            self.center = float(api.fv0)
            lo, hi = api.sigma_range
            self.sigma_lo, self.sigma_hi = float(lo), float(hi)
            self.sigma_hat = math.sqrt(self.sigma_lo * self.sigma_hi)
            return

        tr = api.new_trades()
        if tr.price.size:
            # Use VWAP of trades as a direct pull target, fast gain, no book-mid anchor.
            vwap = float(np.average(tr.price, weights=tr.qty))
            self.center += self.FLOW_GAIN * (vwap - self.center)

        lo, hi = api.price_min + 5, api.price_max - 5
        self.center = min(max(self.center, lo), hi)

        b = api.book(k=1, exclude_mine=True)
        ext_mid = None
        if len(b.bid_px) and len(b.ask_px):
            ext_mid = (int(b.bid_px[0]) + int(b.ask_px[0])) / 2.0

        if ext_mid is not None and t - self._last_sample_step >= self.VOL_SAMPLE_EVERY:
            self._mid_hist_step.append(t)
            self._mid_hist_val.append(ext_mid)
            self._last_sample_step = t
            cutoff = t - self.VOL_WINDOW
            while self._mid_hist_step and self._mid_hist_step[0] < cutoff:
                self._mid_hist_step.pop(0)
                self._mid_hist_val.pop(0)
            n = len(self._mid_hist_val)
            if n >= 20:
                vals = np.asarray(self._mid_hist_val)
                steps = np.asarray(self._mid_hist_step)
                dv = np.diff(vals)
                dt = np.diff(steps).astype(float)
                dt[dt <= 0] = 1.0
                per_step_var = dv * dv / dt
                est_var = float(np.median(per_step_var))
                est_sigma = math.sqrt(max(est_var, 1e-9))
                est_sigma = min(max(est_sigma, self.sigma_lo), self.sigma_hi)
                self.sigma_hat = (1 - self.VOL_BLEND) * self.sigma_hat + self.VOL_BLEND * est_sigma
                self.sigma_hat = min(max(self.sigma_hat, self.sigma_lo), self.sigma_hi)

    def on_step(self, api):
        self._update_center_and_vol(api)
        t = api.step
        remaining = api.T - t
        equity = api.cash + api.position * self.center
        cushion = max(0.0, equity - self.BUFFER_MULT * api.bust_level)
        denom = self.K_SIGMA * self.sigma_hat * math.sqrt(remaining + 1.0) + 1e-6
        max_pos = min(cushion / denom, self.HARD_CAP)
        max_pos = max(max_pos, self.MIN_MAX_POS)
        half_spread = self.HALF_SPREAD + self.SPREAD_VOL_K * max(0.0, self.sigma_hat - self.sigma_lo)
        half_spread = max(1.0, half_spread)
        pos = api.position

        ops = []

        skew = -self.SKEW_SCALE * (pos / max_pos) * half_spread
        center = self.center + skew
        bid_price = int(round(center - half_spread))
        ask_price = int(round(center + half_spread))
        bid_price = max(api.price_min, min(api.price_max, bid_price))
        ask_price = max(api.price_min, min(api.price_max, ask_price))
        if bid_price >= ask_price:
            if ask_price < api.price_max:
                ask_price = bid_price + 1
            else:
                bid_price = ask_price - 1
        buy_cap = max_pos - pos
        sell_cap = max_pos + pos
        lots = min(self.LOTS, api.qty_max)
        buy_lots = int(min(lots, max(0.0, buy_cap)))
        sell_lots = int(min(lots, max(0.0, sell_cap)))
        want = {}
        if buy_lots > 0:
            want[(api.BUY, bid_price)] = buy_lots
        if sell_lots > 0:
            want[(api.SELL, ask_price)] = sell_lots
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
