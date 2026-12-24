"""Adaptive market maker. Fair value tracked by slow EWMA of the volume-weighted
trade price (falling back to the external best-bid/ask mid, excluding our own
resting orders, to avoid a self-referential feedback loop). Quotes a reservation
price skewed away from fair value by inventory (stronger late in the day), with
spread that widens with estimated volatility; size shrinks near position caps,
and an emergency IOC flattens the position if equity drops too close to bust.
"""
import numpy as np


class Bot:
    ALPHA = 0.15        # EWMA weight toward observed trade/mid price
    VAR_BETA = 0.02      # EWMA weight for realized-variance update
    SPREAD_BASE = 2.0    # minimum half-spread, in ticks
    SPREAD_VOL = 4.0     # half-spread added per unit of sigma_est
    SKEW_COEF = 0.08     # reservation-price shift per unit of position * variance
    END_BOOST = 4.0      # extra skew multiplier at the very end of the day
    BASE_LOTS = 15
    MAX_POSITION = 90
    EQUITY_FLOOR = 45000  # start de-risking below this estimated equity
    EQUITY_PANIC = 32000  # flatten aggressively below this

    def __init__(self, **args):
        self.fv = None
        self.var = 0.6  # initial guess, mid of sigma_range**2

    def on_step(self, api):
        if self.fv is None:
            self.fv = float(api.fv0)

        trades = api.new_trades()
        n = len(trades.price) if trades.price is not None else 0
        if n:
            vwap = float((trades.price * trades.qty).sum()) / float(trades.qty.sum())
            target = vwap
            have_target = True
        else:
            book = api.book(k=1, exclude_mine=True)
            bb = book.bid_px[0] if len(book.bid_px) else None
            ba = book.ask_px[0] if len(book.ask_px) else None
            if bb is not None and ba is not None:
                target = (float(bb) + float(ba)) / 2.0
                have_target = True
            else:
                target = self.fv
                have_target = False

        if have_target:
            d = target - self.fv
            self.var = (1 - self.VAR_BETA) * self.var + self.VAR_BETA * d * d
            self.fv = (1 - self.ALPHA) * self.fv + self.ALPHA * target

        half_spread = self.SPREAD_BASE + self.SPREAD_VOL * (self.var ** 0.5)

        time_left_frac = max(0.0, (api.T - api.step) / api.T)
        skew_mult = 1.0 + (1.0 - time_left_frac) * self.END_BOOST
        pos = api.position
        reservation = self.fv - pos * self.SKEW_COEF * (self.var ** 0.5) * skew_mult

        lo, hi = api.price_min + 1, api.price_max - 1
        bid_px = int(round(reservation - half_spread))
        ask_px = int(round(reservation + half_spread))
        if ask_px <= bid_px:
            ask_px = bid_px + 1
        bid_px = min(max(bid_px, lo), hi)
        ask_px = min(max(ask_px, lo), hi)
        if ask_px <= bid_px:
            bid_px, ask_px = min(bid_px, hi - 1), max(ask_px, lo + 1)

        # Estimated equity for a risk cutoff (uses our fv estimate, not raw mid).
        equity_est = api.cash + pos * self.fv

        ops = []
        mine = api.my_orders()

        if equity_est < self.EQUITY_PANIC and pos != 0:
            # Emergency: cancel everything and flatten with an aggressive IOC.
            for oid in mine.order_id:
                ops.append(api.cancel(int(oid)))
            qty = min(abs(pos), api.qty_max)
            if pos > 0:
                ops.append(api.sell_ioc(lo, qty))
            else:
                ops.append(api.buy_ioc(hi, qty))
            return ops

        risk_frac = 1.0
        if equity_est < self.EQUITY_FLOOR:
            risk_frac = max(0.0, (equity_est - self.EQUITY_PANIC) / (self.EQUITY_FLOOR - self.EQUITY_PANIC))

        max_pos = max(5, int(self.MAX_POSITION * risk_frac)) if risk_frac < 1.0 else self.MAX_POSITION

        frac = max(0.0, 1.0 - abs(pos) / max_pos)
        lots = max(1, int(self.BASE_LOTS * frac * risk_frac))
        lots = min(lots, api.qty_max)

        want = {}
        if pos < max_pos and risk_frac > 0:
            want[(api.BUY, bid_px)] = lots
        if pos > -max_pos and risk_frac > 0:
            want[(api.SELL, ask_px)] = lots

        have = {}
        for oid, side, price, left in zip(mine.order_id, mine.side, mine.price, mine.remaining):
            key = (int(side), int(price))
            if key in want:
                have[key] = have.get(key, 0) + int(left)
            else:
                ops.append(api.cancel(int(oid)))
        for (side, price), want_n in want.items():
            missing = want_n - have.get((side, price), 0)
            if missing > 0:
                ops.append(api.buy(price, missing) if side == api.BUY else api.sell(price, missing))
        return ops
