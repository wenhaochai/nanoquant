"""v01: 2-state censored Kalman filter (FV + mood), CRRA risk skew, IOC sniping, and MM ladder."""

import math
import numpy as np


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) * 0.3989422804014327


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x * 0.7071067811865475))


class Bot:
    def __init__(self, **args):
        self.initialized = False
        # 2-state KF: x_fv, x_m
        self.x_fv = 1000.0
        self.x_m = 0.0
        self.P00 = 1.0
        self.P01 = 0.0
        self.P11 = 17.5 * 17.5

        # Nominal model parameters (derived from prior midpoints of log-uniform ranges)
        self.sigma = 0.72
        self.s_obs = 32.0
        self.b_prior = 17.5
        self.D_prior = 450.0
        self.rho = 1.0 - 2.0 / self.D_prior
        self.q_fv = self.sigma * self.sigma
        self.q_m = (self.b_prior * self.b_prior) * (1.0 - self.rho * self.rho)
        self.R_obs = self.s_obs * self.s_obs + 0.5 * self.b_prior * self.b_prior

    def _init_from_api(self, api):
        self.x_fv = float(api.fv0)
        sig_lo, sig_hi = api.sigma_range
        s_lo, s_hi = api.s_range
        b_lo, b_hi = api.b_range
        d_lo, d_hi = api.D_range
        self.sigma = math.sqrt(sig_lo * sig_hi)
        self.s_obs = math.sqrt(s_lo * s_hi)
        self.b_prior = math.sqrt(b_lo * b_hi)
        self.D_prior = math.sqrt(d_lo * d_hi)
        self.rho = 1.0 - 2.0 / self.D_prior
        self.q_fv = self.sigma * self.sigma
        self.q_m = (self.b_prior * self.b_prior) * (1.0 - self.rho * self.rho)
        self.R_obs = self.s_obs * self.s_obs + 0.5 * self.b_prior * self.b_prior
        self.P00 = 1.0
        self.P01 = 0.0
        self.P11 = self.b_prior * self.b_prior
        self.initialized = True

    def _kf_step(self, api):
        # Predict
        rho = self.rho
        self.x_m *= rho
        self.P00 += self.q_fv
        self.P01 *= rho
        self.P11 = rho * rho * self.P11 + self.q_m

        if api.step <= 1:
            return

        # Extract trades excluding our own aggressive fills
        tr = api.new_trades()
        mt = api.new_my_trades()

        n_tr = len(tr.price)
        rem_sides = []
        rem_prices = []
        if n_tr > 0:
            # Build list of our aggressive fills to match out in order
            agg_mask = mt.aggressive
            if len(agg_mask) > 0 and agg_mask.any():
                my_agg = list(
                    zip(
                        mt.price[agg_mask].tolist(),
                        mt.qty[agg_mask].tolist(),
                        mt.side[agg_mask].tolist(),
                    )
                )
                idx_my = 0
                n_my = len(my_agg)
                t_px = tr.price.tolist()
                t_qt = tr.qty.tolist()
                t_sd = tr.side.tolist()
                for px, qt, sd in zip(t_px, t_qt, t_sd):
                    if idx_my < n_my and px == my_agg[idx_my][0] and qt == my_agg[idx_my][1] and sd == my_agg[idx_my][2]:
                        idx_my += 1
                    else:
                        rem_sides.append(sd)
                        rem_prices.append(px)
            else:
                rem_sides = tr.side.tolist()
                rem_prices = tr.price.tolist()

        best_bid = api.best_bid
        best_ask = api.best_ask

        obs_type = None  # 1: V > obs_px, -1: V < obs_px, 0: bid <= V <= ask
        obs_px = 0
        if rem_sides:
            obs_type = int(rem_sides[-1])
            obs_px = int(rem_prices[-1])
        elif best_bid is not None and best_ask is not None:
            obs_type = 0
        elif best_bid is not None:
            obs_type = 1
            obs_px = int(best_bid)
        elif best_ask is not None:
            obs_type = -1
            obs_px = int(best_ask)
        else:
            return

        S_tot = self.P00 + 2.0 * self.P01 + self.P11 + self.R_obs
        std_tot = math.sqrt(S_tot)
        mu_tot = self.x_fv + self.x_m
        cov0 = self.P00 + self.P01
        cov1 = self.P01 + self.P11

        if obs_type == 1:
            z = (obs_px - mu_tot) / std_tot
            if z < 8.0:
                prob = max(1e-15, 1.0 - _norm_cdf(z))
                lam = _norm_pdf(z) / prob
            else:
                lam = z + 1.0 / z
            dv = min(0.99, max(0.0, lam * (lam - z)))
        elif obs_type == -1:
            z = (obs_px - mu_tot) / std_tot
            if z > -8.0:
                prob = max(1e-15, _norm_cdf(z))
                lam = -_norm_pdf(z) / prob
            else:
                lam = z - 1.0 / z
            dv = min(0.99, max(0.0, (-lam) * ((-lam) + z)))
        else:
            za = (best_bid - mu_tot) / std_tot
            zb = (best_ask - mu_tot) / std_tot
            pa = _norm_pdf(za)
            pb = _norm_pdf(zb)
            Z = max(1e-15, _norm_cdf(zb) - _norm_cdf(za))
            lam = (pa - pb) / Z
            var_c = max(1e-4, 1.0 + (za * pa - zb * pb) / Z - lam * lam)
            dv = min(0.99, max(0.0, 1.0 - var_c))

        self.x_fv += (cov0 / std_tot) * lam
        self.x_m += (cov1 / std_tot) * lam
        self.P00 = max(1e-4, self.P00 - dv * cov0 * cov0 / S_tot)
        self.P01 -= dv * cov0 * cov1 / S_tot
        self.P11 = max(1e-4, self.P11 - dv * cov1 * cov1 / S_tot)

        # Clamp x_fv to price range
        pmin, pmax = float(api.price_min), float(api.price_max)
        if self.x_fv < pmin:
            self.x_fv = pmin
        elif self.x_fv > pmax:
            self.x_fv = pmax

    def on_step(self, api):
        if not self.initialized:
            self._init_from_api(api)

        self._kf_step(api)

        pos = int(api.position)
        cash = int(api.cash)
        pmin = int(api.price_min)
        pmax = int(api.price_max)
        qmax = int(api.qty_max)
        max_resting = int(api.max_resting)
        max_ops = int(api.max_ops)
        max_agg = int(api.max_aggressive_lots)

        fv = self.x_fv
        xm = self.x_m
        unc = math.sqrt(self.P00)

        # Equity and bust-cushion risk scaling
        equity = cash + pos * fv
        base_cushion = float(api.initial_cash - api.bust_level)
        cushion = max(5000.0, equity - float(api.bust_level))
        risk_mult = base_cushion / cushion  # >= 1 when losing, < 1 when winning
        risk_mult = min(5.0, max(0.5, risk_mult))

        max_pos = max(20, int(min(220, cushion / 375.0)))

        # Reservation price with inventory skew
        inv_k = 0.045 * risk_mult
        r = fv - inv_k * pos

        # Asymmetric mood shading: demand extra edge on the side NPCs are chasing
        ask_center = r + 0.35 * max(0.0, xm)
        bid_center = r + 0.35 * min(0.0, xm)

        other = api.book(exclude_mine=True)
        ob_px = other.bid_px.tolist()
        ob_lt = other.bid_lots.tolist()
        oa_px = other.ask_px.tolist()
        oa_lt = other.ask_lots.tolist()

        ops = []
        agg_used = 0

        # 1. Aggressive sniping of clearly mispriced quotes
        snipe_edge = max(3.5, 0.9 * unc + 1.5 * risk_mult)
        rem_buy_cap = max(0, max_pos - pos)
        if oa_px and rem_buy_cap > 0 and api.step > 50:
            buy_limit = int(math.floor(r - snipe_edge))
            for px, lt in zip(oa_px, oa_lt):
                if px > buy_limit or agg_used >= max_agg or rem_buy_cap <= 0:
                    break
                take = min(int(lt), qmax, max_agg - agg_used, rem_buy_cap)
                if take >= 1:
                    ops.append(api.buy_ioc(int(px), int(take)))
                    agg_used += take
                    rem_buy_cap -= take
                    pos += take

        rem_sell_cap = max(0, pos + max_pos)
        if ob_px and rem_sell_cap > 0 and api.step > 50 and agg_used == 0:
            sell_limit = int(math.ceil(r + snipe_edge))
            for px, lt in zip(ob_px, ob_lt):
                if px < sell_limit or agg_used >= max_agg or rem_sell_cap <= 0:
                    break
                take = min(int(lt), qmax, max_agg - agg_used, rem_sell_cap)
                if take >= 1:
                    ops.append(api.sell_ioc(int(px), int(take)))
                    agg_used += take
                    rem_sell_cap -= take
                    pos -= take

        # Recompute reservation price after projected snipe fills
        r = fv - inv_k * pos
        ask_center = r + 0.35 * max(0.0, xm)
        bid_center = r + 0.35 * min(0.0, xm)

        # 2. Passive market making ladder
        min_edge = max(2.0, 1.5 + 0.25 * unc)
        best_ask_q = int(math.ceil(ask_center + min_edge))
        best_bid_q = int(math.floor(bid_center - min_edge))

        # Competitive pricing: improve or sit near best other quote if profitable
        if oa_px:
            other_best_ask = int(oa_px[0])
            if other_best_ask > best_ask_q:
                best_ask_q = min(other_best_ask - 1, int(math.ceil(ask_center + 8.0)))
            elif other_best_ask == best_ask_q and int(oa_lt[0]) >= 30:
                if other_best_ask - 1 >= ask_center + 2.0:
                    best_ask_q = other_best_ask - 1

        if ob_px:
            other_best_bid = int(ob_px[0])
            if other_best_bid < best_bid_q:
                best_bid_q = max(other_best_bid + 1, int(math.floor(bid_center - 8.0)))
            elif other_best_bid == best_bid_q and int(ob_lt[0]) >= 30:
                if other_best_bid + 1 <= bid_center - 2.0:
                    best_bid_q = other_best_bid + 1

        # Ensure passive quotes do not cross other_book or each other
        if oa_px:
            best_bid_q = min(best_bid_q, int(oa_px[0]) - 1)
        if ob_px:
            best_ask_q = max(best_ask_q, int(ob_px[0]) + 1)
        if best_bid_q >= best_ask_q:
            mid_q = (best_bid_q + best_ask_q) // 2
            best_bid_q = mid_q
            best_ask_q = mid_q + 1

        # Build ladder
        offsets_qty = [(0, 15), (3, 15), (7, 20), (13, 25), (22, 30)]
        want = {}
        if pos < max_pos:
            scale_b = min(1.0, (max_pos - pos) / 40.0)
            for off, base_q in offsets_qty:
                px = best_bid_q - off
                if pmin <= px <= pmax:
                    q = max(1, min(qmax, int(round(base_q * scale_b))))
                    want[(api.BUY, px)] = q

        if pos > -max_pos:
            scale_s = min(1.0, (pos + max_pos) / 40.0)
            for off, base_q in offsets_qty:
                px = best_ask_q + off
                if pmin <= px <= pmax:
                    q = max(1, min(qmax, int(round(base_q * scale_s))))
                    want[(api.SELL, px)] = q

        # 3. Reconcile resting orders (preserve queue via amend)
        mine = api.my_orders()
        have_orders = {}  # key -> list of (oid, remaining)
        to_cancel = []
        n_resting = len(mine.order_id)

        for oid, side, price, left in zip(
            mine.order_id.tolist(),
            mine.side.tolist(),
            mine.price.tolist(),
            mine.remaining.tolist(),
        ):
            key = (int(side), int(price))
            if key in want:
                have_orders.setdefault(key, []).append((int(oid), int(left)))
            else:
                to_cancel.append(int(oid))

        for oid in to_cancel:
            if len(ops) >= max_ops:
                break
            ops.append(api.cancel(oid))
            n_resting -= 1

        # Amend down or add missing
        for (side, price), target_q in want.items():
            if len(ops) >= max_ops:
                break
            lst = have_orders.get((side, price))
            if lst:
                cur_total = sum(l for _, l in lst)
                if cur_total > target_q:
                    excess = cur_total - target_q
                    # Cancel/amend from the back of the queue (most recently placed)
                    for oid, left in reversed(lst):
                        if excess <= 0 or len(ops) >= max_ops:
                            break
                        if left <= excess:
                            ops.append(api.cancel(oid))
                            excess -= left
                            n_resting -= 1
                        else:
                            ops.append(api.amend(oid, left - excess))
                            excess = 0
                elif cur_total < target_q and n_resting < max_resting:
                    missing = min(qmax, target_q - cur_total)
                    ops.append(api.buy(price, missing) if side == api.BUY else api.sell(price, missing))
                    n_resting += 1
            else:
                if n_resting < max_resting:
                    ops.append(api.buy(price, target_q) if side == api.BUY else api.sell(price, target_q))
                    n_resting += 1

        return ops
