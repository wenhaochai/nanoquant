"""Bot v05: Fast Pure-NPC 2D Probit Kalman Filter + Dense FIFO Ladder + CRRA-Optimal Flow-Adaptive MM + Sharp IOC."""
from __future__ import annotations

import math

_erfc = math.erfc
_exp = math.exp
_sqrt = math.sqrt
_log = math.log
_ceil = math.ceil
_floor = math.floor
_INV_SQRT2 = 1.0 / _sqrt(2.0)
_INV_SQRT2PI = 1.0 / _sqrt(2.0 * math.pi)

# Scaled front-loaded dense near-touch ladder (contiguous ticks preserve FIFO priority)
# + grid-aligned deep levels (multiples of 4/8 eliminate deep-book churn).
_NEAR_LOTS = (19, 19, 21, 23, 25, 27, 29)
_DEEP_LOTS = (34, 42, 49, 57, 66, 76)


class Bot:
    def __init__(self) -> None:
        self.initialized = False
        self.fv_pure = 1000.0
        self.beta = 0.0
        self.p00 = 1.0
        self.p01 = 0.0
        self.p11 = 175.0
        self.s_hat = 32.0
        self.log_s = _log(32.0)
        self.qbar = 10.0

        self.sig2 = 0.90
        self.D = 447.0
        self.rho = 1.0 - 2.0 / self.D
        self.b2 = 175.0
        self.q_beta = self.b2 * (1.0 - self.rho * self.rho)

        self.log_s_lo = _log(20.0)
        self.log_s_hi = _log(50.0)
        self.q_lo = 5.0
        self.q_hi = 20.0

        self.p_min = 0
        self.p_max = 2000
        self.qty_max = 100
        self.max_rest = 100
        self.max_ops = 200
        self.agg_cap = 100
        self.npc_max_lots = 100
        self.bust = 25000.0
        self.gamma = 3.0
        self.T = 30000

        self.quote_anchor_bid = None
        self.quote_anchor_ask = None

    def _init_from_api(self, api) -> None:
        self.fv_pure = float(api.fv0)

        s_lo, s_hi = api.sigma_range
        # Fast-tracking 2D Kalman: higher FV process variance and tighter mood prior
        # minimize lag on high-sigma days while filtering persistent NPC mood.
        self.sig2 = s_lo * s_hi * 1.80

        b_lo, b_hi = api.b_range
        b2_prior = (b_hi * b_hi - b_lo * b_lo) / (2.0 * _log(b_hi / b_lo))
        self.b2 = b2_prior * 0.50

        d_lo, d_hi = api.D_range
        self.D = _sqrt(d_lo * d_hi)
        self.rho = 1.0 - 2.0 / self.D
        self.q_beta = self.b2 * (1.0 - self.rho * self.rho)
        self.p11 = self.b2

        sr_lo, sr_hi = api.s_range
        self.log_s_lo = _log(sr_lo)
        self.log_s_hi = _log(sr_hi)
        self.s_hat = _sqrt(sr_lo * sr_hi)
        self.log_s = _log(self.s_hat)

        self.q_lo, self.q_hi = api.qbar_range
        self.qbar = _sqrt(self.q_lo * self.q_hi)

        self.p_min = int(api.price_min)
        self.p_max = int(api.price_max)
        self.qty_max = int(api.qty_max)
        self.max_rest = int(api.max_resting)
        self.max_ops = int(api.max_ops)
        self.agg_cap = int(api.max_aggressive_lots)
        self.npc_max_lots = int(api.npc_max_lots)
        self.bust = float(api.bust_level)
        self.gamma = float(api.crra_gamma)
        self.T = int(api.T)
        self.initialized = True

    def _extract_npc_obs(self, api, cur_bid, cur_ask):
        tr = api.new_trades()
        n = len(tr.step)
        if n == 0:
            return 0, 0, 0, False, 0

        my_tr = api.new_my_trades()
        my_agg_qty = 0
        my_agg_side = 0
        my_agg_last_px = -1
        for i in range(len(my_tr.step)):
            if my_tr.aggressive[i]:
                my_agg_qty += int(my_tr.qty[i])
                my_agg_side = int(my_tr.side[i])
                my_agg_last_px = int(my_tr.price[i])

        sides = tr.side
        prices = tr.price
        qtys = tr.qty

        s_last = int(sides[n - 1])
        p_end = int(prices[n - 1])
        p_start = p_end
        q_run = int(qtys[n - 1])
        idx = n - 2
        max_lots = self.npc_max_lots

        while idx >= 0:
            if int(sides[idx]) != s_last:
                break
            p_i = int(prices[idx])
            if (s_last == 1 and p_i > p_start) or (s_last == -1 and p_i < p_start):
                break
            q_i = int(qtys[idx])
            if q_run + q_i > max_lots:
                break
            q_run += q_i
            p_start = p_i
            idx -= 1

        if (
            my_agg_qty > 0
            and s_last == my_agg_side
            and q_run == my_agg_qty
            and p_end == my_agg_last_px
        ):
            return 0, 0, 0, False, 0

        if s_last == 1:
            wiped = (cur_ask is None) or (p_end < cur_ask)
        else:
            wiped = (cur_bid is None) or (p_end > cur_bid)

        if not wiped and q_run < max_lots and not (my_agg_qty > 0 and s_last == my_agg_side):
            q_obs = q_run - 0.5 if q_run > 1 else 1.0
            self.qbar = min(self.q_hi, max(self.q_lo, 0.992 * self.qbar + 0.008 * q_obs))

        return s_last, p_start, p_end, wiped, q_run

    def _update_filter(self, step, obs_side, p_start, p_end, wiped, q_run, cur_bid, cur_ask) -> None:
        rho = self.rho
        self.beta *= rho
        self.p00 += self.sig2
        self.p01 *= rho
        self.p11 = rho * rho * self.p11 + self.q_beta

        if step <= 1 or (cur_bid is None and cur_ask is None):
            return

        beta = self.beta
        p00 = self.p00
        p01 = self.p01
        p11 = self.p11
        s_hat = self.s_hat

        var_noise = s_hat * s_hat + beta * beta + 0.5 * p11
        var_v = p00 + 2.0 * p01 + p11 + var_noise
        inv_sd = 1.0 / _sqrt(var_v)
        sd = var_v * inv_sd
        c_hat = self.fv_pure + beta
        cov0 = p00 + p01
        cov1 = p01 + p11

        # Exact pre-NPC best bid/ask for online s_hat calibration
        pre_bid = p_start if obs_side == -1 else cur_bid
        pre_ask = p_start if obs_side == 1 else cur_ask
        if pre_bid is not None and pre_ask is not None and pre_bid < pre_ask:
            zb0 = (pre_bid - c_hat) * inv_sd
            za0 = (pre_ask - c_hat) * inv_sd
            p_nt = max(1e-6, min(0.95, 0.5 * (_erfc(-za0 * _INV_SQRT2) - _erfc(-zb0 * _INV_SQRT2))))
            grad = (p_nt - (1.0 if obs_side == 0 else 0.0)) / max(0.1, 1.0 - p_nt)
            if grad > 2.0:
                grad = 2.0
            elif grad < -2.0:
                grad = -2.0
            self.log_s = min(self.log_s_hi, max(self.log_s_lo, self.log_s + 0.0008 * grad))
            self.s_hat = _exp(self.log_s)

        lam = 0.0
        kappa = 0.0
        valid = False
        max_lots = self.npc_max_lots

        if obs_side == 1:
            if wiped and cur_ask is not None and cur_ask > p_end and q_run < max_lots:
                z1 = (p_end - c_hat) * inv_sd
                z2 = (cur_ask - c_hat) * inv_sd
                c1 = 0.5 * _erfc(-z1 * _INV_SQRT2)
                c2 = 0.5 * _erfc(-z2 * _INV_SQRT2)
                p_int = max(1e-12, c2 - c1)
                p_tail = max(1e-12, 1.0 - c1)
                w_sz = 1.0 - _exp(-1.0 / self.qbar)
                w_px = 1.0 - w_sz
                denom = w_px * p_int + w_sz * p_tail
                f1 = 0.0 if abs(z1) > 8.0 else _exp(-0.5 * z1 * z1) * _INV_SQRT2PI
                f2 = 0.0 if abs(z2) > 8.0 else _exp(-0.5 * z2 * z2) * _INV_SQRT2PI
                m_int = (f1 - f2) / p_int
                m_tail = f1 / p_tail
                a_int = (w_px * p_int) / denom
                lam = a_int * m_int + (1.0 - a_int) * m_tail
                k_int = max(0.0, (z2 * f2 - z1 * f1) / p_int + m_int * m_int)
                k_tail = max(0.0, m_tail * (m_tail - z1))
                kappa = (a_int * k_int + (1.0 - a_int) * k_tail) / var_v
            else:
                z = (p_end - c_hat) * inv_sd
                pt = max(1e-12, 0.5 * _erfc(z * _INV_SQRT2))
                f = 0.0 if abs(z) > 8.0 else _exp(-0.5 * z * z) * _INV_SQRT2PI
                lam = f / pt
                kappa = max(0.0, lam * (lam - z)) / var_v
            valid = True
        elif obs_side == -1:
            if wiped and cur_bid is not None and cur_bid < p_end and q_run < max_lots:
                z1 = (cur_bid - c_hat) * inv_sd
                z2 = (p_end - c_hat) * inv_sd
                c1 = 0.5 * _erfc(-z1 * _INV_SQRT2)
                c2 = 0.5 * _erfc(-z2 * _INV_SQRT2)
                p_int = max(1e-12, c2 - c1)
                p_tail = max(1e-12, c2)
                w_sz = 1.0 - _exp(-1.0 / self.qbar)
                w_px = 1.0 - w_sz
                denom = w_px * p_int + w_sz * p_tail
                f1 = 0.0 if abs(z1) > 8.0 else _exp(-0.5 * z1 * z1) * _INV_SQRT2PI
                f2 = 0.0 if abs(z2) > 8.0 else _exp(-0.5 * z2 * z2) * _INV_SQRT2PI
                m_int = (f1 - f2) / p_int
                m_tail = -f2 / p_tail
                a_int = (w_px * p_int) / denom
                lam = a_int * m_int + (1.0 - a_int) * m_tail
                k_int = max(0.0, (z2 * f2 - z1 * f1) / p_int + m_int * m_int)
                k_tail = max(0.0, (-m_tail) * (-m_tail + z2))
                kappa = (a_int * k_int + (1.0 - a_int) * k_tail) / var_v
            else:
                z = (p_end - c_hat) * inv_sd
                pt = max(1e-12, 0.5 * _erfc(-z * _INV_SQRT2))
                f = 0.0 if abs(z) > 8.0 else _exp(-0.5 * z * z) * _INV_SQRT2PI
                lam = -f / pt
                kappa = max(0.0, (-lam) * (-lam + z)) / var_v
            valid = True
        elif cur_bid is not None and cur_ask is not None and cur_bid < cur_ask:
            zb = (cur_bid - c_hat) * inv_sd
            za = (cur_ask - c_hat) * inv_sd
            dp = max(1e-12, 0.5 * (_erfc(-za * _INV_SQRT2) - _erfc(-zb * _INV_SQRT2)))
            fa = 0.0 if abs(za) > 8.0 else _exp(-0.5 * za * za) * _INV_SQRT2PI
            fb = 0.0 if abs(zb) > 8.0 else _exp(-0.5 * zb * zb) * _INV_SQRT2PI
            lam = (fb - fa) / dp
            kappa = max(0.0, (za * fa - zb * fb) / dp + lam * lam) / var_v
            valid = True

        if valid:
            if lam > 3.2:
                lam = 3.2
            elif lam < -3.2:
                lam = -3.2
            dv = sd * lam
            inv_var = 1.0 / var_v
            self.fv_pure = min(float(self.p_max), max(float(self.p_min), self.fv_pure + (cov0 * inv_var) * dv))
            self.beta = min(120.0, max(-120.0, beta + (cov1 * inv_var) * dv))
            kappa = min(kappa, 0.85 * inv_var)
            self.p00 = max(1.0, p00 - kappa * cov0 * cov0)
            self.p01 = p01 - kappa * cov0 * cov1
            self.p11 = max(4.0, p11 - kappa * cov1 * cov1)

    def on_step(self, api) -> list:
        if not self.initialized:
            self._init_from_api(api)

        cur_bid = api.best_bid
        cur_ask = api.best_ask
        step = int(api.step)

        obs_side, p_start, p_end, wiped, q_run = self._extract_npc_obs(api, cur_bid, cur_ask)
        self._update_filter(step, obs_side, p_start, p_end, wiped, q_run, cur_bid, cur_ask)

        fv = self.fv_pure
        p00 = self.p00
        sigma_fv = _sqrt(p00)
        beta = self.beta

        oth = api.book(k=12, exclude_mine=True)
        oth_bid = int(oth.bid_px[0]) if len(oth.bid_px) > 0 else None
        oth_ask = int(oth.ask_px[0]) if len(oth.ask_px) > 0 else None
        oth_bid_lots = int(oth.bid_lots[0]) if len(oth.bid_lots) > 0 else 0
        oth_ask_lots = int(oth.ask_lots[0]) if len(oth.ask_lots) > 0 else 0

        pos = int(api.position)
        cash = int(api.cash)
        rem_steps = max(1, self.T - step)

        # CRRA wealth-adaptive & flow-adaptive Almgren-Chriss reservation price
        # with smooth drawdown guard below 85k equity for zero-bust tail safety.
        eq = cash + pos * fv
        cushion = max(2000.0, eq - self.bust)
        dd_guard = 1.0 if eq >= 85000.0 else (1.0 + 1.5 * (85000.0 - eq) / 60000.0)
        lam_risk = (self.gamma / max(15000.0, eq) + 1.5 / cushion) * dd_guard

        flow_risk = (10.0 / self.qbar) ** 0.60
        flow_size = (self.qbar / 10.0) ** 0.65

        tau_eff = min(float(rem_steps), 290.0 * flow_risk)
        k_lin = lam_risk * (p00 + self.sig2 * tau_eff)
        k_quad = 0.38 * lam_risk * (self.sig2 / 0.55) * flow_risk
        res_px = fv - (k_lin + k_quad * abs(pos)) * pos

        safe_cush = max(0.0, eq - self.bust - 5000.0)
        flow_pos_mult = flow_size ** 0.5
        q_soft = min(720, max(35, int((safe_cush / (145.0 * dd_guard)) * flow_pos_mult)))
        max_pos = min(900, max(45, int((safe_cush / (110.0 * dd_guard)) * flow_pos_mult)))

        ops = []
        qty_max = self.qty_max
        p_min = self.p_min
        p_max = self.p_max
        max_ops = self.max_ops

        # 1. Disciplined selective aggressive IOC
        agg_used = 0
        agg_cap = self.agg_cap
        thresh_open = max(10.0, 1.20 * sigma_fv)
        thresh_close = max(4.0, 0.50 * sigma_fv)
        k_eff_slope = max(0.015, k_lin + 2.0 * k_quad * abs(pos))
        open_pos_lim = int(0.75 * q_soft)

        if oth_bid is not None and pos > -max_pos:
            reducing = pos > 0
            sell_thresh = thresh_close if reducing else thresh_open
            if oth_bid >= res_px + sell_thresh:
                edge = oth_bid - (res_px + 0.5 * sell_thresh)
                desired = int(edge / k_eff_slope)
                if reducing:
                    desired = min(desired, pos + 25, agg_cap)
                else:
                    room = open_pos_lim + pos
                    desired = 0 if room <= 0 else min(desired, 80, room)
                if desired > 0:
                    lim_px = max(p_min, int(_ceil(res_px + sell_thresh)))
                    avail = 0
                    for px_i, lt_i in zip(oth.bid_px, oth.bid_lots):
                        if int(px_i) >= lim_px:
                            avail += int(lt_i)
                        else:
                            break
                    take = min(desired, avail, qty_max, agg_cap - agg_used)
                    if take > 0:
                        ops.append(api.sell_ioc(lim_px, take))
                        agg_used += take
                        pos -= take
                        res_px = fv - (k_lin + k_quad * abs(pos)) * pos

        if oth_ask is not None and pos < max_pos and agg_used < agg_cap:
            reducing = pos < 0
            buy_thresh = thresh_close if reducing else thresh_open
            if oth_ask <= res_px - buy_thresh:
                edge = (res_px - 0.5 * buy_thresh) - oth_ask
                desired = int(edge / k_eff_slope)
                if reducing:
                    desired = min(desired, -pos + 25, agg_cap - agg_used)
                else:
                    room = open_pos_lim - pos
                    desired = 0 if room <= 0 else min(desired, 80, room)
                if desired > 0:
                    lim_px = min(p_max, int(_floor(res_px - buy_thresh)))
                    avail = 0
                    for px_i, lt_i in zip(oth.ask_px, oth.ask_lots):
                        if int(px_i) <= lim_px:
                            avail += int(lt_i)
                        else:
                            break
                    take = min(desired, avail, qty_max, agg_cap - agg_used)
                    if take > 0:
                        ops.append(api.buy_ioc(lim_px, take))
                        agg_used += take
                        pos += take
                        res_px = fv - (k_lin + k_quad * abs(pos)) * pos

        # 2. Optimal-spread passive touch + mild mood skew + smooth inventory widening
        as_edge = 0.35 * p00 / _sqrt(self.s_hat * self.s_hat + p00)
        base_half = max(1.0, as_edge)
        inv_frac = pos / float(q_soft)
        b_pos = beta if beta > 0.0 else 0.0
        b_neg = -beta if beta < 0.0 else 0.0

        bid_half = base_half + 0.08 * b_neg + (1.2 * inv_frac if inv_frac > 0.0 else 0.0)
        ask_half = base_half + 0.08 * b_pos + (-1.2 * inv_frac if inv_frac < 0.0 else 0.0)
        if pos > 0:
            ask_half -= min(2.0, 1.2 * inv_frac)
        elif pos < 0:
            bid_half -= min(2.0, -1.2 * inv_frac)
        bid_half = max(1.0, bid_half)
        ask_half = max(1.0, ask_half)

        raw_b = res_px - bid_half
        raw_a = res_px + ask_half
        if self.quote_anchor_bid is None or abs(raw_b - self.quote_anchor_bid) >= 1.0:
            self.quote_anchor_bid = round(raw_b)
        if self.quote_anchor_ask is None or abs(raw_a - self.quote_anchor_ask) >= 1.0:
            self.quote_anchor_ask = round(raw_a)
        b0 = int(self.quote_anchor_bid)
        a0 = int(self.quote_anchor_ask)

        if oth_ask is not None and b0 >= oth_ask:
            b0 = oth_ask - 1
        if oth_bid is not None and a0 <= oth_bid:
            a0 = oth_bid + 1
        if b0 >= a0:
            mid_int = int(round(res_px))
            b0 = min(b0, mid_int - 1)
            a0 = max(a0, mid_int + 1)

        if oth_bid is not None:
            if oth_bid + 2 < b0 and (res_px - (oth_bid + 1)) >= bid_half:
                b0 = oth_bid + 1
            elif oth_bid == b0 and oth_bid_lots >= 18 and (oth_ask is None or b0 + 1 < oth_ask):
                if (res_px - (b0 + 1)) >= bid_half:
                    b0 += 1
        if oth_ask is not None:
            if oth_ask - 2 > a0 and ((oth_ask - 1) - res_px) >= ask_half:
                a0 = oth_ask - 1
            elif oth_ask == a0 and oth_ask_lots >= 18 and (oth_bid is None or a0 - 1 > oth_bid):
                if ((a0 - 1) - res_px) >= ask_half:
                    a0 -= 1

        # 3. Dense FIFO near-touch + grid-aligned deep ladder with CRRA wealth compounding
        scale_w = max(0.25, min(6.0, (eq - self.bust) / 75000.0)) * flow_size
        bt_raw = max(0.0, min(1.30, 1.0 - inv_frac))
        st_raw = max(0.0, min(1.30, 1.0 + inv_frac))
        buy_throttle = bt_raw ** 0.65 if bt_raw > 0.0 else 0.0
        sell_throttle = st_raw ** 0.65 if st_raw > 0.0 else 0.0

        BUY = api.BUY
        SELL = api.SELL
        want = {}

        buy_room = max_pos - pos
        if buy_room > 0 and buy_throttle > 0.05:
            cum = 0
            bw = scale_w * buy_throttle
            for off, bl in enumerate(_NEAR_LOTS):
                px = b0 - off
                if px < p_min:
                    break
                if oth_ask is not None and px >= oth_ask:
                    continue
                sz = max(1, min(qty_max, int(bl * bw + 0.5), buy_room - cum))
                if sz <= 0:
                    break
                want[(BUY, px)] = sz
                cum += sz
                if cum >= buy_room:
                    break
            if cum < buy_room:
                p_start_g = ((b0 - 8) // 4) * 4
                for k_g, bl in enumerate(_DEEP_LOTS):
                    px = p_start_g - k_g * (4 if k_g < 3 else 8)
                    if px < p_min:
                        break
                    if (BUY, px) in want:
                        continue
                    if oth_ask is not None and px >= oth_ask:
                        continue
                    sz = max(1, min(qty_max, int(bl * bw + 0.5), buy_room - cum))
                    if sz <= 0:
                        break
                    want[(BUY, px)] = sz
                    cum += sz
                    if cum >= buy_room:
                        break

        sell_room = max_pos + pos
        if sell_room > 0 and sell_throttle > 0.05:
            cum = 0
            sw = scale_w * sell_throttle
            for off, bl in enumerate(_NEAR_LOTS):
                px = a0 + off
                if px > p_max:
                    break
                if oth_bid is not None and px <= oth_bid:
                    continue
                sz = max(1, min(qty_max, int(bl * sw + 0.5), sell_room - cum))
                if sz <= 0:
                    break
                want[(SELL, px)] = sz
                cum += sz
                if cum >= sell_room:
                    break
            if cum < sell_room:
                p_start_g = ((a0 + 11) // 4) * 4
                for k_g, bl in enumerate(_DEEP_LOTS):
                    px = p_start_g + k_g * (4 if k_g < 3 else 8)
                    if px > p_max:
                        break
                    if (SELL, px) in want:
                        continue
                    if oth_bid is not None and px <= oth_bid:
                        continue
                    sz = max(1, min(qty_max, int(bl * sw + 0.5), sell_room - cum))
                    if sz <= 0:
                        break
                    want[(SELL, px)] = sz
                    cum += sz
                    if cum >= sell_room:
                        break

        # 4. Queue-preserving order reconciliation
        mine = api.my_orders()
        have = {}
        orders_at = {}
        n_kept = 0
        for i in range(len(mine.order_id)):
            oid = int(mine.order_id[i])
            side = int(mine.side[i])
            px = int(mine.price[i])
            rem = int(mine.remaining[i])
            key = (side, px)
            if key in want:
                have[key] = have.get(key, 0) + rem
                orders_at.setdefault(key, []).append((oid, rem))
                n_kept += 1
            elif len(ops) < max_ops:
                ops.append(api.cancel(oid))

        for key, target in want.items():
            cur = have.get(key, 0)
            if cur > target + 2:
                excess = cur - target
                for oid, rem in reversed(orders_at[key]):
                    if excess <= 0 or len(ops) >= max_ops:
                        break
                    if excess >= rem:
                        ops.append(api.cancel(oid))
                        excess -= rem
                        n_kept -= 1
                    else:
                        ops.append(api.amend(oid, rem - excess))
                        excess = 0

        for (side, px), target in want.items():
            if len(ops) >= max_ops or n_kept >= self.max_rest:
                break
            cur = have.get((side, px), 0)
            missing = target - cur
            if cur > 0 and missing < max(3, target // 3):
                continue
            if missing > 0:
                if side == BUY:
                    ops.append(api.buy(px, min(missing, qty_max)))
                else:
                    ops.append(api.sell(px, min(missing, qty_max)))
                n_kept += 1

        return ops
