"""v03: Exact 1-Tick Front Monopoly Optimizer + High-qbar Shared Front Sizing + Zero-Copy ExGaussian Filter."""

import math

SQRT2 = math.sqrt(2.0)
INV_SQRT2 = 1.0 / SQRT2
LOG_2PI_HALF = 0.5 * math.log(2.0 * math.pi)


def _norm_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z * INV_SQRT2)


def _log_norm_cdf(z: float) -> float:
    if z > -5.0:
        c = 0.5 * math.erfc(-z * INV_SQRT2)
        return math.log(c if c > 1e-300 else 1e-300)
    z2 = z * z
    return -0.5 * z2 - math.log(-z) - LOG_2PI_HALF - 1.0 / z2 + 3.0 / (z2 * z2)


def _exgauss_cdf(x: float, f: float, mu: float, s: float) -> float:
    """Exact CDF of V = f + s*Z + mu*H, Z ~ N(0,1), H ~ Exp(1)."""
    dx = x - f
    invs = 1.0 / s
    if -0.4 <= mu <= 0.4:
        return _norm_cdf((dx - mu) * invs)
    if mu > 0.0:
        z = dx * invs
        u = s / mu
        phi_z = _norm_cdf(z)
        arg = -dx / mu + 0.5 * u * u + _log_norm_cdf(z - u)
        if arg >= 50.0:
            return 0.0
        val = phi_z - math.exp(arg)
        return 0.0 if val < 0.0 else (1.0 if val > 1.0 else val)
    amu = -mu
    nd = -dx
    z = nd * invs
    u = s / amu
    phi_z = _norm_cdf(z)
    arg = -nd / amu + 0.5 * u * u + _log_norm_cdf(z - u)
    if arg >= 50.0:
        return 1.0
    val = 1.0 - (phi_z - math.exp(arg))
    return 0.0 if val < 0.0 else (1.0 if val > 1.0 else val)


def _exgauss_log_prob(L, U, f: float, mu: float, s: float) -> float:
    if L is None and U is None:
        return 0.0
    if L is None:
        p = _exgauss_cdf(U, f, mu, s)
        if p > 1e-12:
            return math.log(p)
        if mu >= -0.4:
            return _log_norm_cdf((U - f - (mu if mu > 0.0 else 0.0)) / s)
        amu = -mu
        u = s / amu
        val = (U - f) / amu + 0.5 * u * u
        return val if val < -1e-9 else -1e-9
    if U is None:
        return _exgauss_log_prob(None, -L, -f, -mu, s)
    if U - L < 1e-2:
        mid = 0.5 * (L + U)
        p = _exgauss_cdf(mid + 0.25, f, mu, s) - _exgauss_cdf(mid - 0.25, f, mu, s)
    else:
        if L > f + mu:
            p = _exgauss_cdf(-L, -f, -mu, s) - _exgauss_cdf(-U, -f, -mu, s)
        else:
            p = _exgauss_cdf(U, f, mu, s) - _exgauss_cdf(L, f, mu, s)
    if p > 1e-14:
        return math.log(p)
    mid = 0.5 * (L + U)
    if mid > f + mu:
        return _exgauss_log_prob(L, None, f, mu, s)
    return _exgauss_log_prob(None, U, f, mu, s)


class Bot:
    def __init__(self, **args):
        self.initialized = False
        self.f = 1000.0
        self.mu = 0.0
        self.p00 = 1.0
        self.p01 = 0.0
        self.p11 = 320.0

        self.rho = 1.0 - 2.0 / 450.0
        self.sigma_est = 0.72
        self.qf = self.sigma_est * self.sigma_est
        self.qmu = (1.0 - self.rho * self.rho) * 340.0
        self.s_est = 31.6
        self.qbar_est = 10.0
        self.qbar_n = 3.0

    def _init_from_api(self, api):
        self.f = float(api.fv0)
        s_lo, s_hi = api.s_range
        self.s_est = math.sqrt(s_lo * s_hi)
        b_lo, b_hi = api.b_range
        b_mid = math.sqrt(b_lo * b_hi)
        d_lo, d_hi = api.D_range
        d_mid = math.sqrt(d_lo * d_hi)
        self.rho = 1.0 - 2.0 / d_mid
        sig_lo, sig_hi = api.sigma_range
        self.sigma_est = math.sqrt(sig_lo * sig_hi)
        self.qf = self.sigma_est * self.sigma_est
        self.p11 = b_mid * b_mid
        self.qmu = (1.0 - self.rho * self.rho) * (b_mid * b_mid)
        q_lo, q_hi = api.qbar_range
        self.qbar_est = math.sqrt(q_lo * q_hi)
        self.initialized = True

    def _score_hess(self, L, U, f: float, mu: float, s_eff: float):
        eps = 0.5
        l0 = _exgauss_log_prob(L, U, f, mu, s_eff)
        l_fp = _exgauss_log_prob(L, U, f + eps, mu, s_eff)
        l_fm = _exgauss_log_prob(L, U, f - eps, mu, s_eff)
        l_mp = _exgauss_log_prob(L, U, f, mu + eps, s_eff)
        l_mm = _exgauss_log_prob(L, U, f, mu - eps, s_eff)
        gf = l_fp - l_fm
        gm = l_mp - l_mm
        inv_var_cap = 2.0 / (s_eff * s_eff)
        iff = -4.0 * (l_fp - 2.0 * l0 + l_fm)
        imm = -4.0 * (l_mp - 2.0 * l0 + l_mm)
        iff = 1e-7 if iff < 1e-7 else (inv_var_cap if iff > inv_var_cap else iff)
        imm = 1e-7 if imm < 1e-7 else (inv_var_cap if imm > inv_var_cap else imm)
        ifm = 0.72 * math.sqrt(iff * imm)
        l_sp = _exgauss_log_prob(L, U, f, mu, s_eff + 1.0)
        l_sm = _exgauss_log_prob(L, U, f, mu, s_eff - 1.0 if s_eff > 6.0 else 5.0)
        gs = 0.5 * (l_sp - l_sm)
        return gf, gm, iff, ifm, imm, gs

    def _update_filter(self, api):
        f_m = self.f
        mu_m = self.rho * self.mu
        p00_m = self.p00 + self.qf
        p01_m = self.rho * self.p01
        p11_m = self.rho * self.rho * self.p11 + self.qmu

        tr = api.new_trades()
        n_tr = len(tr.step)
        ext_prices = []
        ext_qtys = []
        ext_sides = []
        if n_tr > 0:
            my_tr = api.new_my_trades()
            own_agg = None
            if len(my_tr.step) > 0:
                for p, q, s, agg in zip(my_tr.price, my_tr.qty, my_tr.side, my_tr.aggressive):
                    if agg:
                        if own_agg is None:
                            own_agg = {}
                        key = (int(p), int(q), int(s))
                        own_agg[key] = own_agg.get(key, 0) + 1
            if own_agg is None:
                ext_prices = tr.price.tolist()
                ext_qtys = tr.qty.tolist()
                ext_sides = tr.side.tolist()
            else:
                for p, q, s in zip(tr.price.tolist(), tr.qty.tolist(), tr.side.tolist()):
                    key = (p, q, s)
                    cnt = own_agg.get(key, 0)
                    if cnt > 0:
                        own_agg[key] = cnt - 1
                        continue
                    ext_prices.append(p)
                    ext_qtys.append(q)
                    ext_sides.append(s)

        b_now = api.best_bid
        a_now = api.best_ask
        L = None
        U = None
        last_side = 0

        if not ext_prices:
            if b_now is not None:
                L = float(b_now)
            if a_now is not None:
                U = float(a_now)
        else:
            last_side = ext_sides[-1]
            p_ext = ext_prices[-1]
            q_sweep = 0
            prev_p = p_ext
            npc_cap = int(api.npc_max_lots)
            for idx in range(len(ext_prices) - 1, -1, -1):
                if ext_sides[idx] != last_side:
                    break
                px = ext_prices[idx]
                if last_side == 1 and px > prev_p:
                    break
                if last_side == -1 and px < prev_p:
                    break
                if q_sweep + ext_qtys[idx] > npc_cap:
                    break
                q_sweep += ext_qtys[idx]
                prev_p = px

            q_lo, q_hi = api.qbar_range
            if last_side == 1:
                L = float(p_ext)
                if a_now is not None and a_now == p_ext and q_sweep < npc_cap:
                    self.qbar_n += 1.0
                    obs_q = float(q_sweep) - 0.5
                    if obs_q < 1.0:
                        obs_q = 1.0
                    self.qbar_est += (obs_q - self.qbar_est) / (self.qbar_n if self.qbar_n < 150.0 else 150.0)
                    if self.qbar_est < q_lo:
                        self.qbar_est = q_lo
                    elif self.qbar_est > q_hi:
                        self.qbar_est = q_hi
                    U = None
                elif a_now is not None and a_now > p_ext and q_sweep < npc_cap:
                    U = float(a_now)
            else:
                U = float(p_ext)
                if b_now is not None and b_now == p_ext and q_sweep < npc_cap:
                    self.qbar_n += 1.0
                    obs_q = float(q_sweep) - 0.5
                    if obs_q < 1.0:
                        obs_q = 1.0
                    self.qbar_est += (obs_q - self.qbar_est) / (self.qbar_n if self.qbar_n < 150.0 else 150.0)
                    if self.qbar_est < q_lo:
                        self.qbar_est = q_lo
                    elif self.qbar_est > q_hi:
                        self.qbar_est = q_hi
                    L = None
                elif b_now is not None and b_now < p_ext and q_sweep < npc_cap:
                    L = float(b_now)

        if L is None and U is None:
            self.f, self.mu = f_m, mu_m
            self.p00, self.p01, self.p11 = p00_m, p01_m, p11_m
            return

        state_var = p00_m + 2.0 * p01_m + 0.35 * p11_m
        if state_var < 0.0:
            state_var = 0.0
        s_eff = math.sqrt(self.s_est * self.s_est + state_var)

        if last_side != 0 and L is not None and U is not None:
            p_exact = 1.0 / (self.qbar_est if self.qbar_est > 2.0 else 2.0)
            if p_exact > 0.35:
                p_exact = 0.35
            gf1, gm1, iff1, ifm1, imm1, gs1 = self._score_hess(L, U, f_m, mu_m, s_eff)
            if last_side == 1:
                gf2, gm2, iff2, ifm2, imm2, gs2 = self._score_hess(L, None, f_m, mu_m, s_eff)
            else:
                gf2, gm2, iff2, ifm2, imm2, gs2 = self._score_hess(None, U, f_m, mu_m, s_eff)
            w1 = 1.0 - p_exact
            gf = w1 * gf1 + p_exact * gf2
            gm = w1 * gm1 + p_exact * gm2
            iff = w1 * iff1 + p_exact * iff2
            ifm = w1 * ifm1 + p_exact * ifm2
            imm = w1 * imm1 + p_exact * imm2
            gs = w1 * gs1 + p_exact * gs2
        else:
            gf, gm, iff, ifm, imm, gs = self._score_hess(L, U, f_m, mu_m, s_eff)

        df = p00_m * gf + p01_m * gm
        dmu = p01_m * gf + p11_m * gm
        if df > 30.0:
            df = 30.0
        elif df < -30.0:
            df = -30.0
        if dmu > 30.0:
            dmu = 30.0
        elif dmu < -30.0:
            dmu = -30.0
        self.f = f_m + df
        new_mu = mu_m + dmu
        self.mu = -130.0 if new_mu < -130.0 else (130.0 if new_mu > 130.0 else new_mu)

        hp00 = p00_m * iff + p01_m * ifm
        hp01 = p00_m * ifm + p01_m * imm
        hp10 = p01_m * iff + p11_m * ifm
        hp11 = p01_m * ifm + p11_m * imm

        new_p00 = p00_m - (hp00 * p00_m + hp01 * p01_m)
        new_p01 = p01_m - (hp00 * p01_m + hp01 * p11_m)
        new_p11 = p11_m - (hp10 * p01_m + hp11 * p11_m)

        self.p00 = 0.5 if new_p00 < 0.5 else (2500.0 if new_p00 > 2500.0 else new_p00)
        self.p11 = 2.0 if new_p11 < 2.0 else (1800.0 if new_p11 > 1800.0 else new_p11)
        max_cov = 0.9 * math.sqrt(self.p00 * self.p11)
        self.p01 = -max_cov if new_p01 < -max_cov else (max_cov if new_p01 > max_cov else new_p01)

        s_lo, s_hi = api.s_range
        gs_c = -1.0 if gs < -1.0 else (1.0 if gs > 1.0 else gs)
        ns = self.s_est + 0.12 * (self.s_est / s_eff) * gs_c
        self.s_est = s_lo if ns < s_lo else (s_hi if ns > s_hi else ns)

    def _choose_front_quote(
        self,
        side: int,
        r_t: float,
        delta_min: float,
        p_min: int,
        p_max: int,
        oth_levels: list,
        my_ahead_at_px: dict,
    ) -> tuple[int | None, int, int, int]:
        """Exact 1-tick front quote optimizer with order-count-aware anti-ratchet queue sharing."""
        f = self.f
        mu = self.mu
        s_pred = math.sqrt(self.s_est * self.s_est + (self.p00 if self.p00 < 100.0 else 100.0))
        qbar = self.qbar_est
        share_cap = 3.8 * qbar
        wide_edge_thresh = max(delta_min + 3.0, 0.32 * self.s_est)
        thin_max_avg = max(5.6, 0.48 * qbar)

        if side == 1:  # BUY
            hi = int(math.floor(r_t - delta_min))
            if hi > p_max:
                hi = p_max
            if hi < p_min:
                return None, 0, 0, 0
            lo_bound = int(math.floor(f + mu - 2.2 * s_pred))
            lo = p_min if p_min > lo_bound else lo_bound
            if lo < hi - 80:
                lo = hi - 80
            if lo > hi:
                lo = hi

            cands = set()
            step = (hi - lo) // 22
            if step < 1:
                step = 1
            for p in range(lo, hi + 1, step):
                cands.add(p)
            cands.add(hi)
            for p in my_ahead_at_px:
                if lo <= p <= hi:
                    cands.add(p)
            for op, ol, _oc in oth_levels:
                if lo <= op <= hi:
                    cands.add(op)
                if lo <= op + 1 <= hi:
                    cands.add(op + 1)

            tight_cut = r_t - wide_edge_thresh

            def eval_bid(p: int) -> float:
                edge = r_t - p
                if edge < delta_min - 1e-6:
                    return -1.0
                tight_ahead = 0
                wide_ahead = 0
                if p in my_ahead_at_px:
                    if p > tight_cut:
                        tight_ahead += my_ahead_at_px[p]
                    else:
                        wide_ahead += my_ahead_at_px[p]
                    for op, ol, oc in oth_levels:
                        if op > p:
                            if op > tight_cut or ol > thin_max_avg * oc:
                                tight_ahead += ol
                            else:
                                wide_ahead += ol
                        else:
                            break
                else:
                    for op, ol, oc in oth_levels:
                        if op >= p:
                            if op > tight_cut or ol > thin_max_avg * oc:
                                tight_ahead += ol
                            else:
                                wide_ahead += ol
                        else:
                            break
                disc_wide = wide_ahead - (share_cap if edge >= wide_edge_thresh else 0.4 * qbar)
                if disc_wide < 0.0:
                    disc_wide = 0.0
                eff_ahead = tight_ahead + disc_wide
                return edge * _exgauss_cdf(float(p), f, mu, s_pred) * math.exp(-eff_ahead / qbar)

            best_p = hi
            best_val = -1.0
            for p in cands:
                val = eval_bid(p)
                if val > best_val:
                    best_val = val
                    best_p = p
            for p in (best_p - 2, best_p - 1, best_p + 1, best_p + 2):
                if lo <= p <= hi and p not in cands:
                    val = eval_bid(p)
                    if val > best_val:
                        best_val = val
                        best_p = p

            oth_at_p = 0
            chunky_behind = 0
            thin_near = 0
            for op, ol, oc in oth_levels:
                if op == best_p:
                    oth_at_p = ol
                is_thin = (ol <= thin_max_avg * oc) and (op <= tight_cut)
                if best_p - 10 <= op < best_p and not is_thin:
                    chunky_behind += ol
                if is_thin and best_p - 18 <= op <= best_p + 18:
                    thin_near += ol
            return best_p, oth_at_p, chunky_behind, thin_near

        else:  # SELL
            lo = int(math.ceil(r_t + delta_min))
            if lo < p_min:
                lo = p_min
            if lo > p_max:
                return None, 0, 0, 0
            hi_bound = int(math.ceil(f + mu + 2.2 * s_pred))
            hi = p_max if p_max < hi_bound else hi_bound
            if hi > lo + 80:
                hi = lo + 80
            if hi < lo:
                hi = lo

            cands = set()
            step = (hi - lo) // 22
            if step < 1:
                step = 1
            for p in range(lo, hi + 1, step):
                cands.add(p)
            cands.add(lo)
            for p in my_ahead_at_px:
                if lo <= p <= hi:
                    cands.add(p)
            for op, ol, _oc in oth_levels:
                if lo <= op <= hi:
                    cands.add(op)
                if lo <= op - 1 <= hi:
                    cands.add(op - 1)

            tight_cut = r_t + wide_edge_thresh

            def eval_ask(p: int) -> float:
                edge = p - r_t
                if edge < delta_min - 1e-6:
                    return -1.0
                tight_ahead = 0
                wide_ahead = 0
                if p in my_ahead_at_px:
                    if p < tight_cut:
                        tight_ahead += my_ahead_at_px[p]
                    else:
                        wide_ahead += my_ahead_at_px[p]
                    for op, ol, oc in oth_levels:
                        if op < p:
                            if op < tight_cut or ol > thin_max_avg * oc:
                                tight_ahead += ol
                            else:
                                wide_ahead += ol
                        else:
                            break
                else:
                    for op, ol, oc in oth_levels:
                        if op <= p:
                            if op < tight_cut or ol > thin_max_avg * oc:
                                tight_ahead += ol
                            else:
                                wide_ahead += ol
                        else:
                            break
                disc_wide = wide_ahead - (share_cap if edge >= wide_edge_thresh else 0.4 * qbar)
                if disc_wide < 0.0:
                    disc_wide = 0.0
                eff_ahead = tight_ahead + disc_wide
                return edge * _exgauss_cdf(float(-p), -f, -mu, s_pred) * math.exp(-eff_ahead / qbar)

            best_p = lo
            best_val = -1.0
            for p in cands:
                val = eval_ask(p)
                if val > best_val:
                    best_val = val
                    best_p = p
            for p in (best_p - 2, best_p - 1, best_p + 1, best_p + 2):
                if lo <= p <= hi and p not in cands:
                    val = eval_ask(p)
                    if val > best_val:
                        best_val = val
                        best_p = p

            oth_at_p = 0
            chunky_behind = 0
            thin_near = 0
            for op, ol, oc in oth_levels:
                if op == best_p:
                    oth_at_p = ol
                is_thin = (ol <= thin_max_avg * oc) and (op >= tight_cut)
                if best_p < op <= best_p + 10 and not is_thin:
                    chunky_behind += ol
                if is_thin and best_p - 18 <= op <= best_p + 18:
                    thin_near += ol
            return best_p, oth_at_p, chunky_behind, thin_near

    def on_step(self, api):
        if not self.initialized:
            self._init_from_api(api)

        if api.step > 1:
            self._update_filter(api)

        p_min = int(api.price_min)
        p_max = int(api.price_max)
        q_max = int(api.qty_max)
        rem_steps = int(api.T) - int(api.step) + 1
        if rem_steps < 1:
            rem_steps = 1

        pos = int(api.position)
        cash = int(api.cash)
        eq = cash + pos * self.f
        cushion = eq - float(api.bust_level)
        if cushion < 5000.0:
            cushion = 5000.0

        # Total terminal FV uncertainty = future random walk variance + current filter variance
        sigma_rem = math.sqrt(self.qf * float(rem_steps) + self.p00)
        if sigma_rem < 8.0:
            sigma_rem = 8.0
        denom_risk = 2.2 * sigma_rem
        if denom_risk < 35.0:
            denom_risk = 35.0
        hard_cap = int(min(220.0, max(25.0, 0.45 * cushion / denom_risk)))
        soft_cap = max(20.0, 0.75 * hard_cap)

        wealth_scale = float(api.initial_cash) / max(25000.0, cushion + 25000.0)
        horizon_factor = math.sqrt(rem_steps / 4000.0)
        if horizon_factor > 1.0:
            horizon_factor = 1.0
        base_k = (0.06 + 0.08 * horizon_factor) * wealth_scale
        nonlin_k = base_k * (1.0 + 0.9 * (abs(pos) / soft_cap))
        alpha_mood = 0.20 * (1.0 if rem_steps >= 750 else rem_steps / 750.0)
        r_t = self.f + alpha_mood * self.mu - nonlin_k * pos

        # Inspect our own resting orders ONCE and build zero-copy rival top-of-book
        mine = api.my_orders()
        my_bid_lots = {}
        my_ask_lots = {}
        my_bid_cnt = {}
        my_ask_cnt = {}
        my_bid_ahead = {}
        my_ask_ahead = {}
        n_mine = len(mine.order_id)
        if n_mine > 0:
            for side_v, px_v, rem_v, ahead_v in zip(
                mine.side.tolist(), mine.price.tolist(), mine.remaining.tolist(), mine.lots_ahead.tolist()
            ):
                if side_v == 1:
                    my_bid_lots[px_v] = my_bid_lots.get(px_v, 0) + rem_v
                    my_bid_cnt[px_v] = my_bid_cnt.get(px_v, 0) + 1
                    if px_v not in my_bid_ahead or ahead_v < my_bid_ahead[px_v]:
                        my_bid_ahead[px_v] = ahead_v
                else:
                    my_ask_lots[px_v] = my_ask_lots.get(px_v, 0) + rem_v
                    my_ask_cnt[px_v] = my_ask_cnt.get(px_v, 0) + 1
                    if px_v not in my_ask_ahead or ahead_v < my_ask_ahead[px_v]:
                        my_ask_ahead[px_v] = ahead_v

        book = api.book()
        oth_bids = []
        for px_v, lots_v, ords_v in zip(
            book.bid_px[:14].tolist(), book.bid_lots[:14].tolist(), book.bid_orders[:14].tolist()
        ):
            ol = lots_v - my_bid_lots.get(px_v, 0)
            if ol > 0:
                oc = ords_v - my_bid_cnt.get(px_v, 0)
                oth_bids.append((px_v, ol, oc if oc > 1 else 1))
                if len(oth_bids) >= 10:
                    break

        oth_asks = []
        for px_v, lots_v, ords_v in zip(
            book.ask_px[:14].tolist(), book.ask_lots[:14].tolist(), book.ask_orders[:14].tolist()
        ):
            ol = lots_v - my_ask_lots.get(px_v, 0)
            if ol > 0:
                oc = ords_v - my_ask_cnt.get(px_v, 0)
                oth_asks.append((px_v, ol, oc if oc > 1 else 1))
                if len(oth_asks) >= 10:
                    break

        ops = []
        agg_left = int(api.max_aggressive_lots)
        est_uncert = math.sqrt(self.p00)

        eff_oth_best_ask = oth_asks[0][0] if oth_asks else None
        eff_oth_best_bid = oth_bids[0][0] if oth_bids else None

        # 1. Disciplined IOC taking
        if oth_asks and pos < hard_cap and agg_left > 0:
            unwind_thresh = max(6.0, 0.85 * est_uncert)
            build_thresh = max(16.0, 1.4 * est_uncert + 0.35 * self.s_est)
            npc_ref = self.f + 0.55 * self.mu
            ref_min = r_t if r_t < npc_ref else npc_ref
            for idx, (ap, alots, _aoc) in enumerate(oth_asks):
                if agg_left <= 0 or pos >= hard_cap:
                    break
                take_qty = 0
                if pos < 0 and ap <= r_t - unwind_thresh and ap <= self.f - 3.0:
                    take_qty = min(alots, -pos, agg_left, q_max)
                elif ap <= ref_min - build_thresh:
                    room = max(0, int(soft_cap) - (pos if pos > 0 else 0))
                    take_qty = min(alots, room, agg_left, q_max, 25)
                if take_qty > 0:
                    ops.append(api.buy_ioc(ap, int(take_qty)))
                    pos += take_qty
                    agg_left -= take_qty
                    if take_qty >= alots:
                        eff_oth_best_ask = oth_asks[idx + 1][0] if idx + 1 < len(oth_asks) else None
                    else:
                        eff_oth_best_ask = ap
                        break
                else:
                    break

        if oth_bids and pos > -hard_cap and agg_left > 0:
            unwind_thresh = max(6.0, 0.85 * est_uncert)
            build_thresh = max(16.0, 1.4 * est_uncert + 0.35 * self.s_est)
            npc_ref = self.f + 0.55 * self.mu
            ref_max = r_t if r_t > npc_ref else npc_ref
            for idx, (bp, blots, _boc) in enumerate(oth_bids):
                if agg_left <= 0 or pos <= -hard_cap:
                    break
                take_qty = 0
                if pos > 0 and bp >= r_t + unwind_thresh and bp >= self.f + 3.0:
                    take_qty = min(blots, pos, agg_left, q_max)
                elif bp >= ref_max + build_thresh:
                    room = max(0, int(soft_cap) - (-pos if pos < 0 else 0))
                    take_qty = min(blots, room, agg_left, q_max, 25)
                if take_qty > 0:
                    ops.append(api.sell_ioc(bp, int(take_qty)))
                    pos -= take_qty
                    agg_left -= take_qty
                    if take_qty >= blots:
                        eff_oth_best_bid = oth_bids[idx + 1][0] if idx + 1 < len(oth_bids) else None
                    else:
                        eff_oth_best_bid = bp
                        break
                else:
                    break

        nonlin_k = base_k * (1.0 + 0.9 * (abs(pos) / soft_cap))
        r_t = self.f + alpha_mood * self.mu - nonlin_k * pos

        base_delta = max(3.0, 0.11 * self.s_est)
        bid_delta_min = max(2.0, base_delta - (1.0 if pos < -15 else 0.0) + (1.5 if pos > soft_cap else 0.0))
        ask_delta_min = max(2.0, base_delta - (1.0 if pos > 15 else 0.0) + (1.5 if pos < -soft_cap else 0.0))

        bid_max_px = p_max - 1
        if eff_oth_best_ask is not None and eff_oth_best_ask - 1 < bid_max_px:
            bid_max_px = eff_oth_best_ask - 1
        ask_min_px = p_min + 1
        if eff_oth_best_bid is not None and eff_oth_best_bid + 1 > ask_min_px:
            ask_min_px = eff_oth_best_bid + 1

        want = {}
        qbar = self.qbar_est
        q_scale = max(0.5, min(1.8, qbar / 10.0))
        s_step = max(4.0, 0.22 * self.s_est)
        offsets_share = (
            int(round(1.35 * s_step)),
            int(round(2.4 * s_step)),
            int(round(3.7 * s_step)),
            int(round(5.4 * s_step)),
            int(round(7.6 * s_step)),
        )
        sizes_share = (
            max(2, min(4, int(round(0.30 * qbar)))),
            max(3, min(5, int(round(0.42 * qbar)))),
            max(4, min(5, int(round(0.50 * qbar)))),
            int(round(11.0 * q_scale)),
            int(round(15.0 * q_scale)),
        )
        offsets_solo = (
            int(round(0.85 * s_step)),
            int(round(1.9 * s_step)),
            int(round(3.3 * s_step)),
            int(round(5.1 * s_step)),
            int(round(7.5 * s_step)),
        )
        sizes_solo = (
            int(round(6.0 * q_scale)),
            int(round(8.0 * q_scale)),
            int(round(11.0 * q_scale)),
            int(round(13.0 * q_scale)),
            int(round(15.0 * q_scale)),
        )
        hyst_bands = (1, 2, 2, 3, 3)
        q0_thin = max(2, min(5, int(round(0.23 * qbar))))
        cur_step = int(api.step)

        # 2. Build BUY ladder
        if pos < hard_cap and bid_max_px >= p_min:
            front_bid, oth_at_bid, chunky_below, bid_thin_near = self._choose_front_quote(
                1, r_t, bid_delta_min, p_min, bid_max_px, oth_bids, my_bid_ahead
            )
            if front_bid is not None:
                if front_bid not in my_bid_ahead:
                    for cand in (front_bid + 1, front_bid - 1):
                        if (
                            cand in my_bid_ahead
                            and my_bid_ahead[cand] <= int(1.5 * qbar)
                            and p_min <= cand <= bid_max_px
                            and r_t - cand >= bid_delta_min - 0.5
                        ):
                            front_bid = cand
                            break

                room = max(0, hard_cap - pos)
                edge0 = max(1.0, r_t - front_bid)
                solo_bid = cur_step >= 3 and bid_thin_near == 0
                if solo_bid:
                    q0 = min(q_max, room, 25, max(5, int(round((5.0 + 0.45 * edge0) * q_scale))))
                elif chunky_below >= max(5, int(0.7 * qbar)):
                    target_front = max(3, int(round(2.3 * qbar - 0.75 * oth_at_bid)))
                    q0 = min(q_max, room, 24, max(target_front, int(round((4.0 + 0.35 * edge0) * q_scale))))
                else:
                    q0 = min(q_max, room, q0_thin)
                if q0 > 0:
                    want[(1, front_bid)] = q0
                    room -= q0

                use_offsets = offsets_solo if solo_bid else offsets_share
                use_sizes = sizes_solo if solo_bid else sizes_share
                prev_px = front_bid
                for off, sz, hband in zip(use_offsets, use_sizes, hyst_bands):
                    if room <= 0:
                        break
                    px = front_bid - off
                    if px >= prev_px:
                        px = prev_px - 1
                    if px < p_min:
                        break
                    if px not in my_bid_ahead:
                        for d in range(1, hband + 1):
                            if (px + d) in my_bid_ahead and (px + d) < prev_px:
                                px = px + d
                                break
                            if (px - d) in my_bid_ahead and (px - d) >= p_min:
                                px = px - d
                                break
                    lvl_q = min(q_max, room, max(2, sz))
                    want[(1, px)] = lvl_q
                    room -= lvl_q
                    prev_px = px

        if want:
            max_my_bid = max(px for (s, px) in want if s == 1)
            if max_my_bid + 1 > ask_min_px:
                ask_min_px = max_my_bid + 1

        # 3. Build SELL ladder
        if pos > -hard_cap and ask_min_px <= p_max:
            front_ask, oth_at_ask, chunky_above, ask_thin_near = self._choose_front_quote(
                -1, r_t, ask_delta_min, ask_min_px, p_max, oth_asks, my_ask_ahead
            )
            if front_ask is not None:
                if front_ask not in my_ask_ahead:
                    for cand in (front_ask - 1, front_ask + 1):
                        if (
                            cand in my_ask_ahead
                            and my_ask_ahead[cand] <= int(1.5 * qbar)
                            and ask_min_px <= cand <= p_max
                            and cand - r_t >= ask_delta_min - 0.5
                        ):
                            front_ask = cand
                            break

                room = max(0, hard_cap + pos)
                edge0 = max(1.0, front_ask - r_t)
                solo_ask = cur_step >= 3 and ask_thin_near == 0
                if solo_ask:
                    q0 = min(q_max, room, 25, max(5, int(round((5.0 + 0.45 * edge0) * q_scale))))
                elif chunky_above >= max(5, int(0.7 * qbar)):
                    target_front = max(3, int(round(2.3 * qbar - 0.75 * oth_at_ask)))
                    q0 = min(q_max, room, 24, max(target_front, int(round((4.0 + 0.35 * edge0) * q_scale))))
                else:
                    q0 = min(q_max, room, q0_thin)
                if q0 > 0:
                    want[(-1, front_ask)] = q0
                    room -= q0

                use_offsets = offsets_solo if solo_ask else offsets_share
                use_sizes = sizes_solo if solo_ask else sizes_share
                prev_px = front_ask
                for off, sz, hband in zip(use_offsets, use_sizes, hyst_bands):
                    if room <= 0:
                        break
                    px = front_ask + off
                    if px <= prev_px:
                        px = prev_px + 1
                    if px > p_max:
                        break
                    if px not in my_ask_ahead:
                        for d in range(1, hband + 1):
                            if (px - d) in my_ask_ahead and (px - d) > prev_px:
                                px = px - d
                                break
                            if (px + d) in my_ask_ahead and (px + d) <= p_max:
                                px = px + d
                                break
                    lvl_q = min(q_max, room, max(2, sz))
                    want[(-1, px)] = lvl_q
                    room -= lvl_q
                    prev_px = px

        # 4. Reconcile resting orders
        cancels = []
        amends = []
        have = {}
        orders_by_key = {}
        resting_kept = 0

        if n_mine > 0:
            for ioid, iside, ipx, ileft in zip(
                mine.order_id.tolist(), mine.side.tolist(), mine.price.tolist(), mine.remaining.tolist()
            ):
                key = (iside, ipx)
                if key not in want:
                    cancels.append(api.cancel(ioid))
                else:
                    orders_by_key.setdefault(key, []).append((ioid, ileft))
                    have[key] = have.get(key, 0) + ileft
                    resting_kept += 1

        for key, ord_list in orders_by_key.items():
            target = want[key]
            cur = have[key]
            excess = cur - target
            if excess > max(3, int(0.4 * target)):
                for ioid, ileft in reversed(ord_list):
                    if excess <= 0:
                        break
                    if ileft <= excess:
                        cancels.append(api.cancel(ioid))
                        excess -= ileft
                        have[key] -= ileft
                        resting_kept -= 1
                    else:
                        amends.append(api.amend(ioid, int(ileft - excess)))
                        have[key] -= excess
                        excess = 0

        adds = []
        max_rest = int(api.max_resting)
        q_min = int(api.qty_min)
        sorted_want = sorted(want.items(), key=lambda kv: abs(kv[0][1] - r_t))
        for (side_v, px_v), target in sorted_want:
            if resting_kept >= max_rest:
                break
            cur = have.get((side_v, px_v), 0)
            missing = target - cur
            is_front = abs(px_v - r_t) < 22.0
            min_topup = 1 if (cur == 0 or is_front) else 3
            if missing >= min_topup:
                add_q = q_max if missing > q_max else int(missing)
                if add_q >= q_min:
                    adds.append(api.buy(int(px_v), add_q) if side_v == 1 else api.sell(int(px_v), add_q))
                    resting_kept += 1

        ops.extend(cancels)
        ops.extend(amends)
        ops.extend(adds)

        max_ops = int(api.max_ops)
        if len(ops) > max_ops:
            ops = ops[:max_ops]
        return ops
