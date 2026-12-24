"""v02: 2-state Censored KF (FV + mood) + Tight FIFO Ladder MM + Anti-Churn IOC Sniper + Endgame FV Convergence."""

from __future__ import annotations

import math

SQRT2 = math.sqrt(2.0)
INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)


def _norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / SQRT2)


def _norm_pdf(x: float) -> float:
    return INV_SQRT2PI * math.exp(-0.5 * x * x)


def _mills_upper(z: float) -> float:
    """E[Z | Z > z] for Z ~ N(0, 1), numerically stable for all z."""
    if z > 6.0:
        return z + 1.0 / z
    if z < -6.0:
        return 0.0
    c = 0.5 * math.erfc(z / SQRT2)
    if c < 1e-12:
        return z + 1.0 / max(z, 1.0)
    return _norm_pdf(z) / c


class Bot:
    # Innermost-heavy multi-level ladder: (offset_from_top, base_lots)
    LADDER = (
        (0, 9),
        (1, 9),
        (2, 9),
        (3, 8),
        (4, 8),
        (5, 8),
        (6, 8),
        (8, 8),
        (10, 9),
        (13, 9),
        (16, 10),
        (20, 10),
        (25, 11),
        (31, 12),
    )

    def __init__(self, **args):
        self.initialized = False
        self.fv = 1000.0
        self.u = 0.0
        self.p00 = 0.0
        self.p01 = 0.0
        self.p11 = 18.5 * 18.5

        self.sig2 = 0.52
        self.rho = 1.0 - 2.0 / 450.0
        self.u_var0 = 18.5 * 18.5
        self.q_u = self.u_var0 * (1.0 - self.rho * self.rho)
        self.s2 = 32.0 * 32.0
        self.qbar_est = 10.5
        self.c_med = 0.85

    def _init_from_api(self, api) -> None:
        self.fv = float(api.fv0)
        b_lo, b_hi = api.b_range
        s_lo, s_hi = api.s_range
        sig_lo, sig_hi = api.sigma_range
        d_lo, d_hi = api.D_range
        q_lo, q_hi = api.qbar_range

        b_mid = math.sqrt(b_lo * b_hi)
        s_mid = math.sqrt(s_lo * s_hi)
        sig_mid = math.sqrt(sig_lo * sig_hi)
        d_mid = math.sqrt(d_lo * d_hi)
        q_mid = math.sqrt(q_lo * q_hi)

        self.sig2 = sig_mid * sig_mid
        self.rho = 1.0 - 2.0 / d_mid
        self.u_var0 = b_mid * b_mid
        self.q_u = self.u_var0 * (1.0 - self.rho * self.rho)
        self.s2 = s_mid * s_mid
        self.qbar_est = q_mid

        self.p00 = 0.0
        self.p01 = 0.0
        self.p11 = self.u_var0
        self.initialized = True

    def _kf_predict(self) -> None:
        rho = self.rho
        self.p00 += self.sig2
        self.p01 *= rho
        self.p11 = rho * rho * self.p11 + self.q_u
        self.u *= rho

    def _kf_apply(self, h1: float, var_v: float, innov: float, info_ratio: float) -> None:
        ph0 = self.p00 + h1 * self.p01
        ph1 = self.p01 + h1 * self.p11
        inv_v = 1.0 / var_v
        self.fv += (ph0 * inv_v) * innov
        self.u += (ph1 * inv_v) * innov
        c = min(0.99, max(0.0, info_ratio)) * inv_v
        self.p00 = max(1e-6, self.p00 - c * ph0 * ph0)
        self.p01 -= c * ph0 * ph1
        self.p11 = max(1e-6, self.p11 - c * ph1 * ph1)

    def _update_no_trade(self, bid: int | None, ask: int | None) -> None:
        if bid is None and ask is None:
            return
        h1 = self.c_med
        mu_v = self.fv + h1 * self.u
        r_var = self.s2 + 0.62 * (self.u * self.u)
        var_v = self.p00 + 2.0 * h1 * self.p01 + h1 * h1 * self.p11 + r_var
        sd_v = math.sqrt(var_v)

        if bid is not None and ask is not None:
            if bid >= ask:
                return
            z_lo = (bid - 1.0 - mu_v) / sd_v
            z_hi = (ask + 1.0 - mu_v) / sd_v
            if z_hi - z_lo <= 0.0:
                return
            p_in = _norm_cdf(z_hi) - _norm_cdf(z_lo)
            if p_in < 1e-9:
                mid_z = 0.5 * (z_lo + z_hi)
                innov = sd_v * mid_z
                ir = 0.5
            else:
                pdf_lo = _norm_pdf(z_lo)
                pdf_hi = _norm_pdf(z_hi)
                mz = (pdf_lo - pdf_hi) / p_in
                innov = sd_v * mz
                vz = max(0.0, 1.0 + (z_lo * pdf_lo - z_hi * pdf_hi) / p_in - mz * mz)
                ir = 1.0 - vz
            self._kf_apply(h1, var_v, innov, ir)
        elif ask is not None:
            z = (mu_v - (ask + 1.0)) / sd_v
            m = _mills_upper(z)
            self._kf_apply(h1, var_v, -sd_v * m, m * (m - z))
        elif bid is not None:
            z = ((bid - 1.0) - mu_v) / sd_v
            m = _mills_upper(z)
            self._kf_apply(h1, var_v, sd_v * m, m * (m - z))

    def _update_sweep(self, side: int, p_ext: int, q_fill: int, next_opp_px: int | None, npc_cap: int) -> None:
        h1 = self.c_med
        mu_v = self.fv + h1 * self.u
        r_var = self.s2 + 0.62 * (self.u * self.u)
        var_v = self.p00 + 2.0 * h1 * self.p01 + h1 * h1 * self.p11 + r_var
        sd_v = math.sqrt(var_v)

        if side == 1:
            if next_opp_px is None or next_opp_px == p_ext or q_fill >= npc_cap:
                if next_opp_px == p_ext and q_fill < npc_cap:
                    self.qbar_est = 0.985 * self.qbar_est + 0.015 * float(q_fill)
                z = (p_ext - mu_v) / sd_v
                m = _mills_upper(z)
                self._kf_apply(h1, var_v, sd_v * m, m * (m - z))
            else:
                z0 = (p_ext - mu_v) / sd_v
                z1 = (next_opp_px - mu_v) / sd_v
                c0 = _norm_cdf(z0)
                c1 = _norm_cdf(z1)
                p_int = max(0.0, c1 - c0)
                p_tail = max(1e-12, 1.0 - c1)
                theta = max(0.22, 1.0 - math.exp(-1.0 / max(2.0, self.qbar_est)))

                if p_int > 1e-9:
                    pdf0 = _norm_pdf(z0)
                    pdf1 = _norm_pdf(z1)
                    m_int = (pdf0 - pdf1) / p_int
                    v_int = max(0.0, 1.0 + (z0 * pdf0 - z1 * pdf1) / p_int - m_int * m_int)
                else:
                    m_int = 0.5 * (z0 + z1)
                    v_int = 0.0

                m_tail = _mills_upper(z1)
                v_tail = max(0.0, 1.0 - m_tail * (m_tail - z1))

                w1 = p_int
                w2 = theta * p_tail
                w_tot = w1 + w2
                if w_tot > 1e-12:
                    p1 = w1 / w_tot
                    p2 = w2 / w_tot
                    mz = p1 * m_int + p2 * m_tail
                    vz = p1 * (v_int + m_int * m_int) + p2 * (v_tail + m_tail * m_tail) - mz * mz
                    self._kf_apply(h1, var_v, sd_v * mz, 1.0 - max(0.0, vz))
        else:
            if next_opp_px is None or next_opp_px == p_ext or q_fill >= npc_cap:
                if next_opp_px == p_ext and q_fill < npc_cap:
                    self.qbar_est = 0.985 * self.qbar_est + 0.015 * float(q_fill)
                z = (mu_v - p_ext) / sd_v
                m = _mills_upper(z)
                self._kf_apply(h1, var_v, -sd_v * m, m * (m - z))
            else:
                z_lo = (next_opp_px - mu_v) / sd_v
                z_hi = (p_ext - mu_v) / sd_v
                c_lo = _norm_cdf(z_lo)
                c_hi = _norm_cdf(z_hi)
                p_int = max(0.0, c_hi - c_lo)
                p_tail = max(1e-12, c_lo)
                theta = max(0.22, 1.0 - math.exp(-1.0 / max(2.0, self.qbar_est)))

                if p_int > 1e-9:
                    pdf_lo = _norm_pdf(z_lo)
                    pdf_hi = _norm_pdf(z_hi)
                    m_int = (pdf_lo - pdf_hi) / p_int
                    v_int = max(0.0, 1.0 + (z_lo * pdf_lo - z_hi * pdf_hi) / p_int - m_int * m_int)
                else:
                    m_int = 0.5 * (z_lo + z_hi)
                    v_int = 0.0

                z_sym = (mu_v - next_opp_px) / sd_v
                m_sym = _mills_upper(z_sym)
                m_tail = -m_sym
                v_tail = max(0.0, 1.0 - m_sym * (m_sym - z_sym))

                w1 = p_int
                w2 = theta * p_tail
                w_tot = w1 + w2
                if w_tot > 1e-12:
                    p1 = w1 / w_tot
                    p2 = w2 / w_tot
                    mz = p1 * m_int + p2 * m_tail
                    vz = p1 * (v_int + m_int * m_int) + p2 * (v_tail + m_tail * m_tail) - mz * mz
                    self._kf_apply(h1, var_v, sd_v * mz, 1.0 - max(0.0, vz))

    def _ingest_market(self, api, b) -> None:
        if api.step <= 1:
            return
        self._kf_predict()

        bid_px = b.bid_px
        ask_px = b.ask_px
        curr_bid = int(bid_px[0]) if len(bid_px) else None
        curr_ask = int(ask_px[0]) if len(ask_px) else None

        tr = api.new_trades()
        n_tr = len(tr.price)
        if n_tr == 0:
            self._update_no_trade(curr_bid, curr_ask)
            return

        t_px = tr.price.tolist()
        t_qty = tr.qty.tolist()
        t_side = tr.side.tolist()

        last_side = t_side[-1]
        last_px = t_px[-1]
        npc_cap = api.npc_max_lots

        if last_side == 1:
            if curr_ask is not None and curr_ask < last_px:
                self._update_no_trade(curr_bid, curr_ask)
                return
            q_fill = t_qty[-1]
            prev_p = last_px
            j = n_tr - 2
            while j >= 0 and t_side[j] == 1 and t_px[j] <= prev_p and q_fill + t_qty[j] <= npc_cap:
                q_fill += t_qty[j]
                prev_p = t_px[j]
                j -= 1
            self._update_sweep(1, last_px, q_fill, curr_ask, npc_cap)
        else:
            if curr_bid is not None and curr_bid > last_px:
                self._update_no_trade(curr_bid, curr_ask)
                return
            q_fill = t_qty[-1]
            prev_p = last_px
            j = n_tr - 2
            while j >= 0 and t_side[j] == -1 and t_px[j] >= prev_p and q_fill + t_qty[j] <= npc_cap:
                q_fill += t_qty[j]
                prev_p = t_px[j]
                j -= 1
            self._update_sweep(-1, last_px, q_fill, curr_bid, npc_cap)

    def on_step(self, api):
        if not self.initialized:
            self._init_from_api(api)

        b = api.book()
        self._ingest_market(api, b)

        # Parse own resting orders quickly using .tolist()
        mine = api.my_orders()
        m_oids = mine.order_id.tolist()
        m_sides = mine.side.tolist()
        m_pxs = mine.price.tolist()
        m_rems = mine.remaining.tolist()

        my_bid_lots: dict[int, int] = {}
        my_ask_lots: dict[int, int] = {}
        my_bids: list[tuple[int, int, int]] = []
        my_asks: list[tuple[int, int, int]] = []

        for oid, side, px, rem in zip(m_oids, m_sides, m_pxs, m_rems):
            if side == 1:
                my_bid_lots[px] = my_bid_lots.get(px, 0) + rem
                my_bids.append((px, oid, rem))
            else:
                my_ask_lots[px] = my_ask_lots.get(px, 0) + rem
                my_asks.append((px, oid, rem))

        # Extract top opponent book levels in O(1) without copying full book
        opp_bids: list[tuple[int, int]] = []
        vw_bid_num = 0.0
        vw_bid_den = 0
        b_bpx = b.bid_px
        b_blots = b.bid_lots
        nb = len(b_bpx)
        i = 0
        while i < nb and (len(opp_bids) < 6 or vw_bid_den < 25):
            px = int(b_bpx[i])
            olots = int(b_blots[i]) - my_bid_lots.get(px, 0)
            if olots > 0:
                if len(opp_bids) < 6:
                    opp_bids.append((px, olots))
                take = min(olots, max(0, 25 - vw_bid_den))
                if take > 0:
                    vw_bid_num += px * take
                    vw_bid_den += take
            i += 1

        opp_asks: list[tuple[int, int]] = []
        vw_ask_num = 0.0
        vw_ask_den = 0
        b_apx = b.ask_px
        b_alots = b.ask_lots
        na = len(b_apx)
        i = 0
        while i < na and (len(opp_asks) < 6 or vw_ask_den < 25):
            px = int(b_apx[i])
            olots = int(b_alots[i]) - my_ask_lots.get(px, 0)
            if olots > 0:
                if len(opp_asks) < 6:
                    opp_asks.append((px, olots))
                take = min(olots, max(0, 25 - vw_ask_den))
                if take > 0:
                    vw_ask_num += px * take
                    vw_ask_den += take
            i += 1

        # Fundamental & short-term clearing price anchor
        fv = self.fv
        u = self.u
        m_kf = fv + 0.82 * u

        if vw_bid_den >= 3 and vw_ask_den >= 3:
            vw_bid = vw_bid_num / vw_bid_den
            vw_ask = vw_ask_num / vw_ask_den
            sp_vw = vw_ask - vw_bid
            if sp_vw <= 40.0:
                p_book = 0.5 * (vw_bid + vw_ask)
                max_trust = 1.45 * math.sqrt(self.p00 + self.p11 + 16.0)
                diff = min(max_trust, max(-max_trust, p_book - m_kf))
                depth_w = min(1.0, min(vw_bid_den, vw_ask_den) / 16.0)
                sp_w = max(0.2, 1.0 - max(0.0, sp_vw - 3.5) / 36.0)
                w_book = 0.60 * depth_w * sp_w
                m_mkt = m_kf + w_book * diff
            else:
                m_mkt = m_kf
        else:
            m_mkt = m_kf

        # Endgame convergence to settlement price FV_T
        tau = max(0, api.T - api.step)
        end_factor = 1.0 - math.exp(-tau / 420.0) if tau < 4000 else 1.0
        beta = 0.76 * end_factor
        anchor = (1.0 - beta) * fv + beta * m_mkt

        # CRRA (gamma = 3) equity-scaled risk control without discontinuous cliff
        pos = api.position
        eq = api.cash + pos * fv
        cushion = max(5000.0, eq - api.bust_level)
        base_cushion = max(10000.0, float(api.initial_cash - api.bust_level))
        eq_scale = min(1.65, max(0.20, cushion / base_cushion))

        unit_pos = max(25.0, 175.0 * eq_scale)
        ioc_cap = max(30, int(225 * eq_scale))
        hard_cap = max(40, int(260 * eq_scale))
        time_risk = 0.45 + 0.55 * min(1.0, tau / 400.0)

        def calc_r(q: int) -> float:
            qn = q / unit_pos
            skew = time_risk * (3.8 * qn + 2.6 * qn * abs(qn))
            return anchor - skew

        p_min = api.price_min
        p_max = api.price_max
        q_max = api.qty_max
        agg_cap = api.max_aggressive_lots

        ioc_ops: list[tuple] = []
        pos_after = pos
        agg_used = 0

        opp_best_ask = opp_asks[0][0] if opp_asks else None
        opp_best_bid = opp_bids[0][0] if opp_bids else None

        # 1. Anti-churn IOC sniping: only snipe genuinely off-market / flow-overreacting quotes or endgame FV bargains
        if opp_asks and pos_after < ioc_cap:
            for idx, (apx, alots) in enumerate(opp_asks):
                if agg_used >= agg_cap or pos_after >= ioc_cap:
                    break
                r_cur = calc_r(pos_after)
                if pos_after < 0:
                    # Risk-reducing short cover: NEVER panic-cover above true NPC center m_kf / m_mkt and fv!
                    mkt_cap = max(m_mkt - 1.8, m_kf - 2.0, fv - 1.0)
                    thresh = min(r_cur - 2.0, mkt_cap)
                    max_take = min(-pos_after, alots)
                else:
                    # Risk-adding long: must beat r_cur, fundamental fv, AND true NPC center (or endgame settlement)
                    base_cap = max(m_mkt - 1.8, m_kf - 2.5)
                    mkt_cap = base_cap if tau >= 450 else max(base_cap, fv - 4.0)
                    thresh = min(r_cur - 3.0, fv - 2.5, mkt_cap)
                    max_take = min(35, ioc_cap - pos_after, alots)
                if apx <= thresh and max_take > 0:
                    take = min(max_take, q_max, agg_cap - agg_used)
                    if take > 0:
                        ioc_ops.append(api.buy_ioc(apx, take))
                        pos_after += take
                        agg_used += take
                        if take >= alots:
                            opp_best_ask = opp_asks[idx + 1][0] if idx + 1 < len(opp_asks) else apx + 1
                else:
                    break

        if opp_bids and pos_after > -ioc_cap and agg_used == 0:
            for idx, (bpx, blots) in enumerate(opp_bids):
                if agg_used >= agg_cap or pos_after <= -ioc_cap:
                    break
                r_cur = calc_r(pos_after)
                if pos_after > 0:
                    # Risk-reducing long exit: NEVER panic-dump below true NPC center m_kf / m_mkt and fv!
                    mkt_flr = min(m_mkt + 1.8, m_kf + 2.0, fv + 1.0)
                    thresh = max(r_cur + 2.0, mkt_flr)
                    max_take = min(pos_after, blots)
                else:
                    # Risk-adding short: must beat r_cur, fundamental fv, AND true NPC center (or endgame settlement)
                    base_flr = min(m_mkt + 1.8, m_kf + 2.5)
                    mkt_flr = base_flr if tau >= 450 else min(base_flr, fv + 4.0)
                    thresh = max(r_cur + 3.0, fv + 2.5, mkt_flr)
                    max_take = min(35, ioc_cap + pos_after, blots)
                if bpx >= thresh and max_take > 0:
                    take = min(max_take, q_max, agg_cap - agg_used)
                    if take > 0:
                        ioc_ops.append(api.sell_ioc(bpx, take))
                        pos_after -= take
                        agg_used += take
                        if take >= blots:
                            opp_best_bid = opp_bids[idx + 1][0] if idx + 1 < len(opp_bids) else bpx - 1
                else:
                    break

        # 2. Tight competitive FIFO-preserving passive ladder around r_after
        r_after = calc_r(pos_after)

        unc_pad = max(0.0, 0.05 * (math.sqrt(self.p00) - 9.0))
        place_sp = 1.42 + unc_pad
        if opp_best_bid is not None and opp_best_ask is not None:
            opp_sp = opp_best_ask - opp_best_bid
            if opp_sp >= 8:
                place_sp = max(place_sp, min(3.4, 0.30 * opp_sp))
        keep_sp = max(0.85, place_sp - 0.62)

        b_top = int(math.floor(r_after - place_sp))
        a_top = int(math.ceil(r_after + place_sp))
        b_keep_max = int(math.floor(r_after - keep_sp))
        a_keep_min = int(math.ceil(r_after + keep_sp))

        if opp_best_ask is not None:
            if b_top >= opp_best_ask:
                b_top = opp_best_ask - 1
            if b_keep_max >= opp_best_ask:
                b_keep_max = opp_best_ask - 1
        if opp_best_bid is not None:
            if a_top <= opp_best_bid:
                a_top = opp_best_bid + 1
            if a_keep_min <= opp_best_bid:
                a_keep_min = opp_best_bid + 1

        if b_keep_max >= a_keep_min:
            mid_i = int(round(r_after))
            b_keep_max = min(b_keep_max, mid_i - 1)
            a_keep_min = max(a_keep_min, mid_i + 1)
            b_top = min(b_top, b_keep_max)
            a_top = max(a_top, a_keep_min)

        # Smooth hard-cap exposure budgets (no discontinuous soft_cap cancellation cliff!)
        bid_budget = max(0, hard_cap - pos_after)
        ask_budget = max(0, hard_cap + pos_after)

        cancel_ops: list[tuple] = []
        new_ops: list[tuple] = []
        resting_count = 0
        max_side_orders = max(10, (api.max_resting - 24) // 2)

        # Manage existing BID orders (innermost first to preserve best FIFO spots)
        my_bids.sort(key=lambda x: -x[0])
        have_bid: dict[int, int] = {}
        used_bid = 0
        kept_bid_orders = 0
        b_min_keep = max(p_min, b_top - 34)
        for px, oid, rem in my_bids:
            if (
                bid_budget <= 0
                or kept_bid_orders >= max_side_orders
                or px > b_keep_max
                or px < b_min_keep
                or px < p_min
                or px > p_max
            ):
                cancel_ops.append(api.cancel(oid))
            elif used_bid >= bid_budget:
                cancel_ops.append(api.cancel(oid))
            elif used_bid + rem > bid_budget:
                new_q = bid_budget - used_bid
                cancel_ops.append(api.amend(oid, new_q))
                have_bid[px] = have_bid.get(px, 0) + new_q
                used_bid += new_q
                kept_bid_orders += 1
                resting_count += 1
            else:
                have_bid[px] = have_bid.get(px, 0) + rem
                used_bid += rem
                kept_bid_orders += 1
                resting_count += 1

        # Manage existing ASK orders (innermost first to preserve best FIFO spots)
        my_asks.sort(key=lambda x: x[0])
        have_ask: dict[int, int] = {}
        used_ask = 0
        kept_ask_orders = 0
        a_max_keep = min(p_max, a_top + 34)
        for px, oid, rem in my_asks:
            if (
                ask_budget <= 0
                or kept_ask_orders >= max_side_orders
                or px < a_keep_min
                or px > a_max_keep
                or px < p_min
                or px > p_max
            ):
                cancel_ops.append(api.cancel(oid))
            elif used_ask >= ask_budget:
                cancel_ops.append(api.cancel(oid))
            elif used_ask + rem > ask_budget:
                new_q = ask_budget - used_ask
                cancel_ops.append(api.amend(oid, new_q))
                have_ask[px] = have_ask.get(px, 0) + new_q
                used_ask += new_q
                kept_ask_orders += 1
                resting_count += 1
            else:
                have_ask[px] = have_ask.get(px, 0) + rem
                used_ask += rem
                kept_ask_orders += 1
                resting_count += 1

        max_rest_safe = api.max_resting - 4
        lot_scale = min(1.4, max(0.4, eq_scale))

        # Place missing BID ladder orders
        if used_bid < bid_budget:
            for off, base_q in self.LADDER:
                if used_bid >= bid_budget or resting_count >= max_rest_safe:
                    break
                px = b_top - off
                if px < p_min:
                    break
                if px > p_max:
                    continue
                tgt = max(2, int(round(base_q * lot_scale)))
                cur = have_bid.get(px, 0)
                miss = min(tgt - cur, bid_budget - used_bid, q_max)
                if miss >= max(2, tgt // 2) or (cur == 0 and miss >= 1):
                    new_ops.append(api.buy(px, miss))
                    used_bid += miss
                    resting_count += 1

        # Place missing ASK ladder orders
        if used_ask < ask_budget:
            for off, base_q in self.LADDER:
                if used_ask >= ask_budget or resting_count >= max_rest_safe:
                    break
                px = a_top + off
                if px > p_max:
                    break
                if px < p_min:
                    continue
                tgt = max(2, int(round(base_q * lot_scale)))
                cur = have_ask.get(px, 0)
                miss = min(tgt - cur, ask_budget - used_ask, q_max)
                if miss >= max(2, tgt // 2) or (cur == 0 and miss >= 1):
                    new_ops.append(api.sell(px, miss))
                    used_ask += miss
                    resting_count += 1

        ops = ioc_ops + cancel_ops + new_ops
        if len(ops) > api.max_ops:
            ops = ops[: api.max_ops]
        return ops
