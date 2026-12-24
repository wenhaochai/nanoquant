"""Bayesian market maker with 5-point Gauss-Laguerre Exp(1) censored filtering and CRRA shielding.
Uses quality-gated Cauchy-shrunk deep rival consensus sync (rejecting rogue book dislocations),
12-rung BBO-queue-preserving ladders, EOD inventory unwind, and dual-guarded 1-tick sniper IOCs.
"""
import math


INV_SQRT2 = 1.0 / math.sqrt(2.0)
INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)

# 5-point Gauss-Laguerre quadrature nodes & weights for h ~ Exp(1)
LAGUERRE_5 = (
    (0.26356032, 0.52175561),
    (1.41340306, 0.39866681),
    (3.59642577, 0.07594245),
    (7.08581001, 0.00361176),
    (12.64080084, 0.00002337),
)


def _trunc_moments(mu, sig, a, b):
    """Zeroth, first, and second moments of N(mu, sig^2) truncated to [a, b]."""
    if b <= a:
        mid = 0.5 * (a + b)
        return 1e-12, mid, 0.0

    alpha = (a - mu) / sig if a > -1e8 else -1e9
    beta = (b - mu) / sig if b < 1e8 else 1e9

    if alpha > 5.5:
        lam = 0.5 * (alpha + math.sqrt(alpha * alpha + 4.0))
        var_z = max(1e-6, 1.0 + alpha * lam - lam * lam)
        return 1e-12, mu + sig * lam, sig * sig * var_z
    if beta < -5.5:
        abs_b = -beta
        lam = -0.5 * (abs_b + math.sqrt(abs_b * abs_b + 4.0))
        var_z = max(1e-6, 1.0 + beta * lam - lam * lam)
        return 1e-12, mu + sig * lam, sig * sig * var_z

    cdf_a = 0.0 if alpha <= -1e8 else 0.5 * (1.0 + math.erf(alpha * INV_SQRT2))
    cdf_b = 1.0 if beta >= 1e8 else 0.5 * (1.0 + math.erf(beta * INV_SQRT2))
    z = cdf_b - cdf_a
    if z < 1e-12:
        mid = a if b >= 1e8 else (b if a <= -1e8 else 0.5 * (a + b))
        return 1e-12, mid, 1e-4 * sig * sig

    pdf_a = 0.0 if alpha <= -1e8 else INV_SQRT2PI * math.exp(-0.5 * alpha * alpha)
    pdf_b = 0.0 if beta >= 1e8 else INV_SQRT2PI * math.exp(-0.5 * beta * beta)
    lam = (pdf_a - pdf_b) / z

    t_a = 0.0 if alpha <= -1e8 else alpha * pdf_a
    t_b = 0.0 if beta >= 1e8 else beta * pdf_b
    var_z = max(1e-6, 1.0 + (t_a - t_b) / z - lam * lam)
    return z, mu + sig * lam, sig * sig * var_z


class Bot:
    def __init__(self, **kwargs):
        self.inited = False
        self.fv = 1000.0
        self.m = 0.0
        self.prev_raw_anchor = 1000.0
        self.p00 = 1.0
        self.p01 = 0.0
        self.p11 = 300.0
        self.sigma_fv = 0.71
        self.s_var = 1000.0
        self.b_var = 300.0
        self.D_est = 447.0
        self.qbar_est = 10.0
        self.q_n = 4.0
        self.q_sum = 40.0

    def _init_from_api(self, api):
        self.fv = float(api.fv0)
        self.m = 0.0
        self.prev_raw_anchor = self.fv
        s0, s1 = api.sigma_range
        self.sigma_fv = math.sqrt(s0 * s1)
        ns0, ns1 = api.s_range
        self.s_var = ns0 * ns1
        b0, b1 = api.b_range
        self.b_var = b0 * b1
        self.p11 = self.b_var
        d0, d1 = api.D_range
        self.D_est = math.sqrt(d0 * d1)
        q0, q1 = api.qbar_range
        self.qbar_est = math.sqrt(q0 * q1)
        self.q_n = 4.0
        self.q_sum = 4.0 * self.qbar_est
        self.inited = True

    def _update_filter(self, api):
        rho = 1.0 - 2.0 / self.D_est
        q_fv = self.sigma_fv * self.sigma_fv
        q_m = self.b_var * (1.0 - rho * rho)

        self.m *= rho
        self.p00 += q_fv
        self.p01 *= rho
        self.p11 = self.p11 * rho * rho + q_m

        step_now = api.step
        if step_now <= 1:
            return

        q_snap = api.quotes(start_step=step_now, end_step=step_now)
        qb = int(q_snap.best_bid[0]) if len(q_snap.best_bid) else -1
        qa = int(q_snap.best_ask[0]) if len(q_snap.best_ask) else -1
        b_post = float(qb) if qb >= 0 else -1e9
        a_post = float(qa) if qa >= 0 else 1e9

        prev_step = step_now - 1
        tr = api.new_trades()
        n_all = len(tr.side)

        tp = []
        tq = []
        ts = []
        if n_all > 0:
            t_steps = tr.step.tolist()
            t_pxs = tr.price.tolist()
            t_qtys = tr.qty.tolist()
            t_sides = tr.side.tolist()

            my_tr = api.new_my_trades()
            my_agg = []
            if len(my_tr.aggressive):
                for mst, mp, mq, msd, mag in zip(
                    my_tr.step.tolist(),
                    my_tr.price.tolist(),
                    my_tr.qty.tolist(),
                    my_tr.side.tolist(),
                    my_tr.aggressive.tolist(),
                ):
                    if mag and mst == prev_step:
                        my_agg.append((mp, mq, msd))

            j = 0
            m_len = len(my_agg)
            start_prev = 0
            prev_list = []
            for st_i, px_i, qt_i, sd_i in zip(t_steps, t_pxs, t_qtys, t_sides):
                if st_i == prev_step:
                    idx_p = len(prev_list)
                    prev_list.append((px_i, qt_i, sd_i))
                    if j < m_len and px_i == my_agg[j][0] and qt_i == my_agg[j][1] and sd_i == my_agg[j][2]:
                        j += 1
                        start_prev = idx_p + 1

            for px_i, qt_i, sd_i in prev_list[start_prev:]:
                tp.append(px_i)
                tq.append(qt_i)
                ts.append(sd_i)

        rem_tr = len(ts)
        obs_kind = 0
        lo1, hi1 = b_post, a_post
        lo2, hi2 = 0.0, 0.0
        ratio1 = 1.0

        if rem_tr <= 0:
            if b_post <= -1e8 and a_post >= 1e8:
                return
        else:
            last_side = ts[-1]
            last_px = float(tp[-1])
            swept_qty = 0
            k = rem_tr - 1
            while k >= 0 and ts[k] == last_side:
                pk = float(tp[k])
                if k < rem_tr - 1:
                    pn = float(tp[k + 1])
                    if (last_side == 1 and pk > pn) or (last_side == -1 and pk < pn):
                        break
                swept_qty += tq[k]
                k -= 1

            npc_cap = api.npc_max_lots
            if last_side == 1 and (a_post < last_px - 0.5 or b_post > last_px):
                lo1, hi1 = b_post, a_post
            elif last_side == -1 and (b_post > last_px + 0.5 or a_post < last_px):
                lo1, hi1 = b_post, a_post
            elif last_side == 1:
                if abs(a_post - last_px) <= 0.1 or swept_qty >= npc_cap:
                    if swept_qty < npc_cap:
                        self.q_n = 0.995 * self.q_n + 1.0
                        self.q_sum = 0.995 * self.q_sum + swept_qty
                        q0, q1 = api.qbar_range
                        self.qbar_est = min(q1 * 1.1, max(q0 * 0.9, self.q_sum / self.q_n))
                    lo1, hi1 = last_px, 1e9
                elif a_post >= 1e8:
                    lo1, hi1 = last_px, 1e9
                else:
                    obs_kind = 1
                    lo1, hi1 = last_px, a_post
                    lo2, hi2 = a_post, 1e9
                    ratio1 = 1.0 / max(1e-4, 1.0 - math.exp(-1.0 / self.qbar_est))
            else:
                if abs(b_post - last_px) <= 0.1 or swept_qty >= npc_cap:
                    if swept_qty < npc_cap:
                        self.q_n = 0.995 * self.q_n + 1.0
                        self.q_sum = 0.995 * self.q_sum + swept_qty
                        q0, q1 = api.qbar_range
                        self.qbar_est = min(q1 * 1.1, max(q0 * 0.9, self.q_sum / self.q_n))
                    lo1, hi1 = -1e9, last_px
                elif b_post <= -1e8:
                    lo1, hi1 = -1e9, last_px
                else:
                    obs_kind = 1
                    lo1, hi1 = b_post, last_px
                    lo2, hi2 = -1e9, b_post
                    ratio1 = 1.0 / max(1e-4, 1.0 - math.exp(-1.0 / self.qbar_est))

        if obs_kind == 0 and lo1 <= -1e8 and hi1 >= 1e8:
            return

        fv0, m0 = self.fv, self.m
        p00, p01, p11 = self.p00, self.p01, self.p11
        s_var = self.s_var

        w_tot = 0.0
        fv_acc = 0.0
        m_acc = 0.0
        s2_acc = 0.0
        nodes_out = []

        for h, wh in LAGUERRE_5:
            mu_h = fv0 + h * m0
            c0 = p00 + h * p01
            c1 = p01 + h * p11
            var_state_h = c0 + h * c1
            var_y = var_state_h + s_var
            sig_y = math.sqrt(var_y)

            if obs_kind == 0:
                lh, pv, pvar = _trunc_moments(mu_h, sig_y, lo1, hi1)
            else:
                z1, m1, v1 = _trunc_moments(mu_h, sig_y, lo1, hi1)
                z2, m2, v2 = _trunc_moments(mu_h, sig_y, lo2, hi2)
                w1 = ratio1 * z1
                w2 = z2
                lh = w1 + w2
                if lh > 1e-30:
                    pv = (w1 * m1 + w2 * m2) / lh
                    pvar = (w1 * (v1 + (m1 - pv) ** 2) + w2 * (v2 + (m2 - pv) ** 2)) / lh
                else:
                    pv, pvar = mu_h, var_y

            wk = wh * max(1e-30, lh)
            diff = max(-3.8 * sig_y, min(3.8 * sig_y, pv - mu_h))
            k0 = c0 / var_y
            k1 = c1 / var_y
            fvk = fv0 + k0 * diff
            mk = m0 + k1 * diff
            red = max(0.0, min(0.995, 1.0 - pvar / var_y))
            p00k = max(0.02, p00 - red * k0 * c0)
            p01k = p01 - red * k0 * c1
            p11k = max(2.0, p11 - red * k1 * c1)

            w_tot += wk
            fv_acc += wk * fvk
            m_acc += wk * mk
            s2_acc += wk * ((pv - mu_h) ** 2 + pvar - var_state_h)
            nodes_out.append((wk, fvk, mk, p00k, p01k, p11k))

        inv_w = 1.0 / w_tot
        fv_new = fv_acc * inv_w
        m_new = m_acc * inv_w
        np00 = 0.0
        np01 = 0.0
        np11 = 0.0
        for wk, fvk, mk, p00k, p01k, p11k in nodes_out:
            pi = wk * inv_w
            dfv = fvk - fv_new
            dm = mk - m_new
            np00 += pi * (p00k + dfv * dfv)
            np01 += pi * (p01k + dfv * dm)
            np11 += pi * (p11k + dm * dm)

        self.fv = fv_new
        self.m = m_new
        self.p00 = max(0.02, np00)
        self.p01 = np01
        self.p11 = max(2.0, np11)

        ns0, ns1 = api.s_range
        clamped_s2 = min(ns1 * ns1 * 1.1, max(ns0 * ns0 * 0.85, s2_acc * inv_w))
        self.s_var = 0.996 * self.s_var + 0.004 * clamped_s2

        b0, b1 = api.b_range
        b_sample = min(b1 * b1 * 1.15, max(b0 * b0 * 0.85, m_new * m_new + np11))
        self.b_var = 0.9992 * self.b_var + 0.0008 * b_sample

    def on_step(self, api):
        if not self.inited:
            self._init_from_api(api)

        self._update_filter(api)

        pmin = api.price_min
        pmax = api.price_max
        qmin = api.qty_min
        qmax = api.qty_max
        tau = api.T - api.step + 1

        if api.step == 1:
            mid0 = int(round(self.fv))
            self.prev_raw_anchor = self.fv
            ops1 = []
            for idx_l, q_l in enumerate((38, 32, 28, 26, 26, 26, 26, 26, 26, 26)):
                bp = mid0 - 2 - idx_l
                ap = mid0 + 2 + idx_l
                if pmin <= bp <= pmax:
                    ops1.append(api.buy(bp, min(qmax, q_l)))
                if pmin <= ap <= pmax:
                    ops1.append(api.sell(ap, min(qmax, q_l)))
            return ops1

        mine = api.my_orders()
        my_oids = mine.order_id.tolist()
        my_sides = mine.side.tolist()
        my_pxs = mine.price.tolist()
        my_rems = mine.remaining.tolist()
        my_ahead = mine.lots_ahead.tolist()

        my_front_bid = {}
        my_front_ask = {}
        for sd, px, rem, la in zip(my_sides, my_pxs, my_rems, my_ahead):
            if rem <= 0:
                continue
            if sd == 1:
                prev = my_front_bid.get(px)
                if prev is None or la < prev:
                    my_front_bid[px] = la
            else:
                prev = my_front_ask.get(px)
                if prev is None or la < prev:
                    my_front_ask[px] = la

        rbook = api.book(k=20, exclude_mine=True)
        riv_bids = list(zip(rbook.bid_px.tolist(), rbook.bid_lots.tolist()))
        riv_asks = list(zip(rbook.ask_px.tolist(), rbook.ask_lots.tolist()))

        fv_est = self.fv
        sig_unc = math.sqrt(self.p00)
        s_est = math.sqrt(self.s_var)

        mkt_wmid = None
        mkt_deep = None
        book_qual = 0.0
        if riv_bids and riv_asks:
            pre_sp = riv_asks[0][0] - riv_bids[0][0]
            if 0 < pre_sp <= max(14, int(0.42 * s_est)):
                target_d = max(50, int(4.2 * self.qbar_est))
                cb, swb = 0, 0.0
                for bp, bl in riv_bids:
                    tk = min(bl, target_d - cb)
                    swb += bp * tk
                    cb += tk
                    if cb >= target_d:
                        break
                ca, swa = 0, 0.0
                for ap, al in riv_asks:
                    tk = min(al, target_d - ca)
                    swa += ap * tk
                    ca += tk
                    if ca >= target_d:
                        break
                min_d = max(16, int(1.05 * self.qbar_est))
                if cb >= min_d and ca >= min_d:
                    mkt_wmid = 0.5 * (swb / cb + swa / ca)

                # Top-excluded deep rival consensus so one skewed top-of-book rival never shifts anchor or blocks sniping
                skip_d = max(24, int(1.8 * self.qbar_est))
                deep_d = max(68, int(5.2 * self.qbar_est))
                sb_rem, db_c, db_s = skip_d, 0, 0.0
                for bp, bl in riv_bids:
                    if sb_rem >= bl:
                        sb_rem -= bl
                        continue
                    avail = bl - sb_rem
                    sb_rem = 0
                    tk = min(avail, deep_d - db_c)
                    db_s += bp * tk
                    db_c += tk
                    if db_c >= deep_d:
                        break
                sa_rem, da_c, da_s = skip_d, 0, 0.0
                for ap, al in riv_asks:
                    if sa_rem >= al:
                        sa_rem -= al
                        continue
                    avail = al - sa_rem
                    sa_rem = 0
                    tk = min(avail, deep_d - da_c)
                    da_s += ap * tk
                    da_c += tk
                    if da_c >= deep_d:
                        break
                if db_c >= min_d and da_c >= min_d:
                    mkt_deep = 0.5 * (db_s / db_c + da_s / da_c)
                    sp_q = max(0.0, min(1.0, (10.5 - pre_sp) / 6.5))
                    dp_q = min(1.0, min(db_c, da_c) / float(deep_d))
                    book_qual = sp_q * dp_q

        pos = api.position
        eq_est = api.cash + pos * fv_est
        init_floor = float(api.initial_cash - api.score_floor)
        cush_floor = max(3000.0, eq_est - float(api.score_floor))
        if cush_floor < init_floor:
            w_ratio = max(0.14, (cush_floor / init_floor) ** 2.10)
            cap_base = 425.0
        else:
            w_ratio = min(2.45, (cush_floor / init_floor) ** 0.76)
            cap_base = 475.0

        cush_bust = max(400.0, eq_est - float(api.bust_level))
        hard_bust_cap = max(16, int(cush_bust / (2.8 * sig_unc + 52.0)))
        q_pos_scale = min(1.18, max(0.84, (self.qbar_est / 10.0) ** 0.25))
        max_pos = max(18, min(940, hard_bust_cap, int(cap_base * q_pos_scale * w_ratio)))

        tau_scale = 1.0
        if tau < 1100:
            tau_scale = 1.0 + 1.45 * ((1100 - tau) / 1100.0) ** 1.45
        eff_scale = max(0.85, min(1.22, (s_est / 31.0) ** 0.35))
        skew_k = (0.0046 / eff_scale) * tau_scale / max(0.16, w_ratio ** 0.92)

        m_eff = self.m / (1.0 + abs(self.m) / 360.0)
        eod_m_fade = min(1.0, tau / 1000.0)
        raw_anchor = fv_est + (0.23 * eod_m_fade) * m_eff
        step_jump = max(-4.2, min(4.2, raw_anchor - self.prev_raw_anchor))
        self.prev_raw_anchor = raw_anchor

        mkt_fresh = None
        deep_fresh = None
        if mkt_wmid is not None:
            mkt_fresh = mkt_wmid + 0.65 * step_jump
            deep_fresh = (mkt_deep + 0.65 * step_jump) if mkt_deep is not None else mkt_fresh
            ref_mkt = 0.28 * mkt_fresh + 0.72 * deep_fresh
            delta_m = ref_mkt - raw_anchor
            w_base = 0.34 + 0.44 * book_qual
            if tau < 900:
                w_base *= 0.35 + 0.65 * (tau / 900.0)
            s_dev = max(6.2, min(10.0, 1.35 * sig_unc + 0.08 * s_est))
            u_dev = delta_m / s_dev
            q_anchor = raw_anchor + (w_base * delta_m) / (1.0 + 0.42 * u_dev * u_dev)
        else:
            q_anchor = raw_anchor

        def calc_skew(q_pos):
            u = max(-1.35, min(1.35, q_pos / float(max_pos)))
            return skew_k * q_pos * (1.0 + 0.90 * u * u)

        max_ioc_sk = 4.2 + 0.07 * s_est

        def tak_price(q_pos):
            sk = max(-max_ioc_sk, min(max_ioc_sk, calc_skew(q_pos)))
            return q_anchor - sk

        size_mult = min(1.75, w_ratio ** 0.62) if w_ratio >= 1.0 else max(0.18, w_ratio ** 0.96)
        q_base = max(6, min(56, int(round((11.5 + 1.55 * self.qbar_est) * size_mult))))
        lad_frac = 0.76 if eq_est >= 96000.0 else (0.48 + 0.28 * max(0.0, (eq_est - 82000.0) / 14000.0))
        side_ladder_cap = max(
            16,
            min(480, max(qmin, int(lad_frac * max_pos))),
        )
        base_qty = max(12, min(64, int(round(1.38 * q_base))))
        def_pad = 0.52 * max(0.0, min(1.0, (96000.0 - eq_est) / 34000.0))

        # 1. Dual-guarded (deep-consensus + fundamental-bounded) tight sniper & unwind IOCs
        max_agg = api.max_aggressive_lots
        ioc_edge = 0.45 + 0.48 * def_pad
        close_edge = 0.30 + 0.38 * def_pad
        fund_tol = max(1.8, min(4.6, 0.85 * sig_unc + 0.03 * s_est)) - 0.6 * def_pad
        ioc_open_cap = min(92, int(round(68.0 * min(1.35, max(0.40, w_ratio ** 0.60)))))
        ioc_ops = []

        lead_q = min(18, int(0.04 * max_pos))
        ib_open = min(pmax, int(math.floor(tak_price(pos + lead_q) - ioc_edge)))
        fund_cap_b = int(math.floor(raw_anchor + fund_tol))
        if deep_fresh is not None:
            guard_b = min(fund_cap_b, int(math.floor(deep_fresh - 0.20)))
            if tau < 900:
                fv_disloc_b = int(math.floor(fv_est - 1.35 * sig_unc))
                if fv_disloc_b > guard_b:
                    guard_b = min(fund_cap_b, fv_disloc_b, int(math.floor(deep_fresh + 1.50)))
            ib_open = min(ib_open, guard_b)
        else:
            ib_open = min(ib_open, int(math.floor(raw_anchor - 0.85)))

        if max_pos < 180 and pos >= 0:
            open_buy_room = max(0, max_pos - pos - min(base_qty, max(0, max_pos - pos)))
        else:
            open_buy_room = max(0, int(0.90 * max_pos) - pos)
        q_ib_open = min(qmax, ioc_open_cap, max_agg, open_buy_room)

        ib_px = -1
        q_ib = 0
        if pos < -30:
            q_close = min(qmax, 92, max_agg, -pos)
            ib_close = min(pmax, int(math.floor(tak_price(pos + 0.5 * q_close) - close_edge)))
            ib_close = min(ib_close, int(math.floor(raw_anchor + fund_tol + 2.2)))
            if deep_fresh is not None:
                ib_close = min(ib_close, int(math.floor(max(q_anchor, deep_fresh) + 0.45)))
            if ib_close > ib_open and q_close >= qmin:
                ib_px = ib_close
                q_ib = q_close
            else:
                ib_px = ib_open
                q_ib = max(q_close, q_ib_open)
        else:
            ib_px = ib_open
            q_ib = q_ib_open

        vis_bought = 0
        if q_ib >= qmin and pmin <= ib_px <= pmax:
            ioc_ops.append((1, ib_px, q_ib))
            vis_bought = min(q_ib, sum(al for ap, al in riv_asks if ap <= ib_px))

        ia_open = max(pmin, int(math.ceil(tak_price(pos - lead_q) + ioc_edge)))
        fund_cap_a = int(math.ceil(raw_anchor - fund_tol))
        if deep_fresh is not None:
            guard_a = max(fund_cap_a, int(math.ceil(deep_fresh + 0.20)))
            if tau < 900:
                fv_disloc_a = int(math.ceil(fv_est + 1.35 * sig_unc))
                if fv_disloc_a < guard_a:
                    guard_a = max(fund_cap_a, fv_disloc_a, int(math.ceil(deep_fresh - 1.50)))
            ia_open = max(ia_open, guard_a)
        else:
            ia_open = max(ia_open, int(math.ceil(raw_anchor + 0.85)))

        if max_pos < 180 and pos <= 0:
            open_sell_room = max(0, max_pos + pos - min(base_qty, max(0, max_pos + pos)))
        else:
            open_sell_room = max(0, int(0.90 * max_pos) + pos)
        q_ia_open = min(qmax, ioc_open_cap, max_agg, open_sell_room)

        ia_px = -1
        q_ia = 0
        if pos > 30:
            q_close = min(qmax, 92, max_agg, pos)
            ia_close = max(pmin, int(math.ceil(tak_price(pos - 0.5 * q_close) + close_edge)))
            ia_close = max(ia_close, int(math.ceil(raw_anchor - fund_tol - 2.2)))
            if deep_fresh is not None:
                ia_close = max(ia_close, int(math.ceil(min(q_anchor, deep_fresh) - 0.45)))
            if ia_close < ia_open and q_close >= qmin:
                ia_px = ia_close
                q_ia = q_close
            else:
                ia_px = ia_open
                q_ia = max(q_close, q_ia_open)
        else:
            ia_px = ia_open
            q_ia = q_ia_open

        if ioc_ops and q_ia >= qmin and ia_px <= ib_px:
            mid_ioc = tak_price(pos)
            ib_px = int(math.floor(mid_ioc - 0.55))
            ia_px = int(math.ceil(mid_ioc + 0.55))
            if ia_px <= ib_px:
                ia_px = ib_px + 1
            ioc_ops[0] = (1, ib_px, q_ib)
            vis_bought = min(q_ib, sum(al for ap, al in riv_asks if ap <= ib_px))

        vis_sold = 0
        if q_ia >= qmin and pmin <= ia_px <= pmax:
            ioc_ops.append((-1, ia_px, q_ia))
            vis_sold = min(q_ia, sum(bl for bp, bl in riv_bids if bp >= ia_px))

        if vis_bought > 0:
            rem_v = vis_bought
            new_asks = []
            for ap, al in riv_asks:
                if ap <= ib_px and rem_v > 0:
                    take = min(al, rem_v)
                    rem_v -= take
                    if al - take > 0:
                        new_asks.append((ap, al - take))
                else:
                    new_asks.append((ap, al))
            riv_asks = new_asks

        if vis_sold > 0:
            rem_v = vis_sold
            new_bids = []
            for bp, bl in riv_bids:
                if bp >= ia_px and rem_v > 0:
                    take = min(bl, rem_v)
                    rem_v -= take
                    if bl - take > 0:
                        new_bids.append((bp, bl - take))
                else:
                    new_bids.append((bp, bl))
            riv_bids = new_bids

        # 2. Competitive 3-tick BBO + solo-BBO queue retention + 12-rung passive ladder
        pos_est = pos + vis_bought - vis_sold
        r_center = q_anchor - calc_skew(pos_est)
        inv_pad = min(0.24, 0.24 * (abs(pos_est) / max(60.0, 0.28 * max_pos)))
        d_base = max(1.03, 0.008 * s_est + 0.062 * sig_unc) + def_pad
        d_bid = d_base + (inv_pad if pos_est > 45 else 0.0)
        d_ask = d_base + (inv_pad if pos_est < -45 else 0.0)
        mono_extra = max(0.45, 0.015 * s_est)

        min_ask = int(math.ceil(r_center + d_ask))
        max_bid = int(math.floor(r_center - d_bid))

        other_best_bid = riv_bids[0][0] if riv_bids else None
        other_best_ask = riv_asks[0][0] if riv_asks else None

        if other_best_ask is not None and max_bid >= other_best_ask:
            max_bid = other_best_ask - 1
        if other_best_bid is not None and min_ask <= other_best_bid:
            min_ask = other_best_bid + 1
        if max_bid >= min_ask:
            mid_i = int(round(r_center))
            max_bid = mid_i - 1
            min_ask = mid_i + 1

        comp_thresh = max(4, int(0.42 * self.qbar_est))

        a_default = max(min_ask, int(round(r_center + d_ask + mono_extra)))
        a1 = a_default
        riv_ask_map = dict(riv_asks)
        cand_asks = sorted(set(riv_ask_map.keys()) | {px for px in my_front_ask if min_ask <= px <= a_default})
        cum = 0
        for ap in cand_asks:
            if ap > a_default:
                break
            my_la = my_front_ask.get(ap)
            if my_la is not None and ap >= min_ask and cum + my_la < comp_thresh:
                a1 = ap
                break
            cum += riv_ask_map.get(ap, 0)
            if cum >= comp_thresh:
                cand_a = max(min_ask, ap - 1)
                if cand_a < a1:
                    a1 = cand_a
                break

        b_default = min(max_bid, int(round(r_center - d_bid - mono_extra)))
        b1 = b_default
        riv_bid_map = dict(riv_bids)
        cand_bids = sorted(set(riv_bid_map.keys()) | {px for px in my_front_bid if b_default <= px <= max_bid}, reverse=True)
        cum = 0
        for bp in cand_bids:
            if bp < b_default:
                break
            my_la = my_front_bid.get(bp)
            if my_la is not None and bp <= max_bid and cum + my_la < comp_thresh:
                b1 = bp
                break
            cum += riv_bid_map.get(bp, 0)
            if cum >= comp_thresh:
                cand_b = min(max_bid, bp + 1)
                if cand_b > b1:
                    b1 = cand_b
                break

        if eq_est < 86000.0:
            if pos_est < -35:
                b_mults = (1.60, 1.25, 1.15, 1.00)
                a_mults = (1.10, 1.00, 1.00, 1.00)
            elif pos_est > 35:
                b_mults = (1.10, 1.00, 1.00, 1.00)
                a_mults = (1.60, 1.25, 1.15, 1.00)
            else:
                b_mults = (1.35, 1.15, 1.05, 1.00)
                a_mults = (1.35, 1.15, 1.05, 1.00)
        elif pos_est < -60:
            b_mults = (1.60, 1.25, 1.10, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00)
            a_mults = (1.10, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00)
        elif pos_est > 60:
            b_mults = (1.10, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00)
            a_mults = (1.60, 1.25, 1.10, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00)
        else:
            b_mults = (1.38, 1.15, 1.05, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00)
            a_mults = (1.38, 1.15, 1.05, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00)

        rem_buy = min(side_ladder_cap, max(0, max_pos - pos_est))
        rem_sell = min(side_ladder_cap, max(0, max_pos + pos_est))

        want_bid = {}
        if rem_buy >= qmin:
            alloc = 0
            for idx_l, mult_l in enumerate(b_mults):
                px_l = b1 - idx_l
                if px_l < pmin or px_l > pmax:
                    continue
                q_l = min(qmax, rem_buy - alloc, int(round(mult_l * q_base)))
                if q_l >= qmin:
                    want_bid[px_l] = q_l
                    alloc += q_l
                if alloc >= rem_buy:
                    break

        want_ask = {}
        if rem_sell >= qmin:
            alloc = 0
            for idx_l, mult_l in enumerate(a_mults):
                px_l = a1 + idx_l
                if px_l < pmin or px_l > pmax:
                    continue
                q_l = min(qmax, rem_sell - alloc, int(round(mult_l * q_base)))
                if q_l >= qmin:
                    want_ask[px_l] = q_l
                    alloc += q_l
                if alloc >= rem_sell:
                    break

        max_ioc_buy = max((ap for sd, ap, _ in ioc_ops if sd == 1), default=-1)
        min_ioc_sell = min((bp for sd, bp, _ in ioc_ops if sd == -1), default=10**9)

        ops = []
        kept_bids = {}
        kept_asks = {}
        for oid, sd, px, rem in zip(my_oids, my_sides, my_pxs, my_rems):
            if sd == 1:
                if px not in want_bid or px >= min_ioc_sell:
                    ops.append(api.cancel(oid))
                else:
                    kept_bids.setdefault(px, []).append((oid, rem))
            else:
                if px not in want_ask or px <= max_ioc_buy:
                    ops.append(api.cancel(oid))
                else:
                    kept_asks.setdefault(px, []).append((oid, rem))

        for sd, px, q in ioc_ops:
            ops.append(api.buy_ioc(px, q) if sd == 1 else api.sell_ioc(px, q))

        active_orders = sum(len(v) for v in kept_bids.values()) + sum(len(v) for v in kept_asks.values())
        new_orders = []

        kept_bid_tot = sum(r for grp in kept_bids.values() for _, r in grp)
        bid_cap_tight = kept_bid_tot > rem_buy

        for px, wq in want_bid.items():
            grp = kept_bids.get(px, [])
            cur_q = sum(r for _, r in grp)
            hi_tol = wq if bid_cap_tight else max(wq + 10, int(1.85 * wq))
            if cur_q > hi_tol:
                excess = cur_q - wq
                for oid, r in reversed(grp):
                    if excess <= 0:
                        break
                    if r <= excess:
                        ops.append(api.cancel(oid))
                        active_orders -= 1
                        excess -= r
                    else:
                        ops.append(api.amend(oid, r - excess))
                        excess = 0
            elif cur_q == 0 or cur_q < max(qmin, int(0.55 * wq)):
                diff = wq - cur_q
                if diff >= qmin:
                    new_orders.append((1, px, min(qmax, diff)))

        kept_ask_tot = sum(r for grp in kept_asks.values() for _, r in grp)
        ask_cap_tight = kept_ask_tot > rem_sell

        for px, wq in want_ask.items():
            grp = kept_asks.get(px, [])
            cur_q = sum(r for _, r in grp)
            hi_tol = wq if ask_cap_tight else max(wq + 10, int(1.85 * wq))
            if cur_q > hi_tol:
                excess = cur_q - wq
                for oid, r in reversed(grp):
                    if excess <= 0:
                        break
                    if r <= excess:
                        ops.append(api.cancel(oid))
                        active_orders -= 1
                        excess -= r
                    else:
                        ops.append(api.amend(oid, r - excess))
                        excess = 0
            elif cur_q == 0 or cur_q < max(qmin, int(0.55 * wq)):
                diff = wq - cur_q
                if diff >= qmin:
                    new_orders.append((-1, px, min(qmax, diff)))

        max_rest = api.max_resting
        max_ops = api.max_ops
        for sd, px, q in new_orders:
            if active_orders >= max_rest or len(ops) >= max_ops or q < qmin:
                break
            ops.append(api.buy(px, q) if sd == 1 else api.sell(px, q))
            active_orders += 1

        return ops[:max_ops]
