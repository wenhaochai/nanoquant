"""Exact 2D Ex-Gaussian Bayesian grid filter for (FV, mood) and regime parameters.
Tracks posterior over (sigma, s, b, D) using exact trade and no-trade likelihoods.
Optional soft book-consensus anchoring aligns quotes with live resting liquidity.
Uses smooth CRRA skew, tight IOCs, and a 23-level FIFO passive ladder from api.
"""

import math
import numpy as np
from scipy.special import ndtr


def _emg_sf(x, s, u):
    """Exact P(s*Z + u*H > x) for Z~N(0,1), H~Exp(1), arbitrary sign of u."""
    s = float(s)
    u = float(u)
    if abs(u) < 1e-6:
        return ndtr(-x / s)
    if u > 0.0:
        lam = 1.0 / u
        t1 = ndtr(-x / s)
        arg = 0.5 * (lam * s) ** 2 - lam * x
        z = (x - lam * s * s) / s
        t2 = np.zeros_like(x, dtype=np.float64)
        m = arg < 50.0
        if np.any(m):
            t2[m] = np.exp(arg[m]) * ndtr(z[m])
        hi = ~m
        if np.any(hi):
            zh = z[hi]
            t2[hi] = np.where(
                zh > -5.0,
                1.0,
                np.exp(-0.5 * (x[hi] / s) ** 2)
                / (np.sqrt(2.0 * np.pi) * np.maximum(-zh, 1e-6)),
            )
        return np.clip(t1 + t2, 1e-9, 1.0 - 1e-9)
    return 1.0 - _emg_sf(-x, s, -u)


class Bot:
    def __init__(self, params=None):
        p = params or {}
        self.alpha_u = float(p.get("alpha_u", 0.25))
        self.book_w = float(p.get("book_w", 0.0))
        self.tau_num = float(p.get("tau_num", 7500.0))
        self.tau_exp = float(p.get("tau_exp", 0.90))
        self.skew_cap = float(p.get("skew_cap", 40.0))
        self.n_levels = int(p.get("n_levels", 23))
        self.lvl_mult = float(p.get("lvl_mult", 4.8))
        self.lvl_cap = int(p.get("lvl_cap", 90))
        self.ioc_half = float(p.get("ioc_half", 0.70))
        self.ioc_t1_frac = float(p.get("ioc_t1_frac", 1.0))
        self.pass_gap = int(p.get("pass_gap", 1))
        self.pos_cush_k = float(p.get("pos_cush_k", 1.0))

        self.Nf = 65
        self.df = 2.0
        self.f_rel = (np.arange(self.Nf) - self.Nf // 2) * self.df
        self.f_idx_offsets = np.round(self.f_rel).astype(np.int32)
        self.Nm = 19
        self.m_grid = np.linspace(-3.6, 3.6, self.Nm)
        self.dm = float(self.m_grid[1] - self.m_grid[0])

        self.x_min = -400
        self.x_max = 400
        self.x_tab = np.arange(self.x_min, self.x_max + 1, dtype=np.float64)
        self.n_tab = self.x_max - self.x_min

        self._built_ranges = None
        self._build_models((0.5, 1.0), (20.0, 50.0), (10.0, 30.0), (200.0, 1000.0))

        self.inited = False
        self.f_center = 1000.0
        self.f_hat = 1000.0
        self.u_hat = 0.0
        self.sig_hat = 0.71
        self.s_hat = 32.0
        self.b_hat = 17.0
        self.D_hat = 450.0
        self.qbar_lo = 5.0
        self.qbar_hi = 20.0
        self.qbar_hat = 10.0
        self.qb_sum = 200.0
        self.qb_cnt = 20.0
        self.prev_bid = 999
        self.prev_ask = 1001

    def _build_models(self, sig_rng, s_rng, b_rng, D_rng):
        key = (
            round(float(sig_rng[0]), 6), round(float(sig_rng[1]), 6),
            round(float(s_rng[0]), 6), round(float(s_rng[1]), 6),
            round(float(b_rng[0]), 6), round(float(b_rng[1]), 6),
            round(float(D_rng[0]), 6), round(float(D_rng[1]), 6),
        )
        if self._built_ranges == key:
            return
        self._built_ranges = key

        def log_pts(rng):
            lo, hi = float(rng[0]), float(rng[1])
            return (lo * (hi / lo) ** 0.25, lo * (hi / lo) ** 0.75)

        models = [
            (sg, sv, bv, dv)
            for sg in log_pts(sig_rng)
            for sv in log_pts(s_rng)
            for bv in log_pts(b_rng)
            for dv in log_pts(D_rng)
        ]
        self.M = len(models)
        self.m_sigs = np.array([m[0] for m in models], dtype=np.float64)
        self.m_ss = np.array([m[1] for m in models], dtype=np.float64)
        self.m_bs = np.array([m[2] for m in models], dtype=np.float64)
        self.m_Ds = np.array([m[3] for m in models], dtype=np.float64)

        self.sf_tabs = np.empty((self.M, len(self.x_tab), self.Nm), dtype=np.float64)
        self.cdf_tabs = np.empty_like(self.sf_tabs)
        self.p_hops = np.empty((self.M, 1, 1), dtype=np.float64)
        self.p_stays = np.empty((self.M, 1, 1), dtype=np.float64)
        self.Tms = np.empty((self.M, self.Nm, self.Nm), dtype=np.float64)
        self.u_grids = np.empty((self.M, self.Nm), dtype=np.float64)

        cache = {}
        for k, (sg, sv, bv, dv) in enumerate(models):
            sb_key = (round(sv, 6), round(bv, 6))
            if sb_key not in cache:
                sf = np.empty((len(self.x_tab), self.Nm), dtype=np.float64)
                for j, mv in enumerate(self.m_grid):
                    sf[:, j] = _emg_sf(self.x_tab, sv, bv * mv)
                cache[sb_key] = sf
            self.sf_tabs[k] = cache[sb_key]
            self.cdf_tabs[k] = 1.0 - cache[sb_key]
            self.u_grids[k] = bv * self.m_grid

            ph = min(0.45, 0.5 * (sg / self.df) ** 2)
            self.p_hops[k, 0, 0] = ph
            self.p_stays[k, 0, 0] = 1.0 - 2.0 * ph

            rho = 1.0 - 2.0 / dv
            var_m = max(1e-6, 1.0 - rho * rho)
            Tm = np.zeros((self.Nm, self.Nm), dtype=np.float64)
            for i in range(self.Nm):
                drift = (rho - 1.0) * self.m_grid[i]
                v = var_m + drift * drift
                pu = max(0.0, 0.5 * (v / (self.dm * self.dm) + drift / self.dm))
                pd = max(0.0, 0.5 * (v / (self.dm * self.dm) - drift / self.dm))
                if i == 0:
                    pd = 0.0
                if i == self.Nm - 1:
                    pu = 0.0
                ps = max(0.0, 1.0 - pu - pd)
                tot = pu + pd + ps
                Tm[i, i] = ps / tot
                if i > 0:
                    Tm[i, i - 1] = pd / tot
                if i < self.Nm - 1:
                    Tm[i, i + 1] = pu / tot
            self.Tms[k] = Tm

        pf0 = np.exp(-0.5 * (self.f_rel / 2.0) ** 2)
        pf0 /= pf0.sum()
        pm0 = np.exp(-0.5 * self.m_grid ** 2)
        pm0 /= pm0.sum()
        self.P0 = np.outer(pf0, pm0)
        self.P = np.broadcast_to(self.P0, (self.M, self.Nf, self.Nm)).copy()
        self.logw = np.zeros(self.M, dtype=np.float64)

    def _init_from_api(self, api):
        sig_rng = api.sigma_range
        s_rng = api.s_range
        b_rng = api.b_range
        D_rng = api.D_range
        qb_rng = api.qbar_range
        self._build_models(sig_rng, s_rng, b_rng, D_rng)

        fv0 = float(api.fv0)
        self.f_center = float(round(fv0 / self.df) * self.df)
        self.f_hat = fv0
        self.u_hat = 0.0
        self.sig_hat = math.sqrt(float(sig_rng[0]) * float(sig_rng[1]))
        self.s_hat = math.sqrt(float(s_rng[0]) * float(s_rng[1]))
        self.b_hat = math.sqrt(float(b_rng[0]) * float(b_rng[1]))
        self.D_hat = math.sqrt(float(D_rng[0]) * float(D_rng[1]))
        self.qbar_lo = float(qb_rng[0])
        self.qbar_hi = float(qb_rng[1])
        prior_qb = math.sqrt(self.qbar_lo * self.qbar_hi)
        self.qbar_hat = prior_qb
        self.qb_sum = 20.0 * prior_qb
        self.qb_cnt = 20.0
        self.prev_bid = int(api.fv0) - 1
        self.prev_ask = int(api.fv0) + 1
        self.inited = True

    def _update_filter(self, api):
        tr = api.new_trades()
        n_tr = len(tr.step)
        my_tr = api.new_my_trades()
        my_agg_n = 0
        if len(my_tr.step) > 0:
            for ag in my_tr.aggressive:
                if ag:
                    my_agg_n += 1

        obs_sd = 0
        obs_px = 0
        npc_qty = 0
        if n_tr > 0 and n_tr > my_agg_n:
            tr_sides = tr.side
            tr_prices = tr.price
            tr_qtys = tr.qty
            sd = int(tr_sides[-1])
            px0 = int(tr_prices[-1])
            q_run = int(tr_qtys[-1])
            j = n_tr - 2
            while j >= 0 and int(tr_sides[j]) == sd:
                px0 = int(tr_prices[j])
                q_run += int(tr_qtys[j])
                j -= 1
            obs_sd = sd
            obs_px = px0
            npc_qty = q_run

        if npc_qty > 0:
            npc_cap = int(api.npc_max_lots)
            q_obs = max(0.5, float(npc_qty) - 0.5) if npc_qty < npc_cap else float(npc_cap) + self.qbar_hat
            self.qb_sum += q_obs
            self.qb_cnt += 1.0
            self.qbar_hat = max(self.qbar_lo, min(self.qbar_hi, self.qb_sum / self.qb_cnt))

        if obs_sd == 1:
            idx = int(obs_px - self.f_center) - self.f_idx_offsets - self.x_min
            np.clip(idx, 0, self.n_tab, out=idx)
            self.P *= self.sf_tabs[:, idx, :]
        elif obs_sd == -1:
            idx = int(obs_px - self.f_center) - self.f_idx_offsets - self.x_min
            np.clip(idx, 0, self.n_tab, out=idx)
            self.P *= self.cdf_tabs[:, idx, :]
        else:
            bb = api.best_bid if api.best_bid is not None else self.prev_bid
            ba = api.best_ask if api.best_ask is not None else self.prev_ask
            if ba > bb:
                ib = int(bb - self.f_center) - self.f_idx_offsets - self.x_min
                ia = int(ba - self.f_center) - self.f_idx_offsets - self.x_min
                np.clip(ib, 0, self.n_tab, out=ib)
                np.clip(ia, 0, self.n_tab, out=ia)
                like = self.sf_tabs[:, ib, :] - self.sf_tabs[:, ia, :]
                np.maximum(like, 1e-6, out=like)
                self.P *= like

        tots = self.P.sum(axis=(1, 2))
        self.logw += np.log(np.maximum(tots, 1e-12))
        self.logw -= self.logw.max()
        np.maximum(self.logw, -20.0, out=self.logw)
        w = np.exp(self.logw)
        w /= w.sum()

        bad = tots <= 1e-30
        if np.any(bad):
            self.P[bad] = self.P0
            tots = np.where(bad, 1.0, tots)
        self.P /= tots[:, None, None]

        f_mean_rel = float(w @ (self.P.sum(axis=2) @ self.f_rel))
        if f_mean_rel >= self.df:
            sh = int(f_mean_rel // self.df)
            if sh < self.Nf - 2:
                self.f_center += sh * self.df
                Pn = np.zeros_like(self.P)
                Pn[:, :-sh, :] = self.P[:, sh:, :]
                self.P = Pn
                t2 = self.P.sum(axis=(1, 2))
                bad2 = t2 <= 1e-30
                if np.any(bad2):
                    self.P[bad2] = self.P0
                    t2 = np.where(bad2, 1.0, t2)
                self.P /= t2[:, None, None]
        elif f_mean_rel <= -self.df:
            sh = int((-f_mean_rel) // self.df)
            if sh < self.Nf - 2:
                self.f_center -= sh * self.df
                Pn = np.zeros_like(self.P)
                Pn[:, sh:, :] = self.P[:, :-sh, :]
                self.P = Pn
                t2 = self.P.sum(axis=(1, 2))
                bad2 = t2 <= 1e-30
                if np.any(bad2):
                    self.P[bad2] = self.P0
                    t2 = np.where(bad2, 1.0, t2)
                self.P /= t2[:, None, None]

        Pd = self.p_stays * self.P
        Pd[:, 1:, :] += self.p_hops * self.P[:, :-1, :]
        Pd[:, :-1, :] += self.p_hops * self.P[:, 1:, :]
        Pd[:, 0, :] += self.p_hops[:, 0, :] * self.P[:, 0, :]
        Pd[:, -1, :] += self.p_hops[:, 0, :] * self.P[:, -1, :]
        self.P = Pd @ self.Tms

        self.f_hat = self.f_center + float(w @ (self.P.sum(axis=2) @ self.f_rel))
        self.u_hat = float(w @ np.sum(self.P.sum(axis=1) * self.u_grids, axis=1))
        self.sig_hat = float(w @ self.m_sigs)
        self.s_hat = float(w @ self.m_ss)
        self.b_hat = float(w @ self.m_bs)
        self.D_hat = float(w @ self.m_Ds)

    def on_step(self, api):
        if not self.inited:
            self._init_from_api(api)

        if api.step > 1:
            self._update_filter(api)

        if api.best_bid is not None:
            self.prev_bid = int(api.best_bid)
        if api.best_ask is not None:
            self.prev_ask = int(api.best_ask)

        pos = int(api.position)
        eq = float(api.cash) + float(pos) * self.f_hat
        bust = float(api.bust_level)
        init_cush = max(float(api.initial_cash) - bust, 10000.0)
        gamma = float(api.crra_gamma)
        cushion = max(eq - bust, 3000.0)

        tau = self.tau_num / (max(self.qbar_hat, 4.5) ** self.tau_exp)
        sig2 = self.sig_hat * self.sig_hat
        kappa = (gamma * sig2 * tau) / cushion
        skew = max(-self.skew_cap, min(self.skew_cap, kappa * float(pos)))

        max_pos = int(
            max(
                60.0,
                min(
                    950.0,
                    self.pos_cush_k
                    * (cushion / init_cush)
                    * 420.0
                    * (0.71 / self.sig_hat)
                    * ((self.qbar_hat / 10.0) ** 0.5),
                ),
            )
        )

        val = self.f_hat + self.alpha_u * self.u_hat
        if self.book_w > 0.0:
            ob = api.book(1, exclude_mine=True)
            if len(ob.bid_px) > 0 and len(ob.ask_px) > 0:
                bmid = 0.5 * (float(ob.bid_px[0]) + float(ob.ask_px[0]))
                if abs(bmid - val) < 35.0:
                    val = (1.0 - self.book_w) * val + self.book_w * bmid
        center = val - skew

        p_min = int(api.price_min)
        p_max = int(api.price_max)
        q_max = int(api.qty_max)
        max_agg = int(api.max_aggressive_lots)
        max_rest = int(api.max_resting)
        max_ops = int(api.max_ops)

        ib1 = int(math.floor(center - self.ioc_half))
        ia1 = int(math.ceil(center + self.ioc_half))
        if ib1 >= ia1:
            mid_i = int(round(center))
            ib1 = mid_i - 1
            ia1 = mid_i + 1
        ib1 = max(p_min + 2, min(p_max - 3, ib1))
        ia1 = max(ib1 + 1, min(p_max - 2, ia1))

        buy_room = max(0, max_pos - pos)
        sell_room = max(0, max_pos + pos)

        base_qty = int(max(15, min(q_max, self.lvl_cap, round(self.lvl_mult * self.qbar_hat))))
        lb1 = ib1 - self.pass_gap
        la1 = ia1 + self.pass_gap

        want = {}
        rem_b = max(0, max_pos + 120 - pos)
        if pos < max_pos:
            for i in range(self.n_levels):
                px = lb1 - i
                if px < p_min or rem_b <= 0:
                    break
                q_lv = min(base_qty, rem_b, q_max)
                if q_lv >= 1:
                    want[(api.BUY, px)] = q_lv
                    rem_b -= q_lv

        rem_s = max(0, max_pos + 120 + pos)
        if pos > -max_pos:
            for i in range(self.n_levels):
                px = la1 + i
                if px > p_max or rem_s <= 0:
                    break
                q_lv = min(base_qty, rem_s, q_max)
                if q_lv >= 1:
                    want[(api.SELL, px)] = q_lv
                    rem_s -= q_lv

        mine = api.my_orders()
        ops = []
        have = {}
        n_keep = 0
        for oid, side, price, left in zip(mine.order_id, mine.side, mine.price, mine.remaining):
            sd = int(side)
            px_i = int(price)
            lt = int(left)
            oid_i = int(oid)
            k = (sd, px_i)
            tgt = want.get(k, 0)
            if tgt <= 0 or (sd == api.BUY and px_i >= ia1) or (sd == api.SELL and px_i <= ib1):
                ops.append(api.cancel(oid_i))
            else:
                cur = have.get(k, 0)
                if cur >= tgt:
                    ops.append(api.cancel(oid_i))
                elif cur + lt <= tgt:
                    have[k] = cur + lt
                    n_keep += 1
                else:
                    ops.append(api.amend(oid_i, tgt - cur))
                    have[k] = tgt
                    n_keep += 1

        q_ioc_b = min(max_agg, q_max, buy_room)
        q_ioc_s = min(max_agg, q_max, sell_room)

        def _append_buy_ioc():
            if q_ioc_b > 0:
                if self.ioc_t1_frac >= 0.99:
                    ops.append(api.buy_ioc(ib1, q_ioc_b))
                else:
                    qb1 = max(1, int(round(q_ioc_b * self.ioc_t1_frac)))
                    qb2 = q_ioc_b - qb1
                    ops.append(api.buy_ioc(ib1, min(q_max, qb1)))
                    if qb2 > 0 and ib1 - 1 >= p_min:
                        ops.append(api.buy_ioc(ib1 - 1, min(q_max, qb2)))

        def _append_sell_ioc():
            if q_ioc_s > 0:
                if self.ioc_t1_frac >= 0.99:
                    ops.append(api.sell_ioc(ia1, q_ioc_s))
                else:
                    qs1 = max(1, int(round(q_ioc_s * self.ioc_t1_frac)))
                    qs2 = q_ioc_s - qs1
                    ops.append(api.sell_ioc(ia1, min(q_max, qs1)))
                    if qs2 > 0 and ia1 + 1 <= p_max:
                        ops.append(api.sell_ioc(ia1 + 1, min(q_max, qs2)))

        if pos >= 0:
            _append_sell_ioc()
            _append_buy_ioc()
        else:
            _append_buy_ioc()
            _append_sell_ioc()

        rest_cap = max_rest - 8
        topup_cap = max_rest - 12
        for (sd, px_i), tgt in want.items():
            if len(ops) >= max_ops:
                break
            cur = have.get((sd, px_i), 0)
            if cur == 0:
                if n_keep < rest_cap:
                    ops.append(api.buy(px_i, tgt) if sd == api.BUY else api.sell(px_i, tgt))
                    n_keep += 1
            elif tgt - cur >= max(8, tgt // 3) and n_keep < topup_cap:
                ops.append(api.buy(px_i, tgt - cur) if sd == api.BUY else api.sell(px_i, tgt - cur))
                n_keep += 1

        return ops[:max_ops]
