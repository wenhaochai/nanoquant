"""v04: Neutral-Band Anti-Cascade + Synchronized Green-Porter Reset + Exact Competitive EV + Holding-Time CRRA.

Combines v02's near-monopoly self-play/duel profits with v03's dominant league performance:
1. Neutral-reference cooperation band: measures tight-rival trigger relative to unskewed
   p_coop_neutral with s-scaled tolerance max(8, 0.28*s_hat), preventing inventory-skewed
   copies from falsely triggering competitive wars against each other.
2. Synchronized Green-Porter reset (step % 40 == 0): 1-step coordinated return to p_coop
   so copies instantaneously escape any transient Bertrand collapse in self-play or duel
   at <2.5% cost in cutthroat leagues.
3. Exact queue-adjusted competitive EV (r^A(p) * P(hit) * edge) with min_passive_edge=1.0,
   nonlinear holding-time CRRA inventory control, asymmetric sizing, and precision sniping.
"""

from __future__ import annotations

import math
import numpy as np
from scipy.special import erfc, erfcx

INV_SQRT2 = 1.0 / math.sqrt(2.0)
INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)

_GH1_TUP = (-math.sqrt(3.0), 0.0, math.sqrt(3.0))
_GW1_TUP = (1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0)
_GH1 = np.array(_GH1_TUP, dtype=np.float64)
_GW1 = np.array(_GW1_TUP, dtype=np.float64)
_XI0 = np.array([x for x in _GH1_TUP for _ in _GH1_TUP], dtype=np.float64)[None, :]
_XI1 = np.array([y for _ in _GH1_TUP for y in _GH1_TUP], dtype=np.float64)[None, :]
_GW = np.array([wx * wy for wx in _GW1_TUP for wy in _GW1_TUP], dtype=np.float64)[None, :]

_UNIT_16 = np.linspace(0.0, 1.0, 16, dtype=np.float64)
_FINE_OFF_M = np.arange(-4, 5, dtype=np.float64)
_FINE_OFF_FA = np.arange(-6, 3, dtype=np.float64)
_FINE_OFF_FB = np.arange(6, -3, -1, dtype=np.float64)


def _emg_surv(p: float | np.ndarray, F: np.ndarray, L: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Exact overflow-free P(F + s*Z + L*H > p) for Z ~ N(0,1), H ~ Exp(1), s > 0."""
    u = (p - F) / s
    absL = np.abs(L)
    small = absL < 1e-4 * s
    pos = L > 0.0
    u_eff = np.where(pos, u, -u)
    inv_a = s / np.where(small, 1.0, absL)
    t = (inv_a - u_eff) * INV_SQRT2
    ex = np.minimum(-u_eff * inv_a + 0.5 * inv_a * inv_a, 0.0)
    gauss_half = 0.5 * np.exp(np.maximum(-0.5 * u_eff * u_eff, -700.0))
    term2 = np.where(
        t >= 0.0,
        gauss_half * erfcx(np.maximum(t, 0.0)),
        np.exp(ex) - gauss_half * erfcx(np.maximum(-t, 0.0)),
    )
    surv_pos = 0.5 * erfc(u_eff * INV_SQRT2) + term2
    res = np.where(small, 0.5 * erfc(u * INV_SQRT2), np.where(pos, surv_pos, 1.0 - surv_pos))
    return np.minimum(np.maximum(res, 0.0), 1.0)


def _emg_surv_pdf(
    p: np.ndarray, F: np.ndarray, L: np.ndarray, s: float
) -> tuple[np.ndarray, np.ndarray]:
    """Exact overflow-free EMG survival P(V > p) and density f_V(p) for scalar s > 0."""
    inv_s = 1.0 / s
    u = (p - F) * inv_s
    absL = np.abs(L)
    small = absL < 1e-4 * s
    pos = L > 0.0
    u_eff = np.where(pos, u, -u)
    safeL = np.where(small, 1.0, absL)
    inv_a = s / safeL
    t = (inv_a - u_eff) * INV_SQRT2
    ex = np.minimum(-u_eff * inv_a + 0.5 * inv_a * inv_a, 0.0)
    exp_u2 = np.exp(np.maximum(-0.5 * u_eff * u_eff, -700.0))
    gauss_half = 0.5 * exp_u2
    term2 = np.where(
        t >= 0.0,
        gauss_half * erfcx(np.maximum(t, 0.0)),
        np.exp(ex) - gauss_half * erfcx(np.maximum(-t, 0.0)),
    )
    surv_pos = 0.5 * erfc(u_eff * INV_SQRT2) + term2
    surv = np.where(small, 0.5 * erfc(u * INV_SQRT2), np.where(pos, surv_pos, 1.0 - surv_pos))
    pdf = np.where(small, (INV_SQRT2PI * inv_s) * exp_u2, term2 / safeL)
    return np.minimum(np.maximum(surv, 0.0), 1.0), np.maximum(pdf, 0.0)


def _log_points(lo: float, hi: float, n: int) -> list[float]:
    llo, lhi = math.log(lo), math.log(hi)
    return [math.exp(llo + (i + 0.5) / n * (lhi - llo)) for i in range(n)]


class Bot:
    def __init__(self, **args):
        self.initialized = False
        self.eps_contam = float(args.get("eps_contam", 0.01))
        self.tau_inv = float(args.get("tau_inv", 700.0))
        self.snipe_z = float(args.get("snipe_z", 0.45))
        self.snipe_min_edge = float(args.get("snipe_min_edge", 3.0))
        self.min_passive_edge = float(args.get("min_passive_edge", 1.0))
        self.coop_frac = float(args.get("coop_frac", 0.92))
        self.reset_period = int(args.get("reset_period", 40))
        self.ladder_levels = int(args.get("ladder_levels", 4))
        self.base_lots = int(args.get("base_lots", 16))
        self.risk_mult = float(args.get("risk_mult", 1.05))

    def _init_from_api(self, api) -> None:
        self.T = int(api.T)
        self.pmin = int(api.price_min)
        self.pmax = int(api.price_max)
        self.qmin = int(api.qty_min)
        self.qmax = int(api.qty_max)
        self.max_resting = int(api.max_resting)
        self.max_ops = int(api.max_ops)
        self.max_agg = int(api.max_aggressive_lots)
        self.npc_max = int(api.npc_max_lots)
        self.gamma = float(api.crra_gamma)
        self.bust_level = float(api.bust_level)
        self.init_cash = float(api.initial_cash)

        sigmas = _log_points(api.sigma_range[0], api.sigma_range[1], 2)
        ss = _log_points(api.s_range[0], api.s_range[1], 3)
        bs = _log_points(api.b_range[0], api.b_range[1], 2)
        Ds = _log_points(api.D_range[0], api.D_range[1], 2)

        grid = [(sg, s_, b_, D_) for sg in sigmas for s_ in ss for b_ in bs for D_ in Ds]
        K = len(grid)
        self.K = K
        self.m_sig = np.array([g[0] for g in grid], dtype=np.float64)
        self.m_sig2 = self.m_sig * self.m_sig
        self.m_s = np.array([g[1] for g in grid], dtype=np.float64)
        self.m_s_col = self.m_s[:, None]
        self.m_b = np.array([g[2] for g in grid], dtype=np.float64)
        self.m_D = np.array([g[3] for g in grid], dtype=np.float64)
        self.m_rho = 1.0 - 2.0 / self.m_D
        self.m_qlam = (self.m_b * self.m_b) * (1.0 - self.m_rho * self.m_rho)

        fv0 = float(api.fv0)
        self.mu_F = np.full(K, fv0, dtype=np.float64)
        self.mu_L = np.zeros(K, dtype=np.float64)
        self.pFF = np.full(K, 1e-4, dtype=np.float64)
        self.pFL = np.zeros(K, dtype=np.float64)
        self.pLL = self.m_b * self.m_b
        self.loglik = np.zeros(K, dtype=np.float64)
        self.weights = np.full(K, 1.0 / K, dtype=np.float64)

        qbar0 = math.sqrt(api.qbar_range[0] * api.qbar_range[1])
        self.qbar_min = float(api.qbar_range[0])
        self.qbar_max = float(api.qbar_range[1])
        self.q_n_exact = 4.0
        self.q_s_cont = 4.0 * max(qbar0 - 0.5, 1.0)
        self.qbar_hat = qbar0

        self.F_hat = fv0
        self.L_hat = 0.0
        self.var_F = 1.0
        self.std_F = 1.0
        self.cov_FL = 0.0
        self.var_L = float(np.mean(self.pLL))
        self.s_hat = float(np.mean(self.m_s))
        self.b_hat = float(np.mean(self.m_b))
        self.sig2_hat = float(np.mean(self.m_sig2))

        self.fill_rate_hat = 2.0
        self._cache_step = -100
        self._cache_key = (0.0, 0.0, 0.0, 0.0)
        self._cache_targets = (int(fv0) + 15, int(fv0) + 3, int(fv0) - 15, int(fv0) - 3)

        self.initialized = True

    def _extract_npc_obs(self, api):
        tr = api.new_trades()
        n_tr = len(tr.step)
        best_bid = api.best_bid
        best_ask = api.best_ask

        my_tr = api.new_my_trades()
        n_my_agg = 0
        my_vol = 0
        if len(my_tr.step) > 0:
            my_vol = int(np.sum(my_tr.qty))
            agg_mask = my_tr.aggressive
            if np.any(agg_mask):
                n_my_agg = int(np.sum(agg_mask))
                my_agg_px = my_tr.price[agg_mask]
                my_agg_qty = my_tr.qty[agg_mask]
                my_agg_side = my_tr.side[agg_mask]
        self.fill_rate_hat = 0.996 * self.fill_rate_hat + 0.004 * float(my_vol)

        start_idx = 0
        if n_my_agg > 0 and n_tr > 0:
            j = 0
            tr_px = tr.price
            tr_qty = tr.qty
            tr_side = tr.side
            for i in range(n_tr):
                if (
                    tr_side[i] == my_agg_side[j]
                    and tr_px[i] == my_agg_px[j]
                    and tr_qty[i] == my_agg_qty[j]
                ):
                    j += 1
                    start_idx = i + 1
                    if j == n_my_agg:
                        break

        if n_tr <= start_idx:
            return (
                0,
                (float(best_bid) if best_bid is not None else None),
                (float(best_ask) if best_ask is not None else None),
                0,
                False,
            )

        tr_side = tr.side
        tr_px = tr.price
        tr_qty = tr.qty
        last_side = int(tr_side[n_tr - 1])
        last_px = int(tr_px[n_tr - 1])
        total_qty = int(tr_qty[n_tr - 1])
        idx = n_tr - 1
        while idx > start_idx:
            p_side = int(tr_side[idx - 1])
            if p_side != last_side:
                break
            p_px = int(tr_px[idx - 1])
            c_px = int(tr_px[idx])
            if last_side == 1 and p_px > c_px:
                break
            if last_side == -1 and p_px < c_px:
                break
            nq = total_qty + int(tr_qty[idx - 1])
            if nq > self.npc_max:
                break
            total_qty = nq
            idx -= 1

        if last_side == 1:
            if best_ask is not None and best_ask < last_px:
                return 0, (float(best_bid) if best_bid is not None else None), float(best_ask), 0, False
            if total_qty >= self.npc_max:
                return 1, float(last_px), None, total_qty, False
            if best_ask is not None and best_ask == last_px:
                return 1, float(last_px), None, total_qty, True
            return 1, float(last_px), (float(best_ask) if best_ask is not None else None), total_qty, False
        else:
            if best_bid is not None and best_bid > last_px:
                return 0, float(best_bid), (float(best_ask) if best_ask is not None else None), 0, False
            if total_qty >= self.npc_max:
                return -1, float(last_px), None, total_qty, False
            if best_bid is not None and best_bid == last_px:
                return -1, float(last_px), None, total_qty, True
            return -1, float(last_px), (float(best_bid) if best_bid is not None else None), total_qty, False

    def _update_filter(self, api) -> None:
        obs_type, p1, p2, total_qty, is_exact_partial = self._extract_npc_obs(api)

        rho = self.m_rho
        mu_F = self.mu_F
        mu_L = rho * self.mu_L
        pFF = self.pFF + self.m_sig2
        pFL = rho * self.pFL
        pLL = (rho * rho) * self.pLL + self.m_qlam

        l00 = np.sqrt(np.maximum(pFF, 1e-9))
        l10 = pFL / l00
        l11 = np.sqrt(np.maximum(pLL - l10 * l10, 1e-9))

        F_pts = mu_F[:, None] + l00[:, None] * _XI0
        L_pts = mu_L[:, None] + l10[:, None] * _XI0 + l11[:, None] * _XI1
        s_col = self.m_s_col

        r_hat = math.exp(-1.0 / max(1.5, self.qbar_hat))

        s1 = None
        s2 = None
        if obs_type == 0:
            sb = _emg_surv(p1, F_pts, L_pts, s_col) if p1 is not None else 1.0
            sa = _emg_surv(p2, F_pts, L_pts, s_col) if p2 is not None else 0.0
            lik = sb - sa
        elif obs_type == 1:
            s1 = _emg_surv(p1, F_pts, L_pts, s_col)
            if p2 is not None:
                s2 = _emg_surv(p2, F_pts, L_pts, s_col)
                lik = s1 - r_hat * s2
            else:
                lik = s1
        else:
            s1 = 1.0 - _emg_surv(p1, F_pts, L_pts, s_col)
            if p2 is not None:
                s2 = 1.0 - _emg_surv(p2, F_pts, L_pts, s_col)
                lik = s1 - r_hat * s2
            else:
                lik = s1

        lik = np.maximum(lik, 0.0)
        eps = self.eps_contam
        lik = (1.0 - eps) * lik + eps * 0.5

        w_raw = _GW * lik
        Z = np.sum(w_raw, axis=1)
        safe_Z = np.maximum(Z, 1e-30)
        nw = w_raw / safe_Z[:, None]

        post_F = np.sum(nw * F_pts, axis=1)
        post_L = np.sum(nw * L_pts, axis=1)
        dF = F_pts - post_F[:, None]
        dL = L_pts - post_L[:, None]
        post_pFF = np.maximum(np.sum(nw * dF * dF, axis=1), 1e-4)
        post_pFL = np.sum(nw * dF * dL, axis=1)
        post_pLL = np.maximum(np.sum(nw * dL * dL, axis=1), 1e-4)

        valid = Z > 1e-25
        self.mu_F = np.where(valid, post_F, mu_F)
        self.mu_L = np.where(valid, post_L, mu_L)
        self.pFF = np.where(valid, post_pFF, pFF)
        self.pFL = np.where(valid, post_pFL, pFL)
        self.pLL = np.where(valid, post_pLL, pLL)

        self.loglik += np.where(valid, np.log(safe_Z), 0.0)
        ll_shift = self.loglik - np.max(self.loglik)
        w = np.exp(np.maximum(ll_shift, -50.0))
        w /= np.sum(w)
        self.weights = w

        if obs_type != 0 and total_qty > 0:
            is_normal_side = (obs_type == 1 and p1 >= self.F_hat - 6.0) or (
                obs_type == -1 and p1 <= self.F_hat + 6.0
            )
            if is_normal_side:
                if is_exact_partial:
                    self.q_n_exact += 1.0
                    self.q_s_cont += float(total_qty - 1)
                elif total_qty >= self.npc_max or p2 is None:
                    self.q_s_cont += float(total_qty)
                else:
                    avg_s1 = float(np.sum(w * np.sum(_GW * s1, axis=1)))
                    avg_s2 = float(np.sum(w * np.sum(_GW * s2, axis=1)))
                    denom = max(avg_s1 - r_hat * avg_s2, 1e-9)
                    p_exact = min(1.0, max(0.0, (1.0 - r_hat) * avg_s2 / denom))
                    self.q_n_exact += p_exact
                    self.q_s_cont += float(total_qty - 1) + (1.0 - p_exact)
                r_mle = self.q_s_cont / max(self.q_s_cont + self.q_n_exact, 1.0)
                r_mle = min(max(r_mle, 0.5), 0.98)
                q_mle = -1.0 / math.log(r_mle)
                self.qbar_hat = min(max(q_mle, self.qbar_min), self.qbar_max)

        F_hat = float(np.dot(w, self.mu_F))
        L_hat = float(np.dot(w, self.mu_L))
        dF_mix = self.mu_F - F_hat
        dL_mix = self.mu_L - L_hat
        self.F_hat = F_hat
        self.L_hat = L_hat
        self.var_F = max(float(np.dot(w, self.pFF + dF_mix * dF_mix)), 1.0)
        self.std_F = math.sqrt(self.var_F)
        self.cov_FL = float(np.dot(w, self.pFL + dF_mix * dL_mix))
        self.var_L = max(float(np.dot(w, self.pLL + dL_mix * dL_mix)), 1e-4)
        self.s_hat = float(np.dot(w, self.m_s))
        self.b_hat = float(np.dot(w, self.m_b))
        self.sig2_hat = float(np.dot(w, self.m_sig2))

    def _side_params_3pt(self):
        vL = self.var_L
        beta = self.cov_FL / vL
        sigF_L2 = max(self.var_F - (self.cov_FL * self.cov_FL) / vL, 0.0)
        s_eff = math.sqrt(self.s_hat * self.s_hat + sigF_L2)
        L_pts = self.L_hat + math.sqrt(vL) * _GH1
        m_pts = self.F_hat + beta * (L_pts - self.L_hat)
        return m_pts, L_pts, sigF_L2, s_eff

    def _solve_both_targets(
        self,
        step: int,
        center_int: int,
        span: int,
        inv_term_a: float,
        inv_term_b: float,
        m_pts: np.ndarray,
        L_pts: np.ndarray,
        sigF_L2: float,
        s_eff: float,
    ) -> tuple[int, int, int, int]:
        cF, cL, cIa, cIb = self._cache_key
        if (
            step - self._cache_step < 5
            and abs(self.F_hat - cF) < 0.25
            and abs(self.L_hat - cL) < 0.50
            and abs(inv_term_a - cIa) < 0.25
            and abs(inv_term_b - cIb) < 0.25
        ):
            return self._cache_targets

        pmin_f, pmax_f = float(self.pmin), float(self.pmax)
        a_lo = max(pmin_f, float(center_int - 8))
        a_hi = min(pmax_f, float(center_int + span))
        b_lo = max(pmin_f, float(center_int - span))
        b_hi = min(pmax_f, float(center_int + 8))
        coarse_a = a_lo + _UNIT_16 * max(a_hi - a_lo, 1.0)
        coarse_b = b_hi - _UNIT_16 * max(b_hi - b_lo, 1.0)
        coarse = np.concatenate((coarse_a, coarse_b))

        surv, pdf = _emg_surv_pdf(coarse[:, None], m_pts[None, :], L_pts[None, :], s_eff)
        sa, pa = surv[:16], pdf[:16]
        prob_a = sa @ _GW1
        cond_a = ((m_pts[None, :] * sa + sigF_L2 * pa) @ _GW1) / np.maximum(prob_a, 1e-12)
        edge_a = coarse_a - cond_a + inv_term_a
        c_mono_a = int(round(float(coarse_a[int(np.argmax(prob_a * np.maximum(edge_a, 0.0)))])))
        ok_a = np.flatnonzero(edge_a >= self.min_passive_edge)
        c_fl_a = (
            int(round(float(coarse_a[ok_a[0]])))
            if len(ok_a) > 0
            else min(self.pmax, int(math.ceil(self.F_hat + 0.5 * self.std_F + self.min_passive_edge)))
        )

        om_b, pb = 1.0 - surv[16:], pdf[16:]
        prob_b = om_b @ _GW1
        cond_b = ((m_pts[None, :] * om_b - sigF_L2 * pb) @ _GW1) / np.maximum(prob_b, 1e-12)
        edge_b = cond_b - coarse_b + inv_term_b
        c_mono_b = int(round(float(coarse_b[int(np.argmax(prob_b * np.maximum(edge_b, 0.0)))])))
        ok_b = np.flatnonzero(edge_b >= self.min_passive_edge)
        c_fl_b = (
            int(round(float(coarse_b[ok_b[0]])))
            if len(ok_b) > 0
            else max(self.pmin, int(math.floor(self.F_hat - 0.5 * self.std_F - self.min_passive_edge)))
        )

        fm_a = np.minimum(np.maximum(c_mono_a + _FINE_OFF_M, pmin_f), pmax_f)
        ff_a = np.minimum(np.maximum(c_fl_a + _FINE_OFF_FA, pmin_f), pmax_f)
        fm_b = np.minimum(np.maximum(c_mono_b - _FINE_OFF_M, pmin_f), pmax_f)
        ff_b = np.minimum(np.maximum(c_fl_b + _FINE_OFF_FB, pmin_f), pmax_f)
        fine = np.concatenate((fm_a, ff_a, fm_b, ff_b))

        fsurv, fpdf = _emg_surv_pdf(fine[:, None], m_pts[None, :], L_pts[None, :], s_eff)
        fsa, fpa = fsurv[:18], fpdf[:18]
        fprob_a = fsa @ _GW1
        fcond_a = ((m_pts[None, :] * fsa + sigF_L2 * fpa) @ _GW1) / np.maximum(fprob_a, 1e-12)
        fedge_a = fine[:18] - fcond_a + inv_term_a
        p_mono_a = int(fm_a[int(np.argmax(fprob_a[:9] * np.maximum(fedge_a[:9], 0.0)))])
        fok_a = np.flatnonzero(fedge_a[9:] >= self.min_passive_edge)
        p_floor_a = int(ff_a[fok_a[0]]) if len(fok_a) > 0 else c_fl_a

        fomb, fpb = 1.0 - fsurv[18:], fpdf[18:]
        fprob_b = fomb @ _GW1
        fcond_b = ((m_pts[None, :] * fomb - sigF_L2 * fpb) @ _GW1) / np.maximum(fprob_b, 1e-12)
        fedge_b = fcond_b - fine[18:] + inv_term_b
        p_mono_b = int(fm_b[int(np.argmax(fprob_b[:9] * np.maximum(fedge_b[:9], 0.0)))])
        fok_b = np.flatnonzero(fedge_b[9:] >= self.min_passive_edge)
        p_floor_b = int(ff_b[fok_b[0]]) if len(fok_b) > 0 else c_fl_b

        res = (p_mono_a, p_floor_a, p_mono_b, p_floor_b)
        self._cache_step = step
        self._cache_key = (self.F_hat, self.L_hat, inv_term_a, inv_term_b)
        self._cache_targets = res
        return res

    def _choose_competitive_price(
        self,
        side: int,
        p_floor: int,
        p_coop: int,
        p_mono: int,
        inv_term: float,
        opp_px: np.ndarray,
        opp_lots: np.ndarray,
        my_best_ahead: dict[tuple[int, int], int],
        r_q: float,
        m_pts: np.ndarray,
        L_pts: np.ndarray,
        sigF_L2: float,
        s_eff: float,
    ) -> int:
        cands: set[int] = {p_floor, p_coop, p_mono}
        opp_map: dict[int, int] = {}
        n_opp = len(opp_px)
        undercut_min = max(14, int(round(1.1 * self.qbar_hat)))
        for i in range(min(n_opp, 12)):
            px = int(opp_px[i])
            lt = int(opp_lots[i])
            opp_map[px] = lt
            if side == 1:
                if p_floor <= px <= p_mono:
                    cands.add(px)
                    if px > p_floor and lt >= undercut_min:
                        cands.add(px - 1)
            else:
                if p_mono <= px <= p_floor:
                    cands.add(px)
                    if px < p_floor and lt >= undercut_min:
                        cands.add(px + 1)

        cand_list = sorted(cands) if side == 1 else sorted(cands, reverse=True)
        cand_arr = np.array(cand_list, dtype=np.float64)
        surv, pdf = _emg_surv_pdf(cand_arr[:, None], m_pts[None, :], L_pts[None, :], s_eff)
        if side == 1:
            prob = surv @ _GW1
            cond = ((m_pts[None, :] * surv + sigF_L2 * pdf) @ _GW1) / np.maximum(prob, 1e-12)
            edge = cand_arr - cond + inv_term
        else:
            om = 1.0 - surv
            prob = om @ _GW1
            cond = ((m_pts[None, :] * om - sigF_L2 * pdf) @ _GW1) / np.maximum(prob, 1e-12)
            edge = cond - cand_arr + inv_term

        best_px = p_floor
        best_ev = -1e18
        api_side = -1 if side == 1 else 1
        for idx, px in enumerate(cand_list):
            if edge[idx] < self.min_passive_edge and px != p_floor:
                continue
            ahead_strict = 0
            for i in range(n_opp):
                opx = int(opp_px[i])
                if (side == 1 and opx < px) or (side == -1 and opx > px):
                    ahead_strict += int(opp_lots[i])
                else:
                    break
            at_px = opp_map.get(px, 0)
            if at_px > 0:
                my_ah = my_best_ahead.get((api_side, px), 999999)
                ahead = min(my_ah, ahead_strict + at_px)
            else:
                ahead = ahead_strict
            if ahead >= self.npc_max:
                ev = 0.0
            else:
                ev = (r_q ** ahead) * float(prob[idx]) * max(float(edge[idx]), 0.01)
            if ev > best_ev:
                best_ev = ev
                best_px = px
        return best_px

    def on_step(self, api):
        if not self.initialized:
            self._init_from_api(api)

        step = int(api.step)
        if step > 1:
            self._update_filter(api)

        pos = int(api.position)
        cash = int(api.cash)
        F = self.F_hat
        equity = cash + pos * F
        cushion = max(equity - self.bust_level, 2000.0)
        W_eff = max(min(equity, 1.33 * cushion), 2000.0)

        rem_steps = max(1, self.T - step + 1)
        tau_eff = min(
            float(rem_steps),
            self.tau_inv + abs(pos) / (2.0 * max(self.fill_rate_hat, 0.5)),
        )
        kappa = self.risk_mult * (self.gamma / W_eff) * (self.sig2_hat * tau_eff + self.var_F)

        worst_move = max(4.2 * math.sqrt(self.sig2_hat * min(rem_steps, 3200) + self.var_F), 40.0)
        max_pos = max(20, int(0.55 * cushion / worst_move))

        others = api.book(exclude_mine=True)
        opp_ask_px = others.ask_px
        opp_ask_lots = others.ask_lots
        opp_bid_px = others.bid_px
        opp_bid_lots = others.bid_lots

        ops = []
        agg_used = 0
        sim_pos = pos

        # 1. PRECISION AGGRESSIVE SNIPING & NIMBLE RISK-REDUCING UNWIND
        if step >= 15:
            snipe_edge = max(self.snipe_min_edge, self.snipe_z * self.std_F)
            unwind_edge = max(1.0, 0.35 * self.std_F)

            if len(opp_ask_px) > 0 and sim_pos < max_pos:
                for px_i, lots_i in zip(opp_ask_px, opp_ask_lots):
                    px = int(px_i)
                    lots = int(lots_i)
                    req_edge = snipe_edge if sim_pos >= -20 else unwind_edge
                    if F - px - kappa * (sim_pos + 0.5) < req_edge:
                        break
                    max_by_edge = int((F - px - req_edge) / max(kappa, 1e-6) - sim_pos)
                    take = min(lots, max_by_edge, max_pos - sim_pos, self.max_agg - agg_used, self.qmax)
                    if take <= 0:
                        break
                    ops.append(api.buy_ioc(px, take))
                    agg_used += take
                    sim_pos += take
                    if agg_used >= self.max_agg or sim_pos >= max_pos:
                        break

            if len(opp_bid_px) > 0 and sim_pos > -max_pos and agg_used < self.max_agg:
                for px_i, lots_i in zip(opp_bid_px, opp_bid_lots):
                    px = int(px_i)
                    lots = int(lots_i)
                    req_edge = snipe_edge if sim_pos <= 20 else unwind_edge
                    if px - F + kappa * (sim_pos - 0.5) < req_edge:
                        break
                    max_by_edge = int((px - F - req_edge) / max(kappa, 1e-6) + sim_pos)
                    take = min(lots, max_by_edge, max_pos + sim_pos, self.max_agg - agg_used, self.qmax)
                    if take <= 0:
                        break
                    ops.append(api.sell_ioc(px, take))
                    agg_used += take
                    sim_pos -= take
                    if agg_used >= self.max_agg or sim_pos <= -max_pos:
                        break

        # 2. OPTIMAL PASSIVE QUOTING
        tau_eff = min(
            float(rem_steps),
            self.tau_inv + abs(sim_pos) / (2.0 * max(self.fill_rate_hat, 0.5)),
        )
        kappa = self.risk_mult * (self.gamma / W_eff) * (self.sig2_hat * tau_eff + self.var_F)

        wealth_scale = min(max(W_eff / self.init_cash, 0.35), 4.0)
        q_unit = max(3, min(self.qmax, int(round(self.base_lots * wealth_scale))))

        pos_frac = sim_pos / max(float(max_pos), 40.0)
        ask_size_mult = min(1.35, max(0.25, math.exp(1.1 * pos_frac)))
        bid_size_mult = min(1.35, max(0.25, math.exp(-1.1 * pos_frac)))
        q_ask_unit = max(2, min(self.qmax, int(round(q_unit * ask_size_mult))))
        q_bid_unit = max(2, min(self.qmax, int(round(q_unit * bid_size_mult))))

        r_px = F - kappa * sim_pos
        center_int = int(round(r_px))
        span = int(min(220, max(60, round(3.0 * self.s_hat + 2.5 * abs(self.L_hat) + 30))))
        inv_term_a = kappa * (sim_pos - 0.5 * q_ask_unit)
        inv_term_b = -kappa * (sim_pos + 0.5 * q_bid_unit)
        m_pts, L_pts, sigF_L2, s_eff = self._side_params_3pt()
        p_mono_a, p_floor_a, p_mono_b, p_floor_b = self._solve_both_targets(
            step, center_int, span, inv_term_a, inv_term_b, m_pts, L_pts, sigF_L2, s_eff
        )

        mine = api.my_orders()
        my_best_ahead: dict[tuple[int, int], int] = {}
        for sd_i, px_i, ah_i in zip(mine.side, mine.price, mine.lots_ahead):
            key = (int(sd_i), int(px_i))
            ah = int(ah_i)
            if key not in my_best_ahead or ah < my_best_ahead[key]:
                my_best_ahead[key] = ah

        want: dict[tuple[int, int], int] = {}
        r_q = math.exp(-1.0 / max(1.5, self.qbar_hat))
        block_thresh = max(12, int(round(1.0 * self.qbar_hat)))
        coop_trigger = max(14, int(round(1.2 * self.qbar_hat)))
        coop_tol = max(8, int(round(0.28 * self.s_hat)))
        is_reset_step = (step % self.reset_period == 0)
        skew_ticks = int(round(kappa * sim_pos))

        # --- ASK SIDE ---
        if sim_pos > -max_pos:
            p_coop_a = max(p_floor_a, int(round(p_floor_a + self.coop_frac * (p_mono_a - p_floor_a))))
            # Measure tight-rival trigger against neutral (unskewed) p_coop so skewed copies don't trigger wars
            ref_coop_a = min(p_coop_a, p_coop_a + skew_ticks)
            band_lo_a = ref_coop_a - coop_tol

            if is_reset_step:
                front_a = p_coop_a
            else:
                tight_rival_a = 0
                cum_below_coop_a = 0
                opp_in_band_a = None
                for px_i, l_i in zip(opp_ask_px, opp_ask_lots):
                    px = int(px_i)
                    l = int(l_i)
                    if px < band_lo_a:
                        tight_rival_a += l
                        cum_below_coop_a += l
                    elif px < p_coop_a:
                        if opp_in_band_a is None:
                            opp_in_band_a = px
                        cum_below_coop_a += l
                    else:
                        break

                if tight_rival_a <= coop_trigger:
                    if opp_in_band_a is None or cum_below_coop_a <= block_thresh:
                        front_a = p_coop_a
                    else:
                        front_a = max(p_floor_a, opp_in_band_a)
                else:
                    front_a = self._choose_competitive_price(
                        1,
                        p_floor_a,
                        p_coop_a,
                        p_mono_a,
                        inv_term_a,
                        opp_ask_px,
                        opp_ask_lots,
                        my_best_ahead,
                        r_q,
                        m_pts,
                        L_pts,
                        sigF_L2,
                        s_eff,
                    )

            if len(opp_bid_px) > 0:
                front_a = max(front_a, int(opp_bid_px[0]) + 1)
            front_a = min(max(front_a, self.pmin), self.pmax)

            rem_sell_cap = max_pos + sim_pos
            if front_a >= p_mono_a - 5:
                tight_step = max(2, int(round(0.12 * self.s_hat)))
                tail_px = min(
                    self.pmax,
                    p_mono_a + max(12, int(round(0.75 * self.s_hat + 0.7 * max(self.L_hat, 0.0)))),
                )
                lvl_prices = [front_a, front_a + tight_step, front_a + 2 * tight_step, tail_px]
                lvl_mults = (1.0, 1.1, 1.1, 0.8)
            else:
                mid_px = min(p_mono_a, front_a + max(4, int(round(0.35 * (p_mono_a - front_a)))))
                tail_px = min(
                    self.pmax,
                    p_mono_a + max(10, int(round(0.55 * self.s_hat + 0.5 * max(self.L_hat, 0.0)))),
                )
                lvl_prices = [front_a, mid_px, p_mono_a, tail_px]
                lvl_mults = (1.0, 1.1, 1.2, 0.9)

            for px_lvl, mult in zip(lvl_prices[: self.ladder_levels], lvl_mults):
                px_lvl = min(max(int(px_lvl), self.pmin), self.pmax)
                if rem_sell_cap <= 0:
                    break
                qty_lvl = min(self.qmax, max(self.qmin, int(round(q_ask_unit * mult))), rem_sell_cap)
                if (api.SELL, px_lvl) in want:
                    want[(api.SELL, px_lvl)] = min(self.qmax, want[(api.SELL, px_lvl)] + qty_lvl)
                else:
                    want[(api.SELL, px_lvl)] = qty_lvl
                rem_sell_cap -= qty_lvl

        # --- BID SIDE ---
        if sim_pos < max_pos:
            p_coop_b = min(p_floor_b, int(round(p_floor_b - self.coop_frac * (p_floor_b - p_mono_b))))
            ref_coop_b = max(p_coop_b, p_coop_b + skew_ticks)
            band_hi_b = ref_coop_b + coop_tol

            if is_reset_step:
                front_b = p_coop_b
            else:
                tight_rival_b = 0
                cum_above_coop_b = 0
                opp_in_band_b = None
                for px_i, l_i in zip(opp_bid_px, opp_bid_lots):
                    px = int(px_i)
                    l = int(l_i)
                    if px > band_hi_b:
                        tight_rival_b += l
                        cum_above_coop_b += l
                    elif px > p_coop_b:
                        if opp_in_band_b is None:
                            opp_in_band_b = px
                        cum_above_coop_b += l
                    else:
                        break

                if tight_rival_b <= coop_trigger:
                    if opp_in_band_b is None or cum_above_coop_b <= block_thresh:
                        front_b = p_coop_b
                    else:
                        front_b = min(p_floor_b, opp_in_band_b)
                else:
                    front_b = self._choose_competitive_price(
                        -1,
                        p_floor_b,
                        p_coop_b,
                        p_mono_b,
                        inv_term_b,
                        opp_bid_px,
                        opp_bid_lots,
                        my_best_ahead,
                        r_q,
                        m_pts,
                        L_pts,
                        sigF_L2,
                        s_eff,
                    )

            if len(opp_ask_px) > 0:
                front_b = min(front_b, int(opp_ask_px[0]) - 1)
            own_asks = [p for (sd, p) in want if sd == api.SELL]
            if own_asks:
                front_b = min(front_b, min(own_asks) - 1)
            front_b = min(max(front_b, self.pmin), self.pmax)

            rem_buy_cap = max_pos - sim_pos
            if front_b <= p_mono_b + 5:
                tight_step = max(2, int(round(0.12 * self.s_hat)))
                tail_px = max(
                    self.pmin,
                    p_mono_b - max(12, int(round(0.75 * self.s_hat + 0.7 * max(-self.L_hat, 0.0)))),
                )
                lvl_prices = [front_b, front_b - tight_step, front_b - 2 * tight_step, tail_px]
                lvl_mults = (1.0, 1.1, 1.1, 0.8)
            else:
                mid_px = max(p_mono_b, front_b - max(4, int(round(0.35 * (front_b - p_mono_b)))))
                tail_px = max(
                    self.pmin,
                    p_mono_b - max(10, int(round(0.55 * self.s_hat + 0.5 * max(-self.L_hat, 0.0)))),
                )
                lvl_prices = [front_b, mid_px, p_mono_b, tail_px]
                lvl_mults = (1.0, 1.1, 1.2, 0.9)

            for px_lvl, mult in zip(lvl_prices[: self.ladder_levels], lvl_mults):
                px_lvl = min(max(int(px_lvl), self.pmin), self.pmax)
                if own_asks and px_lvl >= min(own_asks):
                    continue
                if rem_buy_cap <= 0:
                    break
                qty_lvl = min(self.qmax, max(self.qmin, int(round(q_bid_unit * mult))), rem_buy_cap)
                if (api.BUY, px_lvl) in want:
                    want[(api.BUY, px_lvl)] = min(self.qmax, want[(api.BUY, px_lvl)] + qty_lvl)
                else:
                    want[(api.BUY, px_lvl)] = qty_lvl
                rem_buy_cap -= qty_lvl

        # 3. RECONCILE EXISTING ORDERS (PRESERVE QUEUE PRIORITY!)
        have: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
        n_resting = len(mine.order_id)

        for oid_i, sd_i, px_i, rem_i, ah_i in zip(
            mine.order_id, mine.side, mine.price, mine.remaining, mine.lots_ahead
        ):
            oid = int(oid_i)
            key = (int(sd_i), int(px_i))
            if key in want:
                have.setdefault(key, []).append((oid, int(rem_i), int(ah_i)))
            else:
                ops.append(api.cancel(oid))
                n_resting -= 1

        for key, target_qty in want.items():
            sd, px = key
            orders_here = have.get(key, [])
            orders_here.sort(key=lambda x: x[2])
            cur_qty = sum(x[1] for x in orders_here)

            if cur_qty > target_qty:
                excess = cur_qty - target_qty
                for oid, rem, _ in reversed(orders_here):
                    if excess <= 0:
                        break
                    if rem <= excess:
                        ops.append(api.cancel(oid))
                        excess -= rem
                        n_resting -= 1
                    else:
                        ops.append(api.amend(oid, rem - excess))
                        excess = 0
            elif cur_qty < target_qty:
                missing = target_qty - cur_qty
                if cur_qty == 0 or missing >= max(3, target_qty // 3):
                    if n_resting < self.max_resting:
                        add_q = min(missing, self.qmax)
                        ops.append(api.buy(px, add_q) if sd == api.BUY else api.sell(px, add_q))
                        n_resting += 1

        if len(ops) > self.max_ops:
            ops = ops[: self.max_ops]
        return ops
