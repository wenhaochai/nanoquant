"""v137: Tapered Deep Trench (44 lvl) + Zero Long Lean + Merton Strong Short Lean + CRRA sigma."""
from __future__ import annotations
from collections import deque
import math
from operator import mul as _MUL
import numpy as np
from scipy.special import ndtr

_EXP = math.exp
_INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)
_GL_H = np.array([0.3225476896193923, 1.7457611011583465, 4.536620296921128, 9.395070912301133], dtype=np.float64)[None, :]
_GL_W = np.array([0.6031541043416336, 0.3574186924377997, 0.0388879085150054, 0.0005392947055613], dtype=np.float64)
_GL_W_M = _GL_W * _INV_SQRT2PI
_SCALES = (3, 12, 50, 200, 800)
_INV_SQRT_SCALES = tuple(1.0 / math.sqrt(h) for h in _SCALES)
_INV_SCALES = tuple(1.0 / h for h in _SCALES)
_SHORT_ALPHA = 0.55
_WEIGHT = 0.67


def _log_pts(lo: float, hi: float, n: int):
    llo, lhi = math.log(lo), math.log(hi)
    return [math.exp(llo + (i + 0.5) / n * (lhi - llo)) for i in range(n)]


def _depth_curve(px, qt):
    total = 0
    p0 = px[0]
    o0 = o1 = o2 = 0.0
    i = 0
    for p, q in zip(px, qt):
        total += q
        if total >= 10:
            d = p - p0
            v = 7.0 if d > 7 else (-7.0 if d < -7 else float(d))
            if i == 0:
                o0 = v; i = 1
            if i == 1 and total >= 36:
                o1 = v; i = 2
            if i == 2 and total >= 90:
                o2 = v; i = 3
            if i == 3 and total >= 180:
                return o0, o1, o2, v
    dlast = px[-1] - p0
    val = 7.0 if dlast > 7 else (-7.0 if dlast < -7 else float(dlast))
    if i == 0:
        return val, val, val, val
    if i == 1:
        return o0, val, val, val
    if i == 2:
        return o0, o1, val, val
    return o0, o1, o2, val


class Bot:
    def __init__(self, **kwargs):
        self.ready = False
        self.part = 0.0
        self.impact, self.speed = 1.65, 1.5
        self.still = self.jumps = self.danger = 0.0

    def _init_all(self, api) -> None:
        self.pmin = int(api.price_min)
        self.pmax = int(api.price_max)
        self.qmax = int(api.qty_max)
        self.max_ops = int(api.max_ops)
        self.max_agg = int(api.max_aggressive_lots)
        self.bust_level = float(api.bust_level)
        self.npc_max = int(api.npc_max_lots)
        self.max_open = 98

        fv0 = float(api.fv0)
        self.mid = fv0
        self.fast = fv0
        self.slow = fv0
        self.sm = fv0
        self.med = fv0
        self.sp = 5.0
        self.held = 0.0
        self.short_held = 0.0
        self.stale = {}
        self.prior_b = self.prior_a = None
        self.hist = []

        self.coeffs = [0.5, 0.16, 0.0, 0.65, 0.0]
        self.prior = np.diag([8800.0, 19200.0, 10400.0, 1400.0, 11600.0])
        self.xx = np.zeros((5, 5), dtype=np.float64)
        self.xy = np.zeros(5, dtype=np.float64)
        self.prhs = self.prior @ np.array(self.coeffs, dtype=np.float64)

        self.mid_r = fv0
        self.mids = [fv0] * 5
        self.signs = [0.0] * 5
        self.oldpos = 0
        self.prev_s = 0
        self.prev_dmid = 0.0
        self.prev_imb1 = 0.0

        prior = np.zeros(46, dtype=np.float64)
        prior[:7] = (1.15, 0.12, -0.24, 0.25, 0.15, 0.15, 0.05)
        self.a_sh = np.eye(46, dtype=np.float64) * 500.0
        for _i in range(39, 46):
            self.a_sh[_i, _i] = 150.0
        self.c_sh = self.a_sh @ prior
        self._a_inj = self.a_sh * 0.0024
        self._c_inj = self.c_sh * 0.0024
        self.far_y = []
        self.core_idx = np.array([0,1,2,3,4,5,6,13,25,29,30,39,40,41,43])
        self.ac = self.a_sh[np.ix_(self.core_idx,self.core_idx)]
        self.cc = self.c_sh[self.core_idx]
        self.ac0 = self.ac * 0.005
        self.cc0 = self.cc * 0.005
        self.w_sh = prior.copy()
        self.w_sh_list = prior.tolist()

        self.sh_u = [None] * 23
        self.sh_m = [0.0] * 23
        self.predicted = [0.0] * 23
        self.mae = 1.8
        self.sh_len = 0
        self.sh_head = 0
        self.u_list = []
        self.y_list = []

        self.prev_ioc_b = 0.5
        self.prev_ioc_a = 0.5
        self.prev_spec_b = None
        self.prev_spec_a = None

        sigmas = _log_pts(api.sigma_range[0], api.sigma_range[1], 3)
        ss = _log_pts(api.s_range[0], api.s_range[1], 3)
        bs = _log_pts(api.b_range[0], api.b_range[1], 2)
        Ds = _log_pts(api.D_range[0], api.D_range[1], 2)
        grid = [(sg, s_, b_, D_) for sg in sigmas for s_ in ss for b_ in bs for D_ in Ds]
        grid.extend((sg, s_, api.b_range[1], api.D_range[0]) for sg in sigmas for s_ in ss)
        K = len(grid)
        self.K = K
        self.m_sig2 = np.array([g[0] * g[0] for g in grid], dtype=np.float64)
        m_s = np.array([g[1] for g in grid], dtype=np.float64)
        self.m_s2_col = (m_s * m_s)[:, None]
        m_b = np.array([g[2] for g in grid], dtype=np.float64)
        m_D = np.array([g[3] for g in grid], dtype=np.float64)
        self.m_rho = 1.0 - 2.0 / m_D
        self.m_rho2 = self.m_rho * self.m_rho
        self.m_qlam = (m_b * m_b) * (1.0 - self.m_rho2)
        self.m_b2 = m_b * m_b
        self.m_Dsig2 = m_D * self.m_sig2
        self._M_const = np.ascontiguousarray(np.column_stack((self.m_sig2, self.m_b2, self.m_Dsig2)))
        self.mu_F = np.full(K, fv0, dtype=np.float64)
        self.mu_L = np.zeros(K, dtype=np.float64)
        self.pFF = np.full(K, 1e-4, dtype=np.float64)
        self.pFL = np.zeros(K, dtype=np.float64)
        self.pLL = m_b * m_b
        self.loglik = np.zeros(K, dtype=np.float64)
        self._alloc_gl_bufs(K)

        qbar0 = math.sqrt(api.qbar_range[0] * api.qbar_range[1])
        self.qbar_min = float(api.qbar_range[0])
        self.qbar_max = float(api.qbar_range[1])
        self.q_n = 4.0
        self.q_s = 4.0 * max(qbar0 - 0.5, 1.0)
        self.qbar_hat = qbar0
        self.F_hat = fv0
        self.prev_F_hat = fv0
        self.f_ema4 = fv0
        self.f_ema12 = fv0
        self.L_hat = 0.0
        self.l_ema12 = 0.0
        self.var_F = 100.0
        self.sig2_hat = 0.5
        self.b2_hat = 300.0
        self.Dsig2_hat = 225.0

        self.aux = deque()
        self.xx_aux = 15000.0
        self.xy_aux = 0.0
        self.ready = True

    def _alloc_gl_bufs(self, K: int) -> None:
        self._b_mu = np.empty((K, 4), dtype=np.float64)
        self._b_cf = np.empty((K, 4), dtype=np.float64)
        self._b_cl = np.empty((K, 4), dtype=np.float64)
        self._b_var = np.empty((K, 4), dtype=np.float64)
        self._b_isd = np.empty((K, 4), dtype=np.float64)
        self._b_iv = np.empty((K, 4), dtype=np.float64)
        self._b_a = np.empty((K, 4), dtype=np.float64)
        self._b_b = np.empty((K, 4), dtype=np.float64)
        self._b_pa = np.empty((K, 4), dtype=np.float64)
        self._b_pb = np.empty((K, 4), dtype=np.float64)
        self._b_zh = np.empty((K, 4), dtype=np.float64)
        self._b_mh = np.empty((K, 4), dtype=np.float64)
        self._b_vh = np.empty((K, 4), dtype=np.float64)
        self._b_t1 = np.empty((K, 4), dtype=np.float64)
        self._b_t2 = np.empty((K, 4), dtype=np.float64)
        self._b_k1 = np.empty(K, dtype=np.float64)
        self._b_k2 = np.empty(K, dtype=np.float64)

    def _prune_gl_models(self) -> None:
        ll_max = float(self.loglik.max())
        mask = self.loglik >= (ll_max - 42.0)
        k_new = int(mask.sum())
        if 1 <= k_new < self.K:
            self.m_sig2 = np.ascontiguousarray(self.m_sig2[mask])
            self.m_s2_col = np.ascontiguousarray(self.m_s2_col[mask])
            self.m_rho = np.ascontiguousarray(self.m_rho[mask])
            self.m_rho2 = np.ascontiguousarray(self.m_rho2[mask])
            self.m_qlam = np.ascontiguousarray(self.m_qlam[mask])
            self.m_b2 = np.ascontiguousarray(self.m_b2[mask])
            self.m_Dsig2 = np.ascontiguousarray(self.m_Dsig2[mask])
            self._M_const = np.ascontiguousarray(np.column_stack((self.m_sig2, self.m_b2, self.m_Dsig2)))
            self.mu_F = np.ascontiguousarray(self.mu_F[mask])
            self.mu_L = np.ascontiguousarray(self.mu_L[mask])
            self.pFF = np.ascontiguousarray(self.pFF[mask])
            self.pFL = np.ascontiguousarray(self.pFL[mask])
            self.pLL = np.ascontiguousarray(self.pLL[mask])
            self.loglik = np.ascontiguousarray(self.loglik[mask])
            self.K = k_new
            self._alloc_gl_bufs(k_new)

    def _frac_passive(self, d: int, p: int) -> float:
        spec = self.prev_spec_b if d == 1 else self.prev_spec_a
        if spec is None:
            return 0.5
        first, cap_l, qty, other, cap_s, lot = spec
        if p < self.pmin or p > self.pmax:
            return 0.5
        long_sz = 0
        jl = (first - p) if d == 1 else (p - first)
        if 0 <= jl < 44:
            rem = cap_l - jl * qty
            if rem > 0:
                long_sz = round((qty if rem > qty else rem) * _WEIGHT)
        short_sz = 0
        js = (other - p) if d == 1 else (p - other)
        if 0 <= js < 20:
            rem = cap_s - js * lot
            if rem > 0:
                short_sz = round((lot if rem > lot else rem) * _WEIGHT)
        tot = long_sz + short_sz
        if tot == 0:
            return 0.5
        return short_sz / tot if short_sz > 0 else 0.0

    def _update_gl_bank(self, t, best_bid, best_ask, tr_side, tr_px, tr_qty, my_tr, n_my_tr) -> None:
        n_tr = len(tr_side)
        start_idx = 0
        if n_tr > 0 and n_my_tr > 0:
            am = my_tr.aggressive
            if np.any(am):
                ma_px = my_tr.price[am].tolist()
                ma_qty = my_tr.qty[am].tolist()
                ma_sd = my_tr.side[am].tolist()
                n_my_agg = len(ma_sd)
                j = 0
                for i in range(n_tr):
                    if tr_side[i] == ma_sd[j] and tr_px[i] == ma_px[j] and tr_qty[i] == ma_qty[j]:
                        j += 1
                        start_idx = i + 1
                        if j == n_my_agg:
                            break

        obs_type = 0
        p1 = float(best_bid) if best_bid is not None else None
        p2 = float(best_ask) if best_ask is not None else None
        total_qty = 0
        is_exact = False
        if n_tr > start_idx:
            last_side = tr_side[n_tr - 1]
            last_px = tr_px[n_tr - 1]
            total_qty = tr_qty[n_tr - 1]
            idx = n_tr - 1
            npc_max = self.npc_max
            while idx > start_idx:
                if tr_side[idx - 1] != last_side:
                    break
                p_px = tr_px[idx - 1]
                c_px = tr_px[idx]
                if (last_side == 1 and p_px > c_px) or (last_side == -1 and p_px < c_px):
                    break
                nq = total_qty + tr_qty[idx - 1]
                if nq > npc_max:
                    break
                total_qty = nq
                idx -= 1
            if last_side == 1:
                if best_ask is not None and best_ask < last_px:
                    obs_type = 0
                    p1 = float(best_bid) if best_bid is not None else None
                    p2 = float(best_ask)
                    total_qty = 0
                elif total_qty >= npc_max:
                    obs_type, p1, p2 = 1, float(last_px), None
                elif best_ask is not None and best_ask == last_px:
                    obs_type, p1, p2, is_exact = 1, float(last_px), None, True
                else:
                    obs_type, p1, p2 = 1, float(last_px), (float(best_ask) if best_ask is not None else None)
            else:
                if best_bid is not None and best_bid > last_px:
                    obs_type = 0
                    p1 = float(best_bid)
                    p2 = float(best_ask) if best_ask is not None else None
                    total_qty = 0
                elif total_qty >= npc_max:
                    obs_type, p1, p2 = -1, float(last_px), None
                elif best_bid is not None and best_bid == last_px:
                    obs_type, p1, p2, is_exact = -1, float(last_px), None, True
                else:
                    obs_type, p1, p2 = -1, float(last_px), (float(best_bid) if best_bid is not None else None)

        mu_F = self.mu_F; mu_L = self.mu_L; pFF = self.pFF; pFL = self.pFL; pLL = self.pLL
        mu_L *= self.m_rho
        pFF += self.m_sig2
        pFL *= self.m_rho
        pLL *= self.m_rho2
        pLL += self.m_qlam

        if obs_type != 0 or ((p1 is not None or p2 is not None) and (p1 is None or p2 is None or p1 < p2)):
            mu = self._b_mu; cf = self._b_cf; cl = self._b_cl; var = self._b_var
            isd = self._b_isd; iv = self._b_iv; a = self._b_a; b = self._b_b
            pa = self._b_pa; pb = self._b_pb; z_h = self._b_zh; m_h = self._b_mh
            v_h = self._b_vh; t1 = self._b_t1; t2 = self._b_t2

            np.multiply(mu_L[:, None], _GL_H, out=mu); mu += mu_F[:, None]
            np.multiply(pFL[:, None], _GL_H, out=cf); cf += pFF[:, None]
            np.multiply(pLL[:, None], _GL_H, out=cl); cl += pFL[:, None]
            np.multiply(cl, _GL_H, out=var); var += cf; var += self.m_s2_col
            np.maximum(var, 1.0, out=var)
            np.sqrt(var, out=isd); np.reciprocal(isd, out=isd)
            np.multiply(isd, isd, out=iv)

            if obs_type == 0:
                if p1 is not None and p2 is not None:
                    np.subtract(p1, mu, out=a); a *= isd
                    np.subtract(p2, mu, out=b); b *= isd
                    ndtr(b, out=z_h); ndtr(a, out=t1); z_h -= t1
                    np.multiply(a, a, out=pa); pa *= -0.5; np.exp(pa, out=pa)
                    np.multiply(b, b, out=pb); pb *= -0.5; np.exp(pb, out=pb)
                    np.subtract(pa, pb, out=m_h); m_h *= isd
                    np.multiply(a, pa, out=v_h); np.multiply(b, pb, out=t1); v_h -= t1; v_h *= iv
                elif p1 is not None:
                    np.subtract(p1, mu, out=a); a *= isd
                    np.negative(a, out=t1); ndtr(t1, out=z_h)
                    np.multiply(a, a, out=pa); pa *= -0.5; np.exp(pa, out=pa)
                    np.multiply(pa, isd, out=m_h)
                    np.multiply(a, pa, out=v_h); v_h *= iv
                else:
                    np.subtract(p2, mu, out=b); b *= isd
                    ndtr(b, out=z_h)
                    np.multiply(b, b, out=pb); pb *= -0.5; np.exp(pb, out=pb)
                    np.multiply(pb, isd, out=m_h); np.negative(m_h, out=m_h)
                    np.multiply(b, pb, out=v_h); np.negative(v_h, out=v_h); v_h *= iv
            elif obs_type == 1:
                np.subtract(p1, mu, out=a); a *= isd
                np.multiply(a, a, out=pa); pa *= -0.5; np.exp(pa, out=pa)
                np.negative(a, out=t1); ndtr(t1, out=z_h)
                if p2 is not None and p2 > p1:
                    r_hat = _EXP(-1.0 / (self.qbar_hat if self.qbar_hat > 1.5 else 1.5))
                    np.subtract(p2, mu, out=b); b *= isd
                    np.multiply(b, b, out=pb); pb *= -0.5; np.exp(pb, out=pb)
                    np.negative(b, out=t1); ndtr(t1, out=t2); t2 *= r_hat; z_h -= t2
                    np.multiply(pb, r_hat, out=m_h); np.subtract(pa, m_h, out=m_h); m_h *= isd
                    np.multiply(a, pa, out=v_h); np.multiply(b, pb, out=t1); t1 *= r_hat; v_h -= t1; v_h *= iv
                else:
                    np.multiply(pa, isd, out=m_h)
                    np.multiply(a, pa, out=v_h); v_h *= iv
            else:
                np.subtract(p1, mu, out=a); a *= isd
                np.multiply(a, a, out=pa); pa *= -0.5; np.exp(pa, out=pa)
                ndtr(a, out=z_h)
                if p2 is not None and p2 < p1:
                    r_hat = _EXP(-1.0 / (self.qbar_hat if self.qbar_hat > 1.5 else 1.5))
                    np.subtract(p2, mu, out=b); b *= isd
                    np.multiply(b, b, out=pb); pb *= -0.5; np.exp(pb, out=pb)
                    ndtr(b, out=t2); t2 *= r_hat; z_h -= t2
                    np.multiply(pb, r_hat, out=m_h); m_h -= pa; m_h *= isd
                    np.multiply(b, pb, out=v_h); v_h *= r_hat; np.multiply(a, pa, out=t1); v_h -= t1; v_h *= iv
                else:
                    np.multiply(pa, isd, out=m_h); np.negative(m_h, out=m_h)
                    np.multiply(a, pa, out=v_h); np.negative(v_h, out=v_h); v_h *= iv

            if obs_type and best_bid is not None and best_ask is not None and (p2 is not None):
                np.subtract(best_bid, mu, out=a); a *= isd
                np.subtract(best_ask, mu, out=b); b *= isd
                np.multiply(a, a, out=pa); pa *= -0.5; np.exp(pa, out=pa)
                np.multiply(b, b, out=pb); pb *= -0.5; np.exp(pb, out=pb)
                ndtr(b, out=t1); ndtr(a, out=t2); t1 -= t2; z_h += t1
                np.subtract(pa, pb, out=t1); t1 *= isd; m_h += t1
                np.multiply(a, pa, out=t1); np.multiply(b, pb, out=t2); t1 -= t2; t1 *= iv; v_h += t1

            np.maximum(z_h, 0.0, out=z_h)
            Z0 = z_h @ _GL_W
            eps = 0.0001 if obs_type == 0 else 0.01
            om_eps = 1.0 - eps
            Z = self._b_k1
            np.multiply(Z0, om_eps, out=Z); Z += 0.5 * eps
            np.maximum(Z, 1e-30, out=Z)
            inv_Z = self._b_k2
            np.divide(om_eps, Z, out=inv_Z)

            np.multiply(m_h, cf, out=t1); dF = t1 @ _GL_W_M; dF *= inv_Z
            np.multiply(m_h, cl, out=t1); dL = t1 @ _GL_W_M; dL *= inv_Z
            mu_F += dF; mu_L += dL

            np.multiply(v_h, cf, out=t1)
            np.multiply(t1, cf, out=t2); pFF += (t2 @ _GL_W_M) * inv_Z; pFF -= dF * dF; np.maximum(pFF, 1e-4, out=pFF)
            np.multiply(t1, cl, out=t2); pFL += (t2 @ _GL_W_M) * inv_Z; pFL -= dF * dL
            np.multiply(v_h, cl, out=t1); t1 *= cl; pLL += (t1 @ _GL_W_M) * inv_Z; pLL -= dL * dL; np.maximum(pLL, 1e-4, out=pLL)

            lim_fl = self._b_k2
            np.multiply(pFF, pLL, out=lim_fl); np.sqrt(lim_fl, out=lim_fl); lim_fl *= 0.999
            np.minimum(pFL, lim_fl, out=pFL)
            np.negative(lim_fl, out=lim_fl)
            np.maximum(pFL, lim_fl, out=pFL)

            np.log(Z, out=Z)
            self.loglik += Z

        if self.K == 1:
            self.F_hat = float(mu_F[0])
            self.L_hat = float(mu_L[0])
            self.var_F = float(self.pFF[0])
            self.sig2_hat = float(self.m_sig2[0])
            self.b2_hat = float(self.m_b2[0])
            self.Dsig2_hat = float(self.m_Dsig2[0])
        else:
            ll = self._b_k1
            np.subtract(self.loglik, float(self.loglik.max()), out=ll)
            np.maximum(ll, -50.0, out=ll)
            np.exp(ll, out=ll)
            ll *= 1.0 / float(ll.sum())
            fh = float(np.dot(ll, mu_F))
            self.F_hat = fh
            self.L_hat = float(np.dot(ll, mu_L))
            df_m = mu_F - fh
            self.var_F = float(np.dot(ll, self.pFF + df_m * df_m))
            mc = ll @ self._M_const
            self.sig2_hat = float(mc[0])
            self.b2_hat = float(mc[1])
            self.Dsig2_hat = float(mc[2])

        if is_exact and total_qty > 0:
            self.q_n += 1.0
            self.q_s += (total_qty - 0.5) if total_qty > 1.0 else 0.5
            qh = self.q_s / self.q_n
            if qh < self.qbar_min: qh = self.qbar_min
            elif qh > self.qbar_max: qh = self.qbar_max
            self.qbar_hat = qh

        if t >= 400 and (t & 255) == 0 and self.K > 1:
            self._prune_gl_models()

    def on_step(self, api):
        t = int(api.step)
        if t == 1:
            self._init_all(api)
            return []
        if not self.ready:
            self._init_all(api)

        b = api.book()
        mine = api.my_orders()
        tr = api.new_trades()
        my_tr = api.new_my_trades()
        n_my_tr = len(my_tr.step)

        tr_side = tr.side.tolist()
        tr_px = tr.price.tolist()
        tr_qty = tr.qty.tolist()
        best_bid = api.best_bid
        best_ask = api.best_ask

        side = tr_side[-1] if tr_side else 0
        if side:
            touch_after = best_ask if side == 1 else best_bid
            if touch_after is not None and touch_after != tr_px[-1]:
                side = 0

        m_oids = mine.order_id.tolist()
        m_sds = mine.side.tolist()
        m_pxs = mine.price.tolist()
        m_rems = mine.remaining.tolist()

        # --- 1. v054 anchored long-horizon core ---
        mid_raw = api.mid
        mid_v = mid_raw if mid_raw is not None else self.mid
        lo_m = self.slow - 88.0
        hi_m = self.slow + 88.0
        if mid_v < lo_m: mid_v = lo_m
        elif mid_v > hi_m: mid_v = hi_m
        dm = mid_v - self.mid
        if dm > 6.0: dm = 6.0
        elif dm < -6.0: dm = -6.0
        self.mid += dm
        if mid_raw is not None:
            sp_now = best_ask - best_bid
            if sp_now < 1.0: sp_now = 1.0
            elif sp_now > 20.0: sp_now = 20.0
            self.sp += 0.025 * (sp_now - self.sp)

        mf = self.mid - self.fast
        if mf > 30.0: mf = 30.0
        elif mf < -30.0: mf = -30.0
        self.fast += 1.75 * side + 0.037 * mf
        self.slow += 0.003 * (self.fast - self.slow)
        self.sm += 0.045 * (self.mid - self.sm)
        self.med += 0.012 * (self.fast - self.med)

        z0 = self.fast - self.mid
        z1 = self.slow - self.mid
        z2 = self.mid - self.sm
        z3 = float(side)
        z4 = self.med - self.mid
        self.hist.append((self.mid, (z0, z1, z2, z3, z4)))
        if t % 20 == 0 and t > 120:
            batch = self.hist[-100:-80]
            X = np.array([v for _, v in batch], dtype=np.float64)
            Y = np.array([self.hist[-20 + i][0] - m for i, (m, _) in enumerate(batch)], dtype=np.float64)
            np.clip(Y, -35.0, 35.0, out=Y)
            self.hist = self.hist[-100:]
            self.xx *= 0.994
            self.xx += X.T @ X
            self.xy *= 0.994
            self.xy += X.T @ Y
            self.coeffs = np.linalg.solve(self.xx + self.prior, self.xy + self.prhs).tolist()

        c = self.coeffs
        pred = z0 * c[0] + z1 * c[1] + z2 * c[2] + z3 * c[3] + z4 * c[4]
        if pred > 14.0: pred = 14.0
        elif pred < -14.0: pred = -14.0
        anchor = 0.59 * self.fast + 0.41 * self.slow
        ref_long = self.mid + 0.58 * pred + 0.42 * (anchor - self.mid + 0.65 * side)
        if ref_long > anchor + 10.0: ref_long = anchor + 10.0
        elif ref_long < anchor - 10.0: ref_long = anchor - 10.0

        prev_F = self.F_hat
        prev_L = self.L_hat
        self._update_gl_bank(t, best_bid, best_ask, tr_side, tr_px, tr_qty, my_tr, n_my_tr)
        dF_step = self.F_hat - prev_F
        dL_step = self.L_hat - prev_L
        self.f_ema4 += (self.F_hat - self.f_ema4) * _INV_SCALES[0]
        self.f_ema12 += (self.F_hat - self.f_ema12) * _INV_SCALES[1]
        self.l_ema12 += (self.L_hat - self.l_ema12) * _INV_SCALES[1]
        error = self.F_hat + 0.14 * self.L_hat - ref_long
        if error > 32.0: error = 32.0
        elif error < -32.0: error = -32.0
        self.aux.append((ref_long, error))
        if len(self.aux) > 200:
            prev, signal = self.aux.popleft()
            self.xx_aux = 0.9996 * self.xx_aux + 6.0 + signal * signal
            dy = self.mid - prev
            if dy > 45.0: dy = 45.0
            elif dy < -45.0: dy = -45.0
            self.xy_aux = 0.9996 * self.xy_aux + signal * dy
        aux_b = self.xy_aux / self.xx_aux
        if aux_b < 0.0: aux_b = 0.0
        elif aux_b > 0.55: aux_b = 0.55
        ref_long += aux_b * error

        # --- 2. Fast O(1) rival book subtraction ---
        b_bp = b.bid_px
        b_ap = b.ask_px
        if len(b_bp) and len(b_ap):
            bp = b_bp.tolist()
            bq = b.bid_lots.tolist()
            ap = b_ap.tolist()
            aq = b.ask_lots.tolist()
            bp0 = bp[0]; ap0 = ap[0]; nb = len(bp); na = len(ap)
            b_zero = False; a_zero = False
            b_map = None; a_map = None
            for d, p, r in zip(m_sds, m_pxs, m_rems):
                if d == 1:
                    idx = bp0 - p
                    if 0 <= idx < nb and bp[idx] == p:
                        nq = bq[idx] - r; bq[idx] = nq
                        if nq <= 0: b_zero = True
                    else:
                        if b_map is None: b_map = {px_i: ii for ii, px_i in enumerate(bp)}
                        idx = b_map.get(p, -1)
                        if idx >= 0:
                            nq = bq[idx] - r; bq[idx] = nq
                            if nq <= 0: b_zero = True
                else:
                    idx = p - ap0
                    if 0 <= idx < na and ap[idx] == p:
                        nq = aq[idx] - r; aq[idx] = nq
                        if nq <= 0: a_zero = True
                    else:
                        if a_map is None: a_map = {px_i: ii for ii, px_i in enumerate(ap)}
                        idx = a_map.get(p, -1)
                        if idx >= 0:
                            nq = aq[idx] - r; aq[idx] = nq
                            if nq <= 0: a_zero = True
            if b_zero:
                nbp = []; nbq = []
                for px_i, qt_i in zip(bp, bq):
                    if qt_i > 0: nbp.append(px_i); nbq.append(qt_i)
                bp, bq = nbp, nbq
            if a_zero:
                nap = []; naq = []
                for px_i, qt_i in zip(ap, aq):
                    if qt_i > 0: nap.append(px_i); naq.append(qt_i)
                ap, aq = nap, naq
            has_rb = len(bp) > 0
            has_ra = len(ap) > 0
            if not has_rb: bp, bq = [round(self.mid_r - 2.0)], [10]
            if not has_ra: ap, aq = [round(self.mid_r + 2.0)], [10]
        else:
            has_rb = False; has_ra = False
            bp, ap = [round(self.mid_r - 2.0)], [round(self.mid_r + 2.0)]
            bq, aq = [10], [10]

        rbid = bp[0]; rask = ap[0]
        dm_r = 0.5 * (rbid + rask) - self.mid_r
        if dm_r > 5.0: dm_r = 5.0
        elif dm_r < -5.0: dm_r = -5.0
        mid_r = self.mid_r + dm_r
        diff = dm_r

        vol = 0
        for q, d in zip(tr_qty, tr_side):
            vol += q * d

        db0, db1, db2, db3 = _depth_curve(bp, bq)
        da0, da1, da2, da3 = _depth_curve(ap, aq)
        imb0 = 0.5 * (db0 + da0)
        imb1 = 0.5 * (db1 + da1)
        imb2 = 0.5 * (db2 + da2)
        imb3 = 0.5 * (db3 + da3)

        lastprice = float(tr_px[-1]) if side else mid_r
        spr = float(rask - rbid - 3)
        if spr > 3.0: spr = 3.0
        elif spr < -3.0: spr = -3.0
        bq0 = bq[0]; aq0 = aq[0]
        pos = int(api.position)

        f1 = vol * 0.05
        if f1 > 2.0: f1 = 2.0
        elif f1 < -2.0: f1 = -2.0
        f2 = 3.0 if diff > 3.0 else (-3.0 if diff < -3.0 else diff)
        f8 = lastprice - mid_r
        if f8 > 4.0: f8 = 4.0
        elif f8 < -4.0: f8 = -4.0
        f25 = (bq0 - aq0) / 70.0
        if f25 > 2.0: f25 = 2.0
        elif f25 < -2.0: f25 = -2.0
        f26 = (sum(bq) - sum(aq)) / 150.0
        if f26 > 2.0: f26 = 2.0
        elif f26 < -2.0: f26 = -2.0
        f28 = (pos - self.oldpos) / 40.0
        if f28 > 2.0: f28 = 2.0
        elif f28 < -2.0: f28 = -2.0

        if side:
            at_touch = lastprice == (rask if side > 0 else rbid)
            multi = len(tr_side) > 1
            q_last = tr_qty[-1]
            q_s = q_last / 12.0
            f10 = side * (2.0 if q_s > 2.0 else q_s)
            f11 = float(side) if multi else 0.0
            f12 = float(side) if (vol * side < 0) else 0.0
            f16 = float(side) if at_touch else 0.0
            f17 = float(side) if q_last >= 32 else 0.0
            f18 = float(side) if q_last <= 3 else 0.0
            f19 = float(side) if (multi and tr_side[-2] != side) else 0.0
            f20 = float(side) if (multi and tr_side[-2] == side and at_touch) else 0.0
            v21 = (lastprice - mid_r) - side * (rask - rbid) * 0.5
            f21 = 3.0 if v21 > 3.0 else (-3.0 if v21 < -3.0 else v21)
            v22 = side * (diff if diff >= 0.0 else -diff)
            f22 = 3.0 if v22 > 3.0 else (-3.0 if v22 < -3.0 else v22)
            ai1 = imb1 if imb1 >= 0.0 else -imb1
            f23 = side * (2.0 if ai1 > 2.0 else ai1)
            ai3 = imb3 if imb3 >= 0.0 else -imb3
            f24 = side * (2.0 if ai3 > 2.0 else ai3)
        else:
            f10 = f11 = f12 = f16 = f17 = f18 = f19 = f20 = f21 = f22 = f23 = f24 = 0.0

        signs = self.signs; mids = self.mids
        s0 = signs[0] * _INV_SQRT_SCALES[0]; s0 = 3.0 if s0 > 3.0 else (-3.0 if s0 < -3.0 else s0)
        m0s = (mid_r - mids[0]) * _INV_SQRT_SCALES[0]; m0s = 3.0 if m0s > 3.0 else (-3.0 if m0s < -3.0 else m0s)
        s1 = signs[1] * _INV_SQRT_SCALES[1]; s1 = 3.0 if s1 > 3.0 else (-3.0 if s1 < -3.0 else s1)
        m1s = (mid_r - mids[1]) * _INV_SQRT_SCALES[1]; m1s = 3.0 if m1s > 3.0 else (-3.0 if m1s < -3.0 else m1s)
        s2 = signs[2] * _INV_SQRT_SCALES[2]; s2 = 3.0 if s2 > 3.0 else (-3.0 if s2 < -3.0 else s2)
        m2s = (mid_r - mids[2]) * _INV_SQRT_SCALES[2]; m2s = 3.0 if m2s > 3.0 else (-3.0 if m2s < -3.0 else m2s)
        s3 = signs[3] * _INV_SQRT_SCALES[3]; s3 = 3.0 if s3 > 3.0 else (-3.0 if s3 < -3.0 else s3)
        m3s = (mid_r - mids[3]) * _INV_SQRT_SCALES[3]; m3s = 3.0 if m3s > 3.0 else (-3.0 if m3s < -3.0 else m3s)
        s4 = signs[4] * _INV_SQRT_SCALES[4]; s4 = 3.0 if s4 > 3.0 else (-3.0 if s4 < -3.0 else s4)
        m4s = (mid_r - mids[4]) * _INV_SQRT_SCALES[4]; m4s = 3.0 if m4s > 3.0 else (-3.0 if m4s < -3.0 else m4s)

        x = (
            float(side), f1, f2, imb0, imb1, imb2, imb3,
            (bq0 - aq0) / (bq0 + aq0 + 10.0),
            f8, side * spr * 0.5, f10, f11, f12,
            float(self.prev_s), self.prev_dmid, self.prev_imb1,
            f16, f17, f18, f19, f20, f21, f22, f23, f24,
            f25, f26,
            float((1 if bq0 < 10 else 0) - (1 if aq0 < 10 else 0)),
            f28,
            s0, m0s, s1, m1s, s2, m2s, s3, m3s, s4, m4s,
            max(-3.0, min(3.0, self.L_hat / 15.0)),
            max(-3.0, min(3.0, dF_step * 2.5)),
            max(-3.0, min(3.0, (self.F_hat - self.f_ema4) / 1.5)),
            max(-3.0, min(3.0, (self.F_hat - self.f_ema12) / 1.5)),
            max(-3.0, min(3.0, dL_step * 1.5)),
            max(-3.0, min(3.0, (self.L_hat - self.l_ema12) / 3.0)),
            max(-3.0, min(3.0, (self.F_hat - mid_r) / 6.0)),
        )

        self.oldpos = pos; self.prev_s = side; self.prev_dmid = diff; self.prev_imb1 = imb1
        signs[0] += side - signs[0] * _INV_SCALES[0]; mids[0] += (mid_r - mids[0]) * _INV_SCALES[0]
        signs[1] += side - signs[1] * _INV_SCALES[1]; mids[1] += (mid_r - mids[1]) * _INV_SCALES[1]
        signs[2] += side - signs[2] * _INV_SCALES[2]; mids[2] += (mid_r - mids[2]) * _INV_SCALES[2]
        signs[3] += side - signs[3] * _INV_SCALES[3]; mids[3] += (mid_r - mids[3]) * _INV_SCALES[3]
        signs[4] += side - signs[4] * _INV_SCALES[4]; mids[4] += (mid_r - mids[4]) * _INV_SCALES[4]
        self.mid_r = mid_r

        sh_m = self.sh_m; sh_u = self.sh_u
        if self.sh_len < 22:
            idx = self.sh_len
            slot = idx
            sh_m[idx] = mid_r
            sh_u[idx] = x
            self.sh_len = idx + 1
        else:
            head = self.sh_head
            slot = (head + 22) % 23
            sh_m[slot] = mid_r
            sh_u[(head + 22) % 23] = x
            future = (
                0.25 * sh_m[(head + 4) % 23]
                + 0.35 * sh_m[(head + 10) % 23]
                + 0.20 * sh_m[(head + 16) % 23]
                + 0.20 * mid_r
            )
            m0 = sh_m[head]
            _err = abs(future - self.predicted[head])
            if _err > 8.0: _err = 8.0
            self.mae += (_err - self.mae) * 0.00125
            u0 = sh_u[head]
            u00 = u0[0]
            if u00:
                dv = (future - m0) * u00
                if dv > 14.0: dv = 14.0
                elif dv < -14.0: dv = -14.0
                denom = 350 + t
                self.impact += (dv - self.impact) / (3000 if denom > 3000 else denom)
            self.far_y.append(0.25 * sh_m[(head + 4) % 23] + 0.35 * sh_m[(head + 8) % 23] + 0.20 * sh_m[(head + 12) % 23] + 0.20 * sh_m[(head + 20) % 23] - m0)
            self.u_list.append(u0)
            self.y_list.append(0.25 * sh_m[(head + 2) % 23] + 0.35 * sh_m[(head + 4) % 23] + 0.20 * sh_m[(head + 8) % 23] + 0.20 * sh_m[(head + 14) % 23] - m0)
            self.sh_head = (head + 1) % 23
            if (t & 31) == 0:
                ub = np.array(self.u_list, dtype=np.float64)
                yb = np.array(self.y_list, dtype=np.float64)
                self.a_sh *= 0.994
                self.c_sh *= 0.994
                self.a_sh += self._a_inj
                self.c_sh += self._c_inj
                self.a_sh += ub.T @ ub
                self.c_sh += ub.T @ yb
                self.u_list.clear()
                self.y_list.clear()
                self.w_sh = np.linalg.solve(self.a_sh, self.c_sh)
                ucore = ub[:, self.core_idx]
                self.ac *= 0.9801
                self.cc *= 0.9801
                self.ac += self.ac0 + ucore.T @ ucore
                self.cc += self.cc0 + ucore.T @ np.asarray(self.far_y)
                self.far_y.clear()
                core = np.linalg.solve(self.ac, self.cc)
                self.w_sh[self.core_idx] += core
                self.w_sh *= 0.5
                self.w_sh_list = self.w_sh.tolist()

        w = self.w_sh_list
        dot_sh = sum(map(_MUL, x, w))
        if dot_sh > 6.0: dot_sh = 6.0
        elif dot_sh < -6.0: dot_sh = -6.0
        m_short = mid_r + dot_sh
        self.predicted[slot] = m_short

        dm_sr = m_short - ref_long
        if dm_sr > 6.0: dm_sr = 6.0
        elif dm_sr < -6.0: dm_sr = -6.0
        ref = ref_long + _SHORT_ALPHA * dm_sr

        if n_my_tr > 0:
            for d, p, q, agg, oid in zip(my_tr.side.tolist(), my_tr.price.tolist(), my_tr.qty.tolist(), my_tr.aggressive.tolist(), my_tr.order_id.tolist()):
                if agg:
                    frac = self.prev_ioc_b if d == 1 else self.prev_ioc_a
                else:
                    frac = self._frac_passive(d, p)
                    if oid in self.stale:
                        b0, a0 = self.prev_spec_b, self.prev_spec_a
                        self.prev_spec_b, self.prev_spec_a = self.prior_b, self.prior_a
                        frac = self._frac_passive(d, p)
                        self.prev_spec_b, self.prev_spec_a = b0, a0
                self.part += d * q * frac

        equity = float(api.cash) + pos * anchor
        short_pos = round(self.part / _WEIGHT)
        pos = round((pos - self.part) / _WEIGHT)
        sig_r = math.sqrt(self.sig2_hat) / 0.70710678
        if sig_r < 0.80: sig_r = 0.80
        elif sig_r > 1.30: sig_r = 1.30
        std_f = math.sqrt(self.var_F)
        vf_damp = 1.0 - 0.018 * (std_f - 10.0) if std_f > 10.0 else 1.0
        if vf_damp < 0.72: vf_damp = 0.72
        lim = ((equity - self.bust_level) / 115.0) * vf_damp
        if lim < 75.0: lim = 75.0
        elif lim > 750.0: lim = 750.0
        self.held += 0.013 * (pos - self.held)
        inv_s = 500.0 / lim
        if inv_s < 1.0: inv_s = 1.0
        var_r = 2.0 * self.sig2_hat
        if var_r < 1.0: var_r = 1.0
        elif var_r > 1.85: var_r = 1.85
        center = ref - (0.0050 * pos + 0.0075 * var_r * self.held) * inv_s
        f_dev = self.F_hat - mid_r
        if f_dev > 20.0: f_dev = 20.0
        elif f_dev < -20.0: f_dev = -20.0
        merton_score = self.b2_hat / (self.Dsig2_hat + self.var_F + 1.0)
        short_m = (merton_score - 0.15) / 0.65
        if short_m < 0.25: short_m = 0.25
        elif short_m > 1.30: short_m = 1.30
        off = self.sp * 0.43
        if off < 1.65: off = 1.65
        elif off > 4.0: off = 4.0
        q_raw = lim / 17.5
        if q_raw < 6.0: q_raw = 6.0
        elif q_raw > 36.0: q_raw = 36.0
        qty = round(q_raw)
        if qty > self.qmax: qty = self.qmax

        bid = round(center - off - 0.24)
        ask = round(center + off + 0.24)
        better_bid = round(center - off + 0.20)
        better_ask = round(center + off - 0.20)
        for d, p in zip(m_sds, m_pxs):
            if d == 1:
                if p == better_bid: bid = better_bid
            elif p == better_ask:
                ask = better_ask

        if has_ra and bid >= rask: bid = rask - 1
        if has_rb and ask <= rbid: ask = rbid + 1
        if bid >= ask: bid = ask - 1

        sp_v = abs(mid_r - mids[2]) * 0.25
        self.speed += ((5.0 if sp_v > 5.0 else sp_v) - self.speed) / 500.0
        self.still += ((1.0 if diff == 0.0 else 0.0) - self.still) / 100.0
        ad = diff if diff >= 0.0 else -diff
        jv = ad - 2.0
        self.jumps += ((jv * jv if jv > 0.0 else 0.0) - self.jumps) / 150.0
        d1 = (abs(mid_r - mids[1]) - 19.0) / 14.0
        if d1 < 0.0: d1 = 0.0
        elif d1 > 1.0: d1 = 1.0
        d2 = (self.still - 0.81) * 8.0
        if d2 < 0.0: d2 = 0.0
        elif d2 > 1.0: d2 = 1.0
        d3 = (self.jumps - 0.42) * 2.0
        if d3 < 0.0: d3 = 0.0
        elif d3 > 1.0: d3 = 1.0
        dg = self.danger * 0.997
        if d1 > dg: dg = d1
        if d2 > dg: dg = d2
        if d3 > dg: dg = d3
        self.danger = dg

        sc = (equity - 47000.0) / 61000.0
        if sc < 0.22: sc = 0.22
        elif sc > 1.25: sc = 1.25
        scale = sc * (1.0 - 0.8 * dg)
        reserve = (equity - 76000.0) / 22000.0
        if reserve < 0.0: reserve = 0.0
        elif reserve > 1.0: reserve = 1.0
        limit = int(600.0 * scale * reserve)
        eq_b = (equity - 100000.0) / 30000.0
        if eq_b < 0.0: eq_b = 0.0
        elif eq_b > 1.0: eq_b = 1.0
        sv_r = 1.0 + 0.60 * (self.sig2_hat - 0.50) if self.sig2_hat > 0.50 else 1.0
        if sv_r > 1.50: sv_r = 1.50
        fv = m_short - (short_pos + 0.30 * pos) * (0.00165 * sv_r) / scale + ((0.115 + 0.025 * eq_b + 0.04 * max(0.0, min(1.0, (equity - 120000.0) / 35000.0))) * short_m) * f_dev
        self.short_held += 0.013 * (short_pos - self.short_held)
        fv -= (-0.0015) * (short_pos - self.short_held) * sv_r / scale
        eq_t = (125000.0 - equity) / 35000.0
        if eq_t > 0.0:
            if eq_t > 1.0: eq_t = 1.0
            _vf_f = var_r - 1.0
            if _vf_f > 1.0: _vf_f = 1.0
            fv -= (0.0020 + 0.0040 * (dg if dg > _vf_f else _vf_f)) * self.short_held * eq_t
        fv_d = fv - mids[3]
        if fv_d > 45.0: fv_d = 45.0
        elif fv_d < -45.0: fv_d = -45.0
        fv = mids[3] + fv_d

        w_adj = (self.speed - 1.15) * 0.38 + (self.impact - 1.5) * 0.75
        if w_adj > 0.78: w_adj = 0.78
        elif w_adj < -0.78: w_adj = -0.78
        _xw = 0.65 * (sig_r - 1.0) if sig_r > 1.0 else 0.0
        width = 1.90 + w_adj + dg + _xw
        lot_r = round((36.0 - 26.0 * dg) * reserve * max(1.0, 0.5 + 0.05 * self.qbar_hat))
        lot = lot_r if lot_r > 10 else 10
        edge = 0.22 + 0.42 * dg

        pmin = self.pmin; pmax = self.pmax; max_agg = self.max_agg
        takes = []

        self.prior_b, self.prior_a = self.prev_spec_b, self.prev_spec_a
        room_b = int(lim - pos)
        space_b = limit - short_pos
        lt_b = int(((center - rask) - 0.10) / 0.006)
        if lt_b < 0: lt_b = 0
        else:
            if lt_b > room_b: lt_b = room_b
            if lt_b > max_agg: lt_b = max_agg
            if lt_b < 0: lt_b = 0
        if (fv - rask) >= edge + (0.12 if (lt_b == 0 and self.F_hat < rask) else 0.0):
            st_b = space_b - lot
            if st_b > max_agg: st_b = max_agg
            if st_b < 0: st_b = 0
        else:
            st_b = 0
        tot_b = lt_b + st_b
        if has_ra and tot_b >= 2:
            self.prev_ioc_b = st_b / tot_b
            q_ioc = round(_WEIGHT * tot_b)
            takes.append(api.buy_ioc(rask, max_agg if q_ioc > max_agg else q_ioc))
        else:
            self.prev_ioc_b = 0.5

        other_b = round(fv - width - 0.08)
        other_a = round(fv + width + 0.08)
        keep_b = round(fv - width + 0.08)
        keep_a = round(fv + width - 0.08)
        if keep_b != other_b or keep_a != other_a:
            for d, p in zip(m_sds, m_pxs):
                if d == 1 and p == keep_b:
                    other_b = keep_b
                elif d == -1 and p == keep_a:
                    other_a = keep_a
        if has_ra and other_b >= rask: other_b = rask - 1
        if room_b > 0:
            ex_b = 24 * qty
            ex_b2 = (room_b * 6) // 5
            cap_lb = room_b + (ex_b if ex_b < ex_b2 else ex_b2)
        else:
            cap_lb = 0
        self.prev_spec_b = (bid, cap_lb, qty, other_b, space_b, lot)

        b_lo = bid - 43 if (bid - 43) < (other_b - 19) else (other_b - 19)
        b_hi = bid if bid > other_b else other_b
        if b_lo < pmin: b_lo = pmin
        if b_hi > pmax: b_hi = pmax
        b_span = b_hi - b_lo + 1
        if b_span > 0:
            tb = [0] * b_span
            if cap_lb > 0:
                sz_l = round(qty * _WEIGHT)
                if sz_l > 0:
                    nf = cap_lb // qty
                    if nf > 44: nf = 44
                    if nf > 0:
                        i1 = bid - b_lo + 1
                        i0 = i1 - nf
                        if i0 < 0: i0 = 0
                        if i1 > b_span: i1 = b_span
                        if i1 > i0:
                            tb[i0:i1] = [sz_l] * (i1 - i0)
                    if nf < 44:
                        rem = cap_lb - nf * qty
                        if rem > 0:
                            sz_r = round(rem * _WEIGHT)
                            idx = bid - nf - b_lo
                            if sz_r > 0 and 0 <= idx < b_span:
                                tb[idx] += sz_r
            if space_b > 0:
                sz_s = round(lot * _WEIGHT)
                if sz_s > 0:
                    nf = space_b // lot
                    if nf > 20: nf = 20
                    if nf > 0:
                        i1 = other_b - b_lo + 1
                        i0 = i1 - nf
                        if i0 < 0: i0 = 0
                        if i1 > b_span: i1 = b_span
                        for k in range(i0, i1):
                            tb[k] += sz_s
                    if nf < 20:
                        rem = space_b - nf * lot
                        if rem > 0:
                            sz_r = round(rem * _WEIGHT)
                            idx = other_b - nf - b_lo
                            if sz_r > 0 and 0 <= idx < b_span:
                                tb[idx] += sz_r
        else:
            tb = []
            b_span = 0

        room_a = int(lim + pos)
        space_a = limit + short_pos
        lt_a = int(((rbid - center) - 0.10) / 0.006)
        if lt_a < 0: lt_a = 0
        else:
            if lt_a > room_a: lt_a = room_a
            if lt_a > max_agg: lt_a = max_agg
            if lt_a < 0: lt_a = 0
        if (rbid - fv) >= edge + (0.12 if (lt_a == 0 and self.F_hat > rbid) else 0.0):
            st_a = space_a - lot
            if st_a > max_agg: st_a = max_agg
            if st_a < 0: st_a = 0
        else:
            st_a = 0
        tot_a = lt_a + st_a
        if has_rb and tot_a >= 2:
            self.prev_ioc_a = st_a / tot_a
            q_ioc = round(_WEIGHT * tot_a)
            takes.append(api.sell_ioc(rbid, max_agg if q_ioc > max_agg else q_ioc))
        else:
            self.prev_ioc_a = 0.5

        if has_rb and other_a <= rbid: other_a = rbid + 1
        if room_a > 0:
            ex_a = 24 * qty
            ex_a2 = (room_a * 6) // 5
            cap_la = room_a + (ex_a if ex_a < ex_a2 else ex_a2)
        else:
            cap_la = 0
        self.prev_spec_a = (ask, cap_la, qty, other_a, space_a, lot)

        a_lo = ask if ask < other_a else other_a
        a_hi = ask + 43 if (ask + 43) > (other_a + 19) else (other_a + 19)
        if a_lo < pmin: a_lo = pmin
        if a_hi > pmax: a_hi = pmax
        a_span = a_hi - a_lo + 1
        if a_span > 0:
            ta = [0] * a_span
            if cap_la > 0:
                sz_l = round(qty * _WEIGHT)
                if sz_l > 0:
                    nf = cap_la // qty
                    if nf > 44: nf = 44
                    if nf > 0:
                        i0 = ask - a_lo
                        i1 = i0 + nf
                        if i0 < 0: i0 = 0
                        if i1 > a_span: i1 = a_span
                        if i1 > i0:
                            ta[i0:i1] = [sz_l] * (i1 - i0)
                    if nf < 44:
                        rem = cap_la - nf * qty
                        if rem > 0:
                            sz_r = round(rem * _WEIGHT)
                            idx = ask + nf - a_lo
                            if sz_r > 0 and 0 <= idx < a_span:
                                ta[idx] += sz_r
            if space_a > 0:
                sz_s = round(lot * _WEIGHT)
                if sz_s > 0:
                    nf = space_a // lot
                    if nf > 20: nf = 20
                    if nf > 0:
                        i0 = other_a - a_lo
                        i1 = i0 + nf
                        if i0 < 0: i0 = 0
                        if i1 > a_span: i1 = a_span
                        for k in range(i0, i1):
                            ta[k] += sz_s
                    if nf < 20:
                        rem = space_a - nf * lot
                        if rem > 0:
                            sz_r = round(rem * _WEIGHT)
                            idx = other_a + nf - a_lo
                            if sz_r > 0 and 0 <= idx < a_span:
                                ta[idx] += sz_r
        else:
            ta = []
            a_span = 0

        ops = []
        cancel = api.cancel
        amend = api.amend
        open_n = len(m_oids)
        ret_b = [False] * b_span
        ret_a = [False] * a_span
        kept = []
        for oid, d, p, q in zip(m_oids, m_sds, m_pxs, m_rems):
            if d == 1:
                idx = p - b_lo
                if 0 <= idx < b_span:
                    missing = tb[idx]
                    if missing == 0:
                        ops.append(cancel(oid)); open_n -= 1
                    else:
                        ret_b[idx] = True
                        kept.append((rbid - p, oid))
                        if q > missing:
                            ops.append(amend(oid, missing))
                        tb[idx] = missing - q if missing > q else 0
                else:
                    ops.append(cancel(oid)); open_n -= 1
            else:
                idx = p - a_lo
                if 0 <= idx < a_span:
                    missing = ta[idx]
                    if missing == 0:
                        ops.append(cancel(oid)); open_n -= 1
                    else:
                        ret_a[idx] = True
                        kept.append((p - rask, oid))
                        if q > missing:
                            ops.append(amend(oid, missing))
                        ta[idx] = missing - q if missing > q else 0
                else:
                    ops.append(cancel(oid)); open_n -= 1

        self.stale = {op[1]: True for op in ops if op[0] == 'cancel'}
        if takes:
            ops.extend(takes)

        c_lo = center - 4.0
        c_hi = center + 4.0
        buy = api.buy
        sell = api.sell
        max_open = self.max_open
        ksorted = False
        n_max = b_span if b_span > a_span else a_span
        for k in range(n_max):
            if k < b_span:
                idx = b_span - 1 - k
                q = tb[idx]
                if q >= 10:
                    p = b_lo + idx
                    if (not ret_b[idx]) or (c_lo < p < c_hi):
                        if open_n < max_open:
                            ops.append(buy(p, q)); open_n += 1
                        elif rbid - p <= 6:
                            if not ksorted:
                                kept.sort(); ksorted = True
                            if kept and kept[-1][0] >= 16:
                                eo = kept.pop()[1]
                                ops.append(cancel(eo)); self.stale[eo] = True
                                ops.append(buy(p, q))
            if k < a_span:
                q = ta[k]
                if q >= 10:
                    p = a_lo + k
                    if (not ret_a[k]) or (c_lo < p < c_hi):
                        if open_n < max_open:
                            ops.append(sell(p, q)); open_n += 1
                        elif p - rask <= 6:
                            if not ksorted:
                                kept.sort(); ksorted = True
                            if kept and kept[-1][0] >= 16:
                                eo = kept.pop()[1]
                                ops.append(cancel(eo)); self.stale[eo] = True
                                ops.append(sell(p, q))

        if len(ops) > self.max_ops:
            ops = ops[: self.max_ops]
        return ops
