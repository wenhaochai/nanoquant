"""v036: v035 + graduated passive ladder [0.40, 0.70, 1.0, 1.0, 1.0] to cut touch adverse selection."""
from math import sqrt, log, exp, pi
import numpy as np
from scipy.special import erfc, erfcx

INV_SQRT2 = 1.0 / sqrt(2.0)
INV_SQ2PI = 1.0 / sqrt(2.0 * pi)
_GH1 = (-sqrt(3.0), 0.0, sqrt(3.0))
_GW1 = (1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0)
_XI0 = np.array([x for x in _GH1 for _ in _GH1], dtype=np.float64)[None, :]
_XI1 = np.array([y for _ in _GH1 for y in _GH1], dtype=np.float64)[None, :]
_GW = np.array([wx * wy for wx in _GW1 for wy in _GW1], dtype=np.float64)[None, :]


def clip(x, lo, hi):
    return hi if x > hi else (lo if x < lo else x)


def _log_pts(lo, hi, n):
    llo, lhi = log(lo), log(hi)
    return [exp(llo + (i + 0.5) / n * (lhi - llo)) for i in range(n)]


def _emg_surv(p, F, L, s):
    u = (p - F) / s
    absL = np.abs(L)
    small = absL < 1e-4 * s
    pos = L > 0.0
    u_eff = np.where(pos, u, -u)
    inv_a = s / np.where(small, 1.0, absL)
    t = (inv_a - u_eff) * INV_SQRT2
    ex = np.minimum(-u_eff * inv_a + 0.5 * inv_a * inv_a, 0.0)
    gh = 0.5 * np.exp(np.maximum(-0.5 * u_eff * u_eff, -700.0))
    term2 = np.where(
        t >= 0.0,
        gh * erfcx(np.maximum(t, 0.0)),
        np.exp(ex) - gh * erfcx(np.maximum(-t, 0.0)),
    )
    sp = 0.5 * erfc(u_eff * INV_SQRT2) + term2
    res = np.where(small, 0.5 * erfc(u * INV_SQRT2), np.where(pos, sp, 1.0 - sp))
    return np.minimum(np.maximum(res, 0.0), 1.0)


class _BMAGaussFilter:
    def __init__(self):
        self.ready = False
        self.x0_hat = 1000.0
        self.x1_hat = 0.0

    def init(self, sig2, s2, b2, rho, q11, fv0):
        K = len(sig2)
        self.sig2 = sig2.copy()
        self.s2 = s2.copy()
        self.rho = rho.copy()
        self.rho2 = rho * rho
        self.q11 = q11.copy()
        self.x0 = np.full(K, fv0, dtype=np.float64)
        self.x1 = np.zeros(K, dtype=np.float64)
        self.p00 = np.ones(K, dtype=np.float64)
        self.p01 = np.zeros(K, dtype=np.float64)
        self.p11 = b2.copy()
        self.loglik = np.zeros(K, dtype=np.float64)
        self.x0_hat = fv0
        self.x1_hat = 0.0
        self.ready = True

    def step(self, tr, bb, ba):
        rho = self.rho
        self.x1 *= rho
        p00 = self.p00 + self.sig2
        p01 = self.p01 * rho
        p11 = self.p11 * self.rho2 + self.q11

        n = len(tr.side)
        if n == 0:
            if bb is None and ba is None:
                self.p00, self.p01, self.p11 = p00, p01, p11
                return
            lo, hi = (float(bb) if bb is not None else None), (float(ba) if ba is not None else None)
        else:
            sides = tr.side
            prices = tr.price
            s = int(sides[n - 1])
            ext = int(prices[n - 1])
            i = n - 1
            while i >= 0 and int(sides[i]) == s:
                p = int(prices[i])
                if (s > 0 and p > ext) or (s < 0 and p < ext):
                    ext = p
                i -= 1
            lo, hi = (ext + 0.5, None) if s > 0 else (None, ext - 0.5)

        mu = self.x0 + self.x1
        R = self.s2 + self.x1 * self.x1
        S = p00 + 2.0 * p01 + p11 + R
        sd = np.sqrt(S)

        if lo is not None:
            a = (lo - mu) / sd
            cdf_a = 0.5 * erfc(-a * INV_SQRT2)
            pa = np.exp(np.maximum(-0.5 * a * a, -700.0)) * INV_SQ2PI
            aa = a * pa
        else:
            a = None
            cdf_a = 0.0
            pa = 0.0
            aa = 0.0

        if hi is not None:
            b = (hi - mu) / sd
            cdf_b = 0.5 * erfc(-b * INV_SQRT2)
            pb = np.exp(np.maximum(-0.5 * b * b, -700.0)) * INV_SQ2PI
            bb_t = b * pb
        else:
            b = None
            cdf_b = 1.0
            pb = 0.0
            bb_t = 0.0

        Z = np.maximum(cdf_b - cdf_a, 0.0)
        valid = Z >= 1e-12
        Z_safe = np.where(valid, Z, 1.0)
        ratio = (pa - pb) / Z_safe
        ym = mu + sd * ratio
        yv = np.maximum(S * (1.0 + (aa - bb_t) / Z_safe - ratio * ratio), 1e-6 * S)

        if not np.all(valid):
            if lo is not None and hi is not None:
                ym_fb = np.full_like(mu, 0.5 * (lo + hi))
                yv_fb = np.full_like(S, max((hi - lo) ** 2 / 12.0, 1e-3))
            elif lo is not None:
                ym_fb = np.where(a > 8.0, lo + sd * 0.1, mu)
                yv_fb = np.where(a > 8.0, (sd * 0.1) ** 2, S)
            else:
                ym_fb = np.where(b < -8.0, hi - sd * 0.1, mu)
                yv_fb = np.where(b < -8.0, (sd * 0.1) ** 2, S)
            ym = np.where(valid, ym, ym_fb)
            yv = np.where(valid, yv, yv_fb)

        c0 = p00 + p01
        c1 = p01 + p11
        k0 = c0 / S
        k1 = c1 / S
        d = ym - mu
        self.x0 += k0 * d
        self.x1 += k1 * d
        f = np.clip((S - yv) / S, 0.0, 1.0)
        self.p00 = np.maximum(p00 - k0 * c0 * f, 1e-4)
        self.p01 = p01 - k0 * c1 * f
        self.p11 = np.maximum(p11 - k1 * c1 * f, 1e-4)

        self.loglik = 0.9997 * self.loglik + np.log(0.98 * Z + 0.01)
        ll = self.loglik - np.max(self.loglik)
        wt = np.exp(np.maximum(ll, -50.0))
        wt /= np.sum(wt)
        self.x0_hat = float(np.dot(wt, self.x0))
        self.x1_hat = float(np.dot(wt, self.x1))


class Bot:
    def __init__(self, **kwargs):
        self.emg_ready = False
        self.gfilt = _BMAGaussFilter()

    def _init_emg(self, api):
        self.npc_max = int(api.npc_max_lots)
        sigmas = _log_pts(api.sigma_range[0], api.sigma_range[1], 3)
        ss = _log_pts(api.s_range[0], api.s_range[1], 3)
        bs = _log_pts(api.b_range[0], api.b_range[1], 2)
        Ds = _log_pts(api.D_range[0], api.D_range[1], 2)
        grid = [(sg, s_, b_, D_) for sg in sigmas for s_ in ss for b_ in bs for D_ in Ds]
        K = len(grid)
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
        qbar0 = sqrt(api.qbar_range[0] * api.qbar_range[1])
        self.qbar_min = float(api.qbar_range[0])
        self.qbar_max = float(api.qbar_range[1])
        self.q_n = 4.0
        self.q_s = 4.0 * max(qbar0 - 0.5, 1.0)
        self.qbar_hat = qbar0
        self.F_hat = fv0
        self.L_hat = 0.0
        self.gfilt.init(self.m_sig2, self.m_s * self.m_s, self.m_b * self.m_b, self.m_rho, self.m_qlam, fv0)
        self.emg_ready = True

    def _update_emg(self, api, tr):
        n_tr = len(tr.step)
        best_bid, best_ask = api.best_bid, api.best_ask
        my_tr = api.new_my_trades()
        n_my_agg = 0
        if len(my_tr.step) > 0:
            am = my_tr.aggressive
            if np.any(am):
                n_my_agg = int(np.sum(am))
                ma_px = my_tr.price[am]
                ma_qty = my_tr.qty[am]
                ma_sd = my_tr.side[am]
        start_idx = 0
        if n_my_agg > 0 and n_tr > 0:
            j = 0
            for i in range(n_tr):
                if tr.side[i] == ma_sd[j] and tr.price[i] == ma_px[j] and tr.qty[i] == ma_qty[j]:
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
            last_side = int(tr.side[n_tr - 1])
            last_px = int(tr.price[n_tr - 1])
            total_qty = int(tr.qty[n_tr - 1])
            idx = n_tr - 1
            while idx > start_idx:
                if int(tr.side[idx - 1]) != last_side:
                    break
                p_px, c_px = int(tr.price[idx - 1]), int(tr.price[idx])
                if (last_side == 1 and p_px > c_px) or (last_side == -1 and p_px < c_px):
                    break
                nq = total_qty + int(tr.qty[idx - 1])
                if nq > self.npc_max:
                    break
                total_qty = nq
                idx -= 1
            if last_side == 1:
                if best_ask is not None and best_ask < last_px:
                    obs_type, p1, p2, total_qty = 0, (float(best_bid) if best_bid is not None else None), float(best_ask), 0
                elif total_qty >= self.npc_max:
                    obs_type, p1, p2 = 1, float(last_px), None
                elif best_ask is not None and best_ask == last_px:
                    obs_type, p1, p2, is_exact = 1, float(last_px), None, True
                else:
                    obs_type, p1, p2 = 1, float(last_px), (float(best_ask) if best_ask is not None else None)
            else:
                if best_bid is not None and best_bid > last_px:
                    obs_type, p1, p2, total_qty = 0, float(best_bid), (float(best_ask) if best_ask is not None else None), 0
                elif total_qty >= self.npc_max:
                    obs_type, p1, p2 = -1, float(last_px), None
                elif best_bid is not None and best_bid == last_px:
                    obs_type, p1, p2, is_exact = -1, float(last_px), None, True
                else:
                    obs_type, p1, p2 = -1, float(last_px), (float(best_bid) if best_bid is not None else None)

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
        r_hat = exp(-1.0 / max(1.5, self.qbar_hat))

        if obs_type == 0:
            sb = _emg_surv(p1, F_pts, L_pts, s_col) if p1 is not None else 1.0
            sa = _emg_surv(p2, F_pts, L_pts, s_col) if p2 is not None else 0.0
            lik = sb - sa
        elif obs_type == 1:
            s1 = _emg_surv(p1, F_pts, L_pts, s_col)
            lik = s1 - r_hat * _emg_surv(p2, F_pts, L_pts, s_col) if p2 is not None else s1
        else:
            s1 = 1.0 - _emg_surv(p1, F_pts, L_pts, s_col)
            lik = s1 - r_hat * (1.0 - _emg_surv(p2, F_pts, L_pts, s_col)) if p2 is not None else s1

        lik = 0.98 * np.maximum(lik, 0.0) + 0.01
        w_raw = _GW * lik
        Z = np.sum(w_raw, axis=1)
        nw = w_raw / np.maximum(Z, 1e-30)[:, None]
        post_F = np.sum(nw * F_pts, axis=1)
        post_L = np.sum(nw * L_pts, axis=1)
        dF = F_pts - post_F[:, None]
        dL = L_pts - post_L[:, None]
        self.mu_F = post_F
        self.mu_L = post_L
        self.pFF = np.maximum(np.sum(nw * dF * dF, axis=1), 1e-4)
        self.pFL = np.sum(nw * dF * dL, axis=1)
        self.pLL = np.maximum(np.sum(nw * dL * dL, axis=1), 1e-4)

        self.loglik = 0.9997 * self.loglik + np.log(np.maximum(Z, 1e-30))
        ll = self.loglik - np.max(self.loglik)
        wt = np.exp(np.maximum(ll, -50.0))
        wt /= np.sum(wt)
        self.weights = wt

        if is_exact and total_qty > 0:
            self.q_n += 1.0
            self.q_s += max(total_qty - 0.5, 0.5)
            self.qbar_hat = clip(self.q_s / self.q_n, self.qbar_min, self.qbar_max)

        self.F_hat = float(np.dot(wt, post_F))
        self.L_hat = float(np.dot(wt, post_L))

    def on_step(self, api):
        t = api.step
        if t == 1:
            self._init_emg(api)
            return []
        tr = api.new_trades()
        mine = api.my_orders()
        if not self.emg_ready:
            self._init_emg(api)
        self._update_emg(api, tr)
        self.gfilt.step(tr, api.best_bid, api.best_ask)

        if t == 2:
            fv0 = float(api.fv0)
            self.mid = self.fast = self.slow = self.sm = self.med = fv0
            self.hist = []
            self.xx = np.zeros((5, 5), dtype=np.float64)
            self.xy = np.zeros(5, dtype=np.float64)
            self.coeffs = [0.5, 0.16, 0.0, 0.65, 0.0]
            self.prior = np.diag([22000.0, 48000.0, 26000.0, 3500.0, 29000.0])
            self.prhs = self.prior @ self.coeffs
            self.sp = 5.0
            self.held = 0.0
            self.mhist = []
            self.rxx = np.zeros((2, 2), dtype=np.float64)
            self.rxy = np.zeros(2, dtype=np.float64)
            self.rprior = np.diag([20000.0, 40000.0])
            self.w_emg = 0.0
            self.w_gau = 0.0

        side = int(tr.side[-1]) if len(tr.side) else 0
        mid = api.mid if api.mid is not None else self.mid
        mid = clip(mid, self.slow - 88.0, self.slow + 88.0)
        jump = 16.0 if (api.mid is not None and api.best_ask - api.best_bid <= 12) else 6.0
        self.mid += clip(mid - self.mid, -jump, jump)
        if api.mid is not None:
            self.sp += 0.025 * (clip(api.best_ask - api.best_bid, 1.0, 20.0) - self.sp)
        self.fast += 1.75 * side + 0.037 * clip(self.mid - self.fast, -30.0, 30.0)
        self.slow += 0.003 * (self.fast - self.slow)
        self.sm += 0.045 * (self.mid - self.sm)
        self.med += 0.012 * (self.fast - self.med)

        z = (self.fast - self.mid, self.slow - self.mid, self.mid - self.sm, float(side), self.med - self.mid)
        self.hist.append((self.mid, z))
        if t % 20 == 0 and t > 120:
            batch = self.hist[-100:-80]
            X = np.array([v for _, v in batch], dtype=np.float64)
            Y = np.array([self.hist[-20 + i][0] - m for i, (m, _) in enumerate(batch)], dtype=np.float64)
            Y = np.clip(Y, -35.0, 35.0)
            self.hist = self.hist[-100:]
            self.xx = 0.999 * self.xx + X.T @ X
            self.xy = 0.999 * self.xy + X.T @ Y
            self.coeffs = np.linalg.solve(self.xx + self.prior, self.xy + self.prhs).tolist()

        pred = sum(i * j for i, j in zip(z, self.coeffs))
        anchor = 0.59 * self.fast + 0.41 * self.slow
        ref_a = self.mid + 0.58 * clip(pred, -14.0, 14.0) + 0.42 * (anchor - self.mid + 0.65 * side)
        ref_a = clip(ref_a, anchor - 10.0, anchor + 10.0)

        d_emg = clip((self.F_hat + 0.14 * self.L_hat) - ref_a, -14.0, 14.0)
        d_gau = clip((self.gfilt.x0_hat + 0.14 * self.gfilt.x1_hat) - ref_a, -14.0, 14.0)
        self.mhist.append((self.mid, ref_a, d_emg, d_gau))
        if t % 20 == 0 and t > 160:
            batch = self.mhist[-120:-100]
            DX = np.array([[b[2], b[3]] for b in batch], dtype=np.float64)
            dy = np.array([self.mhist[-20 + i][0] - b[1] for i, b in enumerate(batch)], dtype=np.float64)
            dy = np.clip(dy, -35.0, 35.0)
            self.mhist = self.mhist[-120:]
            self.rxx = 0.999 * self.rxx + DX.T @ DX
            self.rxy = 0.999 * self.rxy + DX.T @ dy
            w = np.linalg.solve(self.rxx + self.rprior, self.rxy)
            w0 = clip(float(w[0]), 0.0, 0.65)
            w1 = clip(float(w[1]), 0.0, 0.30)
            sw = w0 + w1
            if sw > 0.45:
                s_norm = 0.45 / sw
                w0 *= s_norm
                w1 *= s_norm
            self.w_emg, self.w_gau = w0, w1
        warm = clip((t - 300.0) / 600.0, 0.0, 1.0)
        ref = ref_a + warm * (self.w_emg * d_emg + self.w_gau * d_gau) - 0.16 * side

        pos = int(api.position)
        self.held += 0.013 * (pos - self.held)
        equity = float(api.cash) + pos * anchor
        lim = clip((equity - api.bust_level) / 115.0, 75.0, 750.0)
        sc = max(1.0, 500.0 / lim) * clip((api.T - t) / 5000.0, 0.2, 1.0)

        center = ref - (0.001 * pos + 0.007 * self.held) * sc
        ops = []
        sim_pos = pos
        for d, px, take in ((1, api.best_ask, api.buy_ioc), (-1, api.best_bid, api.sell_ioc)):
            if px is None:
                continue
            edge = d * (center - px)
            amount = min(int(lim - d * pos), api.max_aggressive_lots, int((edge - 0.10) / 0.006))
            if amount > 0:
                ops.append(take(px, amount))
                sim_pos += d * amount

        center = ref - (0.001 * sim_pos + 0.007 * self.held) * sc
        off = clip(self.sp * 0.43, 1.65, 4.0)
        qty = min(int(api.qty_max), round(clip(lim / 7.0, 6.0, 90.0)))

        live = set(zip(mine.side.tolist(), mine.price.tolist()))
        bid = round(center - off - 0.24)
        ask = round(center + off + 0.24)
        better_bid = round(center - off + 0.20)
        better_ask = round(center + off - 0.20)
        if (1, better_bid) in live:
            bid = better_bid
        if (-1, better_ask) in live:
            ask = better_ask

        target = {}
        pmin, pmax = int(api.price_min), int(api.price_max)
        for direction, start in ((1, bid), (-1, ask)):
            room = int(lim - direction * sim_pos)
            for depth, mult in enumerate((0.40, 0.70, 1.0, 1.0, 1.0)):
                p = start - direction * depth
                if room <= 0:
                    break
                if pmin <= p <= pmax:
                    size = min(room, max(10, round(qty * mult)))
                    target[direction, p] = size
                    room -= size

        for oid, d, p, q in zip(
            mine.order_id.tolist(),
            mine.side.tolist(),
            mine.price.tolist(),
            mine.remaining.tolist(),
        ):
            key = (d, p)
            missing = target.get(key, 0)
            if missing == 0:
                ops.append(api.cancel(oid))
            else:
                if q > missing:
                    ops.append(api.amend(oid, missing))
                target[key] = max(0, missing - q)

        for (d, p), q in target.items():
            if q >= 10:
                ops.append(api.buy(p, q) if d == 1 else api.sell(p, q))

        if len(ops) > api.max_ops:
            ops = ops[: api.max_ops]
        return ops
