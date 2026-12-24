"""Two half-size strategies sharing one ladder, with separate inventory accounting."""
from __future__ import annotations
from collections import deque
import math
import numpy as np
from scipy.special import erfc

_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)
_GL_H = np.array([0.3225476896193923, 1.7457611011583465, 4.536620296921128, 9.395070912301133], dtype=np.float64)[None, :]
_GL_W = np.array([0.6031541043416336, 0.3574186924377997, 0.0388879085150054, 0.0005392947055613], dtype=np.float64)
_DEPTH_THRESH = (10, 36, 90, 180)
_SCALES = (3, 12, 50, 200, 800)
_INV_SQRT_SCALES = tuple(1.0 / math.sqrt(h) for h in _SCALES)
_INV_SCALES = tuple(1.0 / h for h in _SCALES)
_SHORT_ALPHA = 0.40


def _clip(x: float, lo: float, hi: float) -> float:
    return hi if x > hi else (lo if x < lo else x)


def _sclip(x: float, bound: float) -> float:
    return bound if x > bound else (-bound if x < -bound else x)


def _log_pts(lo: float, hi: float, n: int):
    llo, lhi = math.log(lo), math.log(hi)
    return [math.exp(llo + (i + 0.5) / n * (lhi - llo)) for i in range(n)]


def _depth_curve(px, qt):
    total = 0
    i = 0
    p0 = px[0]
    out = []
    for p, q in zip(px, qt):
        total += q
        while i < 4 and total >= _DEPTH_THRESH[i]:
            d = p - p0
            out.append(7.0 if d > 7 else (-7.0 if d < -7 else float(d)))
            i += 1
        if i == 4:
            return out
    dlast = px[-1] - p0
    val = 7.0 if dlast > 7 else (-7.0 if dlast < -7 else float(dlast))
    while i < 4:
        out.append(val)
        i += 1
    return out


class Bot:
    def __init__(self, **kwargs):
        self.ready = False
        self.part = 0.
        self.fractions = {}
        self.impact, self.speed = 1.65, 1.5
        self.still = self.jumps = self.danger = 0.

    def _init_all(self, api) -> None:
        self.pmin = int(api.price_min)
        self.pmax = int(api.price_max)
        self.qmax = int(api.qty_max)
        self.max_ops = int(api.max_ops)
        self.max_agg = int(api.max_aggressive_lots)
        self.bust_level = float(api.bust_level)
        self.npc_max = int(api.npc_max_lots)

        fv0 = float(api.fv0)
        # v054 long-horizon state
        self.mid = fv0
        self.fast = fv0
        self.slow = fv0
        self.sm = fv0
        self.med = fv0
        self.sp = 5.0
        self.held = 0.0
        self.short_held = 0.
        self.hist = []

        self.coeffs = [0.5, 0.16, 0.0, 0.65, 0.0]
        self.prior = np.diag([22000.0, 48000.0, 26000.0, 3500.0, 29000.0])
        self.xx = np.zeros((5, 5), dtype=np.float64)
        self.xy = np.zeros(5, dtype=np.float64)
        self.prhs = self.prior @ np.array(self.coeffs, dtype=np.float64)

        # Short-horizon (H=4..22) 39-feature ridge state
        self.mid_r = fv0
        self.mids = [fv0] * 5
        self.signs = [0.0] * 5
        self.oldpos = 0
        self.prev_s = 0
        self.prev_dmid = 0.0
        self.prev_imb1 = 0.0
        self.sh_hist = deque()
        self.a_sh = None
        self.c_sh = None
        self.w_sh = None

        # 36-model Gauss-Laguerre censored EMG bank
        sigmas = _log_pts(api.sigma_range[0], api.sigma_range[1], 3)
        ss = _log_pts(api.s_range[0], api.s_range[1], 3)
        bs = _log_pts(api.b_range[0], api.b_range[1], 2)
        Ds = _log_pts(api.D_range[0], api.D_range[1], 2)
        grid = [(sg, s_, b_, D_) for sg in sigmas for s_ in ss for b_ in bs for D_ in Ds]
        K = len(grid)
        self.m_sig2 = np.array([g[0] * g[0] for g in grid], dtype=np.float64)
        m_s = np.array([g[1] for g in grid], dtype=np.float64)
        self.m_s2_col = (m_s * m_s)[:, None]
        m_b = np.array([g[2] for g in grid], dtype=np.float64)
        m_D = np.array([g[3] for g in grid], dtype=np.float64)
        self.m_rho = 1.0 - 2.0 / m_D
        self.m_rho2 = self.m_rho * self.m_rho
        self.m_qlam = (m_b * m_b) * (1.0 - self.m_rho2)
        self.mu_F = np.full(K, fv0, dtype=np.float64)
        self.mu_L = np.zeros(K, dtype=np.float64)
        self.pFF = np.full(K, 1e-4, dtype=np.float64)
        self.pFL = np.zeros(K, dtype=np.float64)
        self.pLL = m_b * m_b
        self.loglik = np.zeros(K, dtype=np.float64)

        qbar0 = math.sqrt(api.qbar_range[0] * api.qbar_range[1])
        self.qbar_min = float(api.qbar_range[0])
        self.qbar_max = float(api.qbar_range[1])
        self.q_n = 4.0
        self.q_s = 4.0 * max(qbar0 - 0.5, 1.0)
        self.qbar_hat = qbar0
        self.F_hat = fv0
        self.L_hat = 0.0

        self.aux = deque()
        self.xx_aux = 40000.0
        self.xy_aux = 0.0
        self.ready = True

    def _update_gl_bank(self, api, tr, tr_side, tr_px, tr_qty) -> None:
        n_tr = len(tr_side)
        best_bid, best_ask = api.best_bid, api.best_ask

        start_idx = 0
        if n_tr > 0:
            my_tr = api.new_my_trades()
            if len(my_tr.step) > 0:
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
            while idx > start_idx:
                if tr_side[idx - 1] != last_side:
                    break
                p_px = tr_px[idx - 1]
                c_px = tr_px[idx]
                if (last_side == 1 and p_px > c_px) or (last_side == -1 and p_px < c_px):
                    break
                nq = total_qty + tr_qty[idx - 1]
                if nq > self.npc_max:
                    break
                total_qty = nq
                idx -= 1
            if last_side == 1:
                if best_ask is not None and best_ask < last_px:
                    obs_type = 0
                    p1 = float(best_bid) if best_bid is not None else None
                    p2 = float(best_ask)
                    total_qty = 0
                elif total_qty >= self.npc_max:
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
                elif total_qty >= self.npc_max:
                    obs_type, p1, p2 = -1, float(last_px), None
                elif best_bid is not None and best_bid == last_px:
                    obs_type, p1, p2, is_exact = -1, float(last_px), None, True
                else:
                    obs_type, p1, p2 = -1, float(last_px), (float(best_bid) if best_bid is not None else None)

        mu_F = self.mu_F
        mu_L = self.m_rho * self.mu_L
        pFF = self.pFF + self.m_sig2
        pFL = self.m_rho * self.pFL
        pLL = self.m_rho2 * self.pLL + self.m_qlam

        skip = False
        if obs_type == 0:
            if p1 is None and p2 is None:
                skip = True
            elif p1 is not None and p2 is not None and p1 >= p2:
                skip = True

        if not skip:
            mu = mu_F[:, None] + mu_L[:, None] * _GL_H
            cf = pFF[:, None] + pFL[:, None] * _GL_H
            cl = pFL[:, None] + pLL[:, None] * _GL_H
            var = cf + cl * _GL_H + self.m_s2_col
            inv_sd = 1.0 / np.sqrt(np.maximum(var, 1.0))
            inv_var = inv_sd * inv_sd
            r_hat = math.exp(-1.0 / max(1.5, self.qbar_hat))

            if obs_type == 0:
                if p1 is not None and p2 is not None:
                    a = (p1 - mu) * inv_sd
                    b = (p2 - mu) * inv_sd
                    z_h = 0.5 * (erfc(a * _INV_SQRT2) - erfc(b * _INV_SQRT2))
                    pa = np.exp(-0.5 * np.minimum(a * a, 700.0))
                    pb = np.exp(-0.5 * np.minimum(b * b, 700.0))
                    m_h = (pa - pb) * (_INV_SQRT2PI * inv_sd)
                    v_h = (a * pa - b * pb) * (_INV_SQRT2PI * inv_var)
                elif p1 is not None:
                    a = (p1 - mu) * inv_sd
                    z_h = 0.5 * erfc(a * _INV_SQRT2)
                    pa = np.exp(-0.5 * np.minimum(a * a, 700.0))
                    m_h = pa * (_INV_SQRT2PI * inv_sd)
                    v_h = (a * pa) * (_INV_SQRT2PI * inv_var)
                else:
                    b = (p2 - mu) * inv_sd
                    z_h = 0.5 * erfc(-b * _INV_SQRT2)
                    pb = np.exp(-0.5 * np.minimum(b * b, 700.0))
                    m_h = -pb * (_INV_SQRT2PI * inv_sd)
                    v_h = (-b * pb) * (_INV_SQRT2PI * inv_var)
            elif obs_type == 1:
                a1 = (p1 - mu) * inv_sd
                pa1 = np.exp(-0.5 * np.minimum(a1 * a1, 700.0))
                if p2 is not None and p2 > p1:
                    a2 = (p2 - mu) * inv_sd
                    pa2 = np.exp(-0.5 * np.minimum(a2 * a2, 700.0))
                    z_h = 0.5 * (erfc(a1 * _INV_SQRT2) - r_hat * erfc(a2 * _INV_SQRT2))
                    m_h = (pa1 - r_hat * pa2) * (_INV_SQRT2PI * inv_sd)
                    v_h = (a1 * pa1 - r_hat * a2 * pa2) * (_INV_SQRT2PI * inv_var)
                else:
                    z_h = 0.5 * erfc(a1 * _INV_SQRT2)
                    m_h = pa1 * (_INV_SQRT2PI * inv_sd)
                    v_h = (a1 * pa1) * (_INV_SQRT2PI * inv_var)
            else:
                b1 = (p1 - mu) * inv_sd
                pb1 = np.exp(-0.5 * np.minimum(b1 * b1, 700.0))
                if p2 is not None and p2 < p1:
                    b2 = (p2 - mu) * inv_sd
                    pb2 = np.exp(-0.5 * np.minimum(b2 * b2, 700.0))
                    z_h = 0.5 * (erfc(-b1 * _INV_SQRT2) - r_hat * erfc(-b2 * _INV_SQRT2))
                    m_h = (-pb1 + r_hat * pb2) * (_INV_SQRT2PI * inv_sd)
                    v_h = (-b1 * pb1 + r_hat * b2 * pb2) * (_INV_SQRT2PI * inv_var)
                else:
                    z_h = 0.5 * erfc(-b1 * _INV_SQRT2)
                    m_h = -pb1 * (_INV_SQRT2PI * inv_sd)
                    v_h = (-b1 * pb1) * (_INV_SQRT2PI * inv_var)

            # A final bot print followed by a quiet NPC also fits this tape.
            if obs_type and best_bid is not None and best_ask is not None and (p2 is not None):
                lo = (best_bid-mu)*inv_sd
                hi = (best_ask-mu)*inv_sd
                pl = np.exp(-.5*lo*lo)
                ph = np.exp(-.5*hi*hi)
                odds = .35 if is_exact else 1.0
                z_h += odds*.5*(erfc(lo*_INV_SQRT2)-erfc(hi*_INV_SQRT2))
                m_h += odds*(pl-ph)*(_INV_SQRT2PI*inv_sd)
                v_h += odds*(lo*pl-hi*ph)*(_INV_SQRT2PI*inv_var)

            Z0 = np.maximum(z_h, 0.0) @ _GL_W
            eps = .0001 if obs_type == 0 else .01
            Z = (1.-eps) * Z0 + .5*eps
            inv_Z = (1.-eps) / np.maximum(Z, 1e-30)
            dF = ((m_h * cf) @ _GL_W) * inv_Z
            dL = ((m_h * cl) @ _GL_W) * inv_Z
            mu_F = mu_F + dF
            mu_L = mu_L + dL
            v_cf = v_h * cf
            pFF = np.maximum(pFF + ((v_cf * cf) @ _GL_W) * inv_Z - dF * dF, 1e-4)
            pLL = np.maximum(pLL + ((v_h * cl * cl) @ _GL_W) * inv_Z - dL * dL, 1e-4)
            pFL = pFL + ((v_cf * cl) @ _GL_W) * inv_Z - dF * dL
            lim_fl = 0.999 * np.sqrt(pFF * pLL)
            pFL = np.clip(pFL, -lim_fl, lim_fl)

            self.loglik = self.loglik + np.log(np.maximum(Z, 1e-30))

        self.mu_F = mu_F
        self.mu_L = mu_L
        self.pFF = pFF
        self.pFL = pFL
        self.pLL = pLL

        ll = self.loglik - self.loglik.max()
        wt = np.exp(np.maximum(ll, -50.0))
        wt /= wt.sum()

        if is_exact and total_qty > 0:
            self.q_n += 1.0
            self.q_s += max(total_qty - 0.5, 0.5)
            self.qbar_hat = _clip(self.q_s / self.q_n, self.qbar_min, self.qbar_max)

        self.F_hat = float(np.dot(wt, mu_F))
        self.L_hat = float(np.dot(wt, mu_L))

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
        tr_side = tr.side.tolist()
        tr_px = tr.price.tolist()
        tr_qty = tr.qty.tolist()
        side = tr_side[-1] if tr_side else 0
        # An exhausted level often indicates a bot sweep, not new NPC information.
        if side:
            touch_after = api.best_ask if side == 1 else api.best_bid
            if touch_after is not None and touch_after != tr_px[-1]:
                side = 0

        m_oids = mine.order_id.tolist()
        m_sds = mine.side.tolist()
        m_pxs = mine.price.tolist()
        m_rems = mine.remaining.tolist()

        # --- 1. v054 anchored long-horizon core (anchor + H=100 ridge + H=200 GL-EMG) ---
        mid_raw = api.mid
        mid_v = mid_raw if mid_raw is not None else self.mid
        mid_v = _clip(mid_v, self.slow - 88.0, self.slow + 88.0)
        self.mid += _clip(mid_v - self.mid, -6.0, 6.0)
        if mid_raw is not None:
            self.sp += 0.025 * (_clip(api.best_ask - api.best_bid, 1.0, 20.0) - self.sp)

        self.fast += 1.75 * side + 0.037 * _clip(self.mid - self.fast, -30.0, 30.0)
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

        c = self.coeffs
        pred = z[0] * c[0] + z[1] * c[1] + z[2] * c[2] + z[3] * c[3] + z[4] * c[4]
        anchor = 0.59 * self.fast + 0.41 * self.slow
        ref_long = self.mid + 0.58 * _clip(pred, -14.0, 14.0) + 0.42 * (anchor - self.mid + 0.65 * side)
        ref_long = _clip(ref_long, anchor - 10.0, anchor + 10.0)

        self._update_gl_bank(api, tr, tr_side, tr_px, tr_qty)
        error = _clip(self.F_hat + 0.14 * self.L_hat - ref_long, -32.0, 32.0)
        self.aux.append((ref_long, error))
        if len(self.aux) > 200:
            prev, signal = self.aux.popleft()
            self.xx_aux = 0.9999 * self.xx_aux + signal * signal
            self.xy_aux = 0.9999 * self.xy_aux + signal * _clip(self.mid - prev, -45.0, 45.0)
        ref_long += _clip(self.xy_aux / self.xx_aux, 0.0, 0.55) * error

        # --- 2. Short-horizon (H=4..22) 39-feature book+trade+NPC online ridge ---
        if len(b.bid_px) and len(b.ask_px):
            bp = b.bid_px.tolist()
            bq = b.bid_lots.tolist()
            ap = b.ask_px.tolist()
            aq = b.ask_lots.tolist()
            for d, p, r in zip(m_sds, m_pxs, m_rems):
                px, qt = (bp, bq) if d == 1 else (ap, aq)
                try:
                    idx = px.index(p)
                except ValueError:
                    continue
                qt[idx] -= r
                if qt[idx] <= 0:
                    px.pop(idx)
                    qt.pop(idx)
            has_rb = len(bp) > 0
            has_ra = len(ap) > 0
            if not has_rb:
                bp, bq = [round(self.mid_r - 2.0)], [10]
            if not has_ra:
                ap, aq = [round(self.mid_r + 2.0)], [10]
        else:
            has_rb = False
            has_ra = False
            bp, ap = [round(self.mid_r - 2.0)], [round(self.mid_r + 2.0)]
            bq, aq = [10], [10]

        rbid, rask = bp[0], ap[0]
        mid_r = self.mid_r + _sclip(0.5 * (rbid + rask) - self.mid_r, 5.0)
        diff = mid_r - self.mid_r

        vol = 0
        for q, d in zip(tr_qty, tr_side):
            vol += q * d

        d_b = _depth_curve(bp, bq)
        d_a = _depth_curve(ap, aq)
        imb0 = 0.5 * (d_b[0] + d_a[0])
        imb1 = 0.5 * (d_b[1] + d_a[1])
        imb2 = 0.5 * (d_b[2] + d_a[2])
        imb3 = 0.5 * (d_b[3] + d_a[3])

        lastprice = float(tr_px[-1]) if side else mid_r
        spr = _sclip(float(rask - rbid - 3), 3.0)
        bq0, aq0 = bq[0], aq[0]
        pos = int(api.position)

        x = [
            float(side),
            _sclip(vol * 0.05, 2.0),
            _sclip(diff, 3.0),
            imb0, imb1, imb2, imb3,
            (bq0 - aq0) / (bq0 + aq0 + 10.0),
            _sclip(lastprice - mid_r, 4.0),
            side * spr * 0.5,
            side * min(2.0, tr_qty[-1] / 12.0) if side else 0.0,
            float(side * (len(tr_side) > 1)),
            float(side * (vol * side < 0)),
            float(self.prev_s),
            self.prev_dmid,
            self.prev_imb1,
        ]
        if side:
            at_touch = lastprice == (rask if side > 0 else rbid)
            multi = len(tr_side) > 1
            q_last = tr_qty[-1]
            x.extend((
                float(side * at_touch),
                float(side * (q_last >= 32)),
                float(side * (q_last <= 3)),
                float(side * (multi and tr_side[-2] != side)),
                float(side * (multi and tr_side[-2] == side and at_touch)),
                _sclip((lastprice - mid_r) - side * (rask - rbid) * 0.5, 3.0),
                _sclip(side * abs(diff), 3.0),
                side * min(2.0, abs(imb1)),
                side * min(2.0, abs(imb3)),
            ))
        else:
            x.extend((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))

        x.extend((
            _sclip((bq0 - aq0) / 70.0, 2.0),
            _sclip((sum(bq) - sum(aq)) / 150.0, 2.0),
            float((1 if bq0 < 10 else 0) - (1 if aq0 < 10 else 0)),
            _sclip((pos - self.oldpos) / 40.0, 2.0),
        ))
        self.oldpos = pos
        self.prev_s = side
        self.prev_dmid = diff
        self.prev_imb1 = imb1

        for i in range(5):
            inv_sh = _INV_SQRT_SCALES[i]
            inv_h = _INV_SCALES[i]
            x.append(_sclip(self.signs[i] * inv_sh, 3.0))
            x.append(_sclip((mid_r - self.mids[i]) * inv_sh, 3.0))
            self.signs[i] += side - self.signs[i] * inv_h
            self.mids[i] += (mid_r - self.mids[i]) * inv_h

        self.mid_r = mid_r
        xv = np.array(x, dtype=np.float64)
        if self.a_sh is None:
            n_f = len(x)
            prior = np.zeros(n_f, dtype=np.float64)
            prior[:7] = (1.15, 0.12, -0.24, 0.25, 0.15, 0.15, 0.05)
            self.a_sh = np.eye(n_f, dtype=np.float64) * 500.0
            self.c_sh = self.a_sh @ prior
            self.w_sh = prior

        self.sh_hist.append((mid_r, xv))
        if len(self.sh_hist) > 22:
            future = (
                0.25 * self.sh_hist[4][0]
                + 0.35 * self.sh_hist[10][0]
                + 0.20 * self.sh_hist[16][0]
                + 0.20 * mid_r
            )
            m0, u0 = self.sh_hist.popleft()
            if u0[0]:
                self.impact += (_sclip((future-m0)*float(u0[0]),14)-self.impact)/min(3000,350+t)
            self.a_sh += np.outer(u0, u0)
            self.c_sh += u0 * (future - m0)
            if (t & 63) == 0:
                self.w_sh = np.linalg.solve(self.a_sh, self.c_sh)

        m_short = mid_r + _sclip(float(np.dot(xv, self.w_sh)), 6.0)

        # Anchored convex blend of long-horizon ref_long and short-horizon m_short
        ref = ref_long + _SHORT_ALPHA * _sclip(m_short - ref_long, 6.0)

        # Divide fills in proportion to the two budgets at each price.
        fills = api.new_my_trades()
        for d,p,q,a in zip(fills.side.tolist(),fills.price.tolist(),fills.qty.tolist(),fills.aggressive.tolist()):
            self.part += d*q*self.fractions.get((d,None if a else p), .5)
        equity = float(api.cash) + pos * anchor
        weight = 0.67
        short_pos = round(self.part/weight)
        pos = round((pos-self.part)/weight)
        lim = _clip((equity - self.bust_level) / 115.0, 75.0, 750.0)
        self.held += 0.013 * (pos - self.held)
        center = ref - (0.001 * pos + 0.007 * self.held) * max(1.0, 500.0 / lim)
        center += .04*_sclip(self.F_hat-mid_r,20.)
        off = _clip(self.sp * 0.43, 1.65, 4.0)
        qty = min(self.qmax, round(_clip(lim / 17.5, 6.0, 36.0)))

        live = set(zip(m_sds, m_pxs))
        bid = round(center - off - 0.24)
        ask = round(center + off + 0.24)
        better_bid = round(center - off + 0.20)
        better_ask = round(center + off - 0.20)
        if (1, better_bid) in live:
            bid = better_bid
        if (-1, better_ask) in live:
            ask = better_ask

        # Never let passive ladder cross rival touch
        if has_ra and bid >= rask:
            bid = rask - 1
        if has_rb and ask <= rbid:
            ask = rbid + 1
        if bid >= ask:
            bid = ask - 1

        self.speed += (min(5,abs(mid_r-self.mids[2])*.25)-self.speed)/500
        self.still += ((diff==0)-self.still)/100
        self.jumps += (max(0,abs(diff)-2)**2-self.jumps)/150
        self.danger = max(self.danger*.997, _clip((abs(mid_r-self.mids[1])-19)/14,0.,1.),
                          _clip((self.still-.81)*8,0.,1.),_clip((self.jumps-.42)*2,0.,1.))
        scale = _clip((equity-47000)/61000,.22,1.25)*(1-.8*self.danger)
        reserve = _clip((equity-76000)/22000,0.,1.)
        limit = int(600*scale*reserve)
        fv = m_short - short_pos*.00165/scale
        fv += .05*_sclip(self.F_hat-mid_r,20.)
        self.short_held += .013*(short_pos-self.short_held)
        fv -= .005*self.short_held*_clip((135000.-equity)/35000.,0.,1.)
        fv = self.mids[3]+_sclip(fv-self.mids[3],45.)
        width = 2.22+_sclip((self.speed-1.15)*.38+(self.impact-1.5)*.75,.78)+self.danger
        lot = max(10,round((36-26*self.danger)*reserve))
        edge = .18+.42*self.danger
        target = {}
        self.fractions = {}
        takes = []
        for d,first,other,touch,available in ((1,bid,round(fv-width),rask,has_ra),
                                             (-1,ask,round(fv+width),rbid,has_rb)):
            room = int(lim-d*pos)
            space = limit-d*short_pos
            long_take = max(0,min(room,self.max_agg,int((d*(center-touch)-.10)/.006)))
            short_take = max(0,min(space-lot,self.max_agg)) if d*(fv-touch)>=edge else 0
            total = long_take+short_take
            if available and total >= 2:
                self.fractions[d,None] = short_take/total
                takes.append(api.buy_ioc(touch,min(self.max_agg, round(weight*total))) if d==1 else api.sell_ioc(touch,min(self.max_agg, round(weight*total))))
            if available and d*(other-touch)>=0:
                other = touch-d
            for start,cap,clip_qty,is_short in ((first,room+6*qty,qty,False),(other,space,lot,True)):
                for j in range(20 if is_short else 26):
                    size = round(min(cap,clip_qty)*weight)
                    if size<=0: break
                    p = start-d*j
                    cap -= clip_qty
                    if not self.pmin<=p<=self.pmax: continue
                    key = (d,p)
                    target[key] = target.get(key,0)+size
                    self.fractions[key] = size/target[key] if is_short else 0.

        # Cancel / amend stale orders first, then IOCs against rival touch, then post passive orders
        ops = []
        for oid, d, p, q in zip(m_oids, m_sds, m_pxs, m_rems):
            key = (d, p)
            missing = target.get(key, 0)
            if missing == 0:
                ops.append(api.cancel(oid))
            else:
                if q > missing:
                    ops.append(api.amend(oid, missing))
                target[key] = max(0, missing - q)

        ops.extend(takes)
        for (d, p), q in target.items():
            if q >= 10 and (q >= round(weight*qty) or abs(p-center) < 8):
                ops.append(api.buy(p, q) if d == 1 else api.sell(p, q))

        if len(ops) > self.max_ops:
            ops = ops[: self.max_ops]
        return ops
