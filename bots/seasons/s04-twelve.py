"""v022: astra2-meridian base + 36-model vectorized 4-node Gauss-Laguerre exact two-sided censored EMG filter (~0.115ms)."""
from __future__ import annotations
import math
import numpy as np
from scipy.special import erfc

_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)
_GL_H = np.array([0.3225476896193923, 1.7457611011583465, 4.536620296921128, 9.395070912301133], dtype=np.float64)[None, :]
_GL_W = np.array([0.6031541043416336, 0.3574186924377997, 0.0388879085150054, 0.0005392947055613], dtype=np.float64)


def _clip(x: float, lo: float, hi: float) -> float:
    return hi if x > hi else (lo if x < lo else x)


def _log_pts(lo: float, hi: float, n: int):
    llo, lhi = math.log(lo), math.log(hi)
    return [math.exp(llo + (i + 0.5) / n * (lhi - llo)) for i in range(n)]


class Bot:
    def __init__(self, **kwargs):
        self.ready = False

    def _init_all(self, api) -> None:
        self.pmin = int(api.price_min)
        self.pmax = int(api.price_max)
        self.qmax = int(api.qty_max)
        self.max_ops = int(api.max_ops)
        self.max_agg = int(api.max_aggressive_lots)
        self.bust_level = float(api.bust_level)
        self.npc_max = int(api.npc_max_lots)

        fv0 = float(api.fv0)
        self.mid = fv0
        self.fast = fv0
        self.slow = fv0
        self.sm = fv0
        self.med = fv0
        self.sp = 5.0
        self.held = 0.0
        self.hist = []

        self.coeffs = [0.5, 0.16, 0.0, 0.65, 0.0]
        self.prior = np.diag([22000.0, 48000.0, 26000.0, 3500.0, 29000.0])
        self.xx = np.zeros((5, 5), dtype=np.float64)
        self.xy = np.zeros(5, dtype=np.float64)
        self.prhs = self.prior @ np.array(self.coeffs, dtype=np.float64)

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

        self.aux = []
        self.xx_aux = 30000.0
        self.xy_aux = 0.0
        self.ready = True

    def _update_gl_bank(self, api, tr) -> None:
        tr_side_arr = tr.side
        n_tr = len(tr_side_arr)
        best_bid, best_ask = api.best_bid, api.best_ask

        start_idx = 0
        if n_tr > 0:
            tr_side = tr_side_arr.tolist()
            tr_px = tr.price.tolist()
            tr_qty = tr.qty.tolist()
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

            Z0 = np.maximum(z_h, 0.0) @ _GL_W
            Z = 0.98 * Z0 + 0.01
            inv_Z = 0.98 / np.maximum(Z, 1e-30)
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

        tr = api.new_trades()
        mine = api.my_orders()
        tr_side = tr.side
        side = int(tr_side[-1]) if len(tr_side) else 0

        mid_raw = api.mid
        mid = mid_raw if mid_raw is not None else self.mid
        mid = _clip(mid, self.slow - 88.0, self.slow + 88.0)
        self.mid += _clip(mid - self.mid, -6.0, 6.0)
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
        ref = self.mid + 0.58 * _clip(pred, -14.0, 14.0) + 0.42 * (anchor - self.mid + 0.65 * side)
        ref = _clip(ref, anchor - 10.0, anchor + 10.0)

        self._update_gl_bank(api, tr)
        error = _clip(self.F_hat + 0.14 * self.L_hat - ref, -32.0, 32.0)
        self.aux.append((ref, error))
        if len(self.aux) > 100:
            prev, signal = self.aux.pop(0)
            self.xx_aux = 0.9999 * self.xx_aux + signal * signal
            self.xy_aux = 0.9999 * self.xy_aux + signal * _clip(self.mid - prev, -40.0, 40.0)
        ref += _clip(self.xy_aux / self.xx_aux, 0.0, 0.55) * error

        pos = int(api.position)
        equity = float(api.cash) + pos * anchor
        lim = _clip((equity - self.bust_level) / 115.0, 75.0, 750.0)
        self.held += 0.013 * (pos - self.held)
        center = ref - (0.001 * pos + 0.007 * self.held) * max(1.0, 500.0 / lim)
        off = _clip(self.sp * 0.43, 1.65, 4.0)
        qty = min(self.qmax, round(_clip(lim / 10.5, 6.0, 60.0)))

        m_oids = mine.order_id.tolist()
        m_sds = mine.side.tolist()
        m_pxs = mine.price.tolist()
        m_rems = mine.remaining.tolist()
        live = set(zip(m_sds, m_pxs))

        bid = round(center - off - 0.24)
        ask = round(center + off + 0.24)
        better_bid = round(center - off + 0.20)
        better_ask = round(center + off - 0.20)
        if (1, better_bid) in live:
            bid = better_bid
        if (-1, better_ask) in live:
            ask = better_ask

        target = {}
        pmin, pmax = self.pmin, self.pmax
        room = int(lim - pos)
        for depth in range(12):
            if room <= 0:
                break
            p = bid - depth
            if pmin <= p <= pmax:
                size = min(room, qty)
                target[(1, p)] = size
                room -= size
        room = int(lim + pos)
        for depth in range(12):
            if room <= 0:
                break
            p = ask + depth
            if pmin <= p <= pmax:
                size = min(room, qty)
                target[(-1, p)] = size
                room -= size

        ops = []
        ba = api.best_ask
        if ba is not None:
            edge = center - ba
            amount = min(int(lim - pos), self.max_agg, int((edge - 0.10) / 0.006))
            if amount > 0:
                ops.append(api.buy_ioc(ba, amount))
        bb = api.best_bid
        if bb is not None:
            edge = bb - center
            amount = min(int(lim + pos), self.max_agg, int((edge - 0.10) / 0.006))
            if amount > 0:
                ops.append(api.sell_ioc(bb, amount))

        for oid, d, p, q in zip(m_oids, m_sds, m_pxs, m_rems):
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

        if len(ops) > self.max_ops:
            ops = ops[: self.max_ops]
        return ops
