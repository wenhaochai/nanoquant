"""Bayesian Ex-Gaussian MM + competition-aware 15-level ladder and CRRA-3 risk control.

- Estimates FV, mood m, daily params (sigma, s, b, D) via 36-model Gauss-Laguerre BMA and qbar online.
- Adjusts inner spread to competition BBO when wide while respecting fv_sd adverse-selection floors.
- Quotes 15 contiguous levels per side with CRRA-3 inventory skew (H=750) and bounded drawdown tapering.
- Sends tight fv_sd-scaled per-step buy/sell IOCs without panic-dumping.
"""

import math
import numpy as np
from scipy.special import log_ndtr


def _halton(idx, base):
    f, r = 1.0, 0.0
    while idx > 0:
        f /= base
        r += f * (idx % base)
        idx //= base
    return r


def _build_param_grid(sigma_rng, s_rng, b_rng, d_rng, k=36):
    bases = (2, 3, 5, 7)
    rngs = (sigma_rng, s_rng, b_rng, d_rng)
    cols = []
    for base, (lo, hi) in zip(bases, rngs):
        llo, lhi = math.log(lo), math.log(hi)
        vals = [math.exp(llo + (lhi - llo) * _halton(i + 1, base)) for i in range(k)]
        cols.append(vals)
    return np.array(cols, dtype=np.float64)


_H_NODES, _H_WEIGHTS = np.polynomial.laguerre.laggauss(10)
_LOG_W = np.log(_H_WEIGHTS)[None, :]
_LOG_SQRT2PI = 0.5 * math.log(2.0 * math.pi)


def _trunc_norm_moments(lo, hi, mu, sd):
    a = np.full_like(mu, -1e9) if lo is None else (lo - mu) / sd
    b = np.full_like(mu, 1e9) if hi is None else (hi - mu) / sd
    neg = a > 0.0
    aa = np.where(neg, -b, a)
    bb = np.where(neg, -a, b)
    lFa = log_ndtr(aa)
    lFb = log_ndtr(bb)
    diff = np.minimum(lFa - lFb, -1e-15)
    log_z = np.where(bb > -1e8, lFb + np.log1p(-np.exp(diff)), -1e9)
    lpa = -0.5 * aa * aa - _LOG_SQRT2PI
    lpb = -0.5 * bb * bb - _LOG_SQRT2PI
    ra = np.where(aa > -1e6, np.exp(np.minimum(lpa - log_z, 40.0)), 0.0)
    rb = np.where(bb < 1e6, np.exp(np.minimum(lpb - log_z, 40.0)), 0.0)
    dm = ra - rb
    apa = np.where(aa > -1e6, aa * ra, 0.0)
    bpb = np.where(bb < 1e6, bb * rb, 0.0)
    dv = np.clip(1.0 + apa - bpb - dm * dm, 1e-6, 1.0)
    dm = np.where(neg, -dm, dm)
    return log_z, mu + sd * dm, (sd * sd) * dv


class Bot:
    def __init__(self, **args):
        self.initialized = False
        self.grid = None
        self.K = 36
        self.mu_f = None
        self.mu_m = None
        self.Pff = None
        self.Pfm = None
        self.Pmm = None
        self.log_pk = None
        self.pk = None
        self.sigma2_k = None
        self.s2_k = None
        self.b_k = None
        self.rho_k = None
        self.qvar_k = None
        self.bh = None

        self.fv_hat = 1000.0
        self.fv_sd = 1.0
        self.m_hat = 0.0
        self.bm_hat = 0.0
        self.sigma_hat = 0.71
        self.s_hat = 31.6
        self.b_hat = 17.3
        self.d_hat = 450.0
        self.p_stop = 0.10
        self.qbar_hat = 11.5

    def _init_from_api(self, api):
        self.grid = _build_param_grid(api.sigma_range, api.s_range, api.b_range, api.D_range, self.K)
        self.sigma2_k = self.grid[0] ** 2
        self.s2_k = self.grid[1] ** 2
        self.b_k = self.grid[2]
        self.rho_k = 1.0 - 2.0 / self.grid[3]
        self.qvar_k = 1.0 - self.rho_k ** 2
        self.bh = self.b_k[:, None] * _H_NODES[None, :]

        self.mu_f = np.full(self.K, float(api.fv0), dtype=np.float64)
        self.mu_m = np.zeros(self.K, dtype=np.float64)
        self.Pff = np.full(self.K, 0.01, dtype=np.float64)
        self.Pfm = np.zeros(self.K, dtype=np.float64)
        self.Pmm = np.ones(self.K, dtype=np.float64)
        self.log_pk = np.zeros(self.K, dtype=np.float64)
        self.pk = np.full(self.K, 1.0 / self.K, dtype=np.float64)
        self.fv_hat = float(api.fv0)
        self.initialized = True

    def _update_qbar(self, tr):
        n = len(tr.price)
        if n == 0:
            return
        b_vol = 0
        s_vol = 0
        for sd, q in zip(tr.side, tr.qty):
            if int(sd) == 1:
                b_vol += int(q)
            else:
                s_vol += int(q)
        for vol in (b_vol, s_vol):
            if 1 <= vol <= 55 and vol not in (42, 58):
                q = max(5.0, min(20.0, self.qbar_hat))
                corr = 55.0 / max(1e-6, math.expm1(55.0 / q))
                obs_q = max(5.0, min(20.0, vol + corr))
                self.qbar_hat = 0.985 * self.qbar_hat + 0.015 * obs_q

    def _extract_obs(self, api, bk):
        B = int(bk.bid_px[0]) if len(bk.bid_px) > 0 else None
        A = int(bk.ask_px[0]) if len(bk.ask_px) > 0 else None
        if B is not None and A is not None and B >= A:
            return [(1.0, None, None)]
        tr = api.new_trades()
        n = len(tr.price)
        if n == 0:
            return [(1.0, B, A)]
        self._update_qbar(tr)

        d = int(tr.side[-1])
        pL = int(tr.price[-1])
        q_tail = int(tr.qty[-1])
        prev_p = pL

        for idx in range(n - 2, -1, -1):
            if int(tr.side[idx]) != d:
                break
            p_i = int(tr.price[idx])
            if d == 1 and p_i > prev_p:
                break
            if d == -1 and p_i < prev_p:
                break
            nq = q_tail + int(tr.qty[idx])
            if nq > api.npc_max_lots:
                break
            q_tail = nq
            prev_p = p_i

        if d == 1:
            if (A is not None and pL > A) or (B is not None and pL <= B):
                return [(1.0, B, A)]
            if A is not None and pL == A:
                return [(0.97, A, None), (0.03, B, A)]
            if A is None or q_tail >= api.npc_max_lots:
                return [(0.97, pL, None), (0.03, B, A)]
            return [
                (0.97 * (1.0 - self.p_stop), pL, A),
                (0.97 * self.p_stop, A, None),
                (0.03, B, A),
            ]
        else:
            if (B is not None and pL < B) or (A is not None and pL >= A):
                return [(1.0, B, A)]
            if B is not None and pL == B:
                return [(0.97, None, B), (0.03, B, A)]
            if B is None or q_tail >= api.npc_max_lots:
                return [(0.97, None, pL), (0.03, B, A)]
            return [
                (0.97 * (1.0 - self.p_stop), B, pL),
                (0.97 * self.p_stop, None, B),
                (0.03, B, A),
            ]

    def _update_filter(self, api, bk):
        self.Pff += self.sigma2_k
        self.mu_m *= self.rho_k
        self.Pfm *= self.rho_k
        self.Pmm = self.rho_k * self.rho_k * self.Pmm + self.qvar_k

        if api.step <= 1:
            return

        intervals = self._extract_obs(api, bk)
        mu_v = self.mu_f[:, None] + self.bh * self.mu_m[:, None]
        var_v = np.maximum(
            1e-6,
            self.Pff[:, None]
            + 2.0 * self.bh * self.Pfm[:, None]
            + (self.bh * self.bh) * self.Pmm[:, None]
            + self.s2_k[:, None],
        )
        sd_v = np.sqrt(var_v)

        if len(intervals) == 1:
            _, lo, hi = intervals[0]
            log_z, v_mean, v_var = _trunc_norm_moments(lo, hi, mu_v, sd_v)
            lw = _LOG_W + log_z
            lw_max = lw.max(axis=1, keepdims=True)
            w = np.exp(lw - lw_max)
            w_sum = w.sum(axis=1)
            log_lik = lw_max[:, 0] + np.log(w_sum)
            w /= w_sum[:, None]
        else:
            m_lw, m_vm, m_vv = [], [], []
            for wt, lo, hi in intervals:
                if wt <= 0.0:
                    continue
                lz, vm, vv = _trunc_norm_moments(lo, hi, mu_v, sd_v)
                m_lw.append(math.log(wt) + _LOG_W + lz)
                m_vm.append(vm)
                m_vv.append(vv)
            lw_all = np.stack(m_lw, axis=0)
            vm_all = np.stack(m_vm, axis=0)
            vv_all = np.stack(m_vv, axis=0)
            lw_max = lw_all.max(axis=(0, 2), keepdims=True)
            w_all = np.exp(lw_all - lw_max)
            w_sum = w_all.sum(axis=(0, 2))
            log_lik = lw_max[0, :, 0] + np.log(w_sum)
            w_kh = w_all.sum(axis=0) / w_sum[:, None]
            w_m_cond = w_all / np.maximum(1e-300, w_all.sum(axis=0, keepdims=True))
            v_mean = (w_m_cond * vm_all).sum(axis=0)
            dv_m = vm_all - v_mean[None, :, :]
            v_var = (w_m_cond * (vv_all + dv_m * dv_m)).sum(axis=0)
            w = w_kh

        self.log_pk += 0.75 * log_lik
        self.log_pk -= self.log_pk.max()
        pk = np.exp(self.log_pk)
        pk /= pk.sum()
        self.pk = pk

        cov_fv = self.Pff[:, None] + self.bh * self.Pfm[:, None]
        cov_mv = self.Pfm[:, None] + self.bh * self.Pmm[:, None]
        kf = cov_fv / var_v
        km = cov_mv / var_v

        mf_h = self.mu_f[:, None] + kf * (v_mean - mu_v)
        mm_h = self.mu_m[:, None] + km * (v_mean - mu_v)
        Pff_h = self.Pff[:, None] - kf * cov_fv + (kf * kf) * v_var
        Pmm_h = self.Pmm[:, None] - km * cov_mv + (km * km) * v_var
        Pfm_h = self.Pfm[:, None] - kf * cov_mv + (kf * km) * v_var

        self.mu_f = (w * mf_h).sum(axis=1)
        self.mu_m = (w * mm_h).sum(axis=1)
        df = mf_h - self.mu_f[:, None]
        dm = mm_h - self.mu_m[:, None]
        self.Pff = np.maximum(1e-4, (w * (Pff_h + df * df)).sum(axis=1))
        self.Pmm = np.maximum(1e-4, (w * (Pmm_h + dm * dm)).sum(axis=1))
        self.Pfm = (w * (Pfm_h + df * dm)).sum(axis=1)
        max_cov = 0.999 * np.sqrt(self.Pff * self.Pmm)
        self.Pfm = np.clip(self.Pfm, -max_cov, max_cov)

        self.fv_hat = float(np.dot(pk, self.mu_f))
        df_k = self.mu_f - self.fv_hat
        fv_var = float(np.dot(pk, self.Pff + df_k * df_k))
        self.fv_sd = math.sqrt(max(0.01, fv_var))
        self.m_hat = float(np.dot(pk, self.mu_m))
        self.bm_hat = float(np.dot(pk, self.b_k * self.mu_m))
        self.sigma_hat = float(np.dot(pk, self.grid[0]))
        self.s_hat = float(np.dot(pk, self.grid[1]))
        self.b_hat = float(np.dot(pk, self.b_k))
        self.d_hat = float(np.dot(pk, self.grid[3]))

    def on_step(self, api):
        if not self.initialized:
            self._init_from_api(api)

        bk = api.book()
        self._update_filter(api, bk)

        q = int(api.position)
        fv = self.fv_hat
        fv_sd = self.fv_sd
        bm = self.bm_hat

        w_bm = max(0.20, min(0.62, 0.20 + 0.42 * (self.d_hat - 200.0) / 700.0))
        fair = fv + w_bm * bm

        eq = api.cash + q * fv
        cushion = max(1000.0, eq - api.bust_level)
        dd_scale = max(0.20, min(1.0, (eq - 60000.0) / 40000.0))

        safe_cap = int(cushion / (3.9 * self.sigma_hat * 50.0 + 10.0))
        max_pos = max(40, min(1800, safe_cap))

        w_eff = max(10000.0, eq - api.bust_wealth)
        steps_left = max(30, api.T - api.step)
        horizon = min(750.0, 0.55 * steps_left)
        lin_skew = api.crra_gamma * (self.sigma_hat ** 2) * horizon / w_eff
        q_ratio = min(1.4, abs(q) / max(1.0, max_pos * 0.60))
        res_px = fair - q * lin_skew * (1.0 + 1.8 * q_ratio * q_ratio)

        pmin, pmax = api.price_min, api.price_max
        others = api.book(exclude_mine=True)
        other_best_ask = int(others.ask_px[0]) if len(others.ask_px) > 0 else pmax + 1
        other_best_bid = int(others.bid_px[0]) if len(others.bid_px) > 0 else pmin - 1

        ioc_edge = max(0.60, 0.13 * fv_sd)
        max_dump = min(8.0, max(3.5, 0.55 * fv_sd))
        ioc_buy_px = max(pmin, min(pmax, int(math.floor(min(res_px - ioc_edge, fair + max_dump)))))
        ioc_sell_px = max(pmin, min(pmax, int(math.ceil(max(res_px + ioc_edge, fair - max_dump)))))
        if ioc_buy_px >= ioc_sell_px:
            if q > 0:
                ioc_buy_px = min(ioc_buy_px, ioc_sell_px - 1)
            else:
                ioc_sell_px = max(ioc_sell_px, ioc_buy_px + 1)

        ops = []
        mine = api.my_orders()
        cancelled_ids = set()

        if api.step >= 5 and fv_sd < 15.0:
            for oid, side, price in zip(mine.order_id, mine.side, mine.price):
                oid_i, side_i, price_i = int(oid), int(side), int(price)
                if (side_i == api.SELL and price_i <= ioc_buy_px) or (side_i == api.BUY and price_i >= ioc_sell_px):
                    ops.append(api.cancel(oid_i))
                    cancelled_ids.add(oid_i)

            ioc_base = min(api.qty_max, api.max_aggressive_lots, max(20, int(round(90.0 * dd_scale))))
            b_ioc_scale = 1.0 if q <= 0.30 * max_pos else max(0.0, min(1.0, (max_pos - q) / max(1.0, 0.70 * max_pos)))
            s_ioc_scale = 1.0 if q >= -0.30 * max_pos else max(0.0, min(1.0, (max_pos + q) / max(1.0, 0.70 * max_pos)))
            if q < max_pos:
                take_b = min(max_pos - q, int(round(ioc_base * b_ioc_scale)))
                if take_b >= api.qty_min:
                    ops.append(api.buy_ioc(ioc_buy_px, take_b))
            if q > -max_pos:
                take_s = min(max_pos + q, int(round(ioc_base * s_ioc_scale)))
                if take_s >= api.qty_min:
                    ops.append(api.sell_ioc(ioc_sell_px, take_s))

        as_cost = (fv_sd * fv_sd) / max(400.0, fv_sd * fv_sd + self.s_hat * self.s_hat) * self.s_hat * 0.18 + 0.14 * fv_sd
        rest_edge = max(1.4, as_cost)
        bid_ceil = min(ioc_buy_px - 1, int(math.floor(res_px - rest_edge)))
        ask_floor = max(ioc_sell_px + 1, int(math.ceil(res_px + rest_edge)))

        # Step just inside rival BBO when wide, capped by reasonable half-spread
        max_edge = max(rest_edge + 2.0, 0.35 * self.s_hat)
        other_ask_lots = int(others.ask_lots[0]) if len(others.ask_lots) > 0 else 0
        other_bid_lots = int(others.bid_lots[0]) if len(others.bid_lots) > 0 else 0
        comp_ask = other_best_ask if (other_best_ask <= pmax and other_ask_lots < 15) else (other_best_ask - 1 if other_best_ask <= pmax else int(round(res_px + max_edge)))
        comp_bid = other_best_bid if (other_best_bid >= pmin and other_bid_lots < 15) else (other_best_bid + 1 if other_best_bid >= pmin else int(round(res_px - max_edge)))

        best_ask_px = max(ask_floor, min(comp_ask, int(round(res_px + max_edge))), other_best_bid + 1)
        best_bid_px = min(bid_ceil, max(comp_bid, int(round(res_px - max_edge))), other_best_ask - 1)
        if best_bid_px >= best_ask_px:
            mid_r = int(round(res_px))
            best_bid_px = min(best_bid_px, mid_r - 1, other_best_ask - 1)
            best_ask_px = max(best_ask_px, mid_r + 1, other_best_bid + 1)

        lot_raw = 4.6 * self.qbar_hat * dd_scale
        lot_per_lvl = min(72, api.qty_max, max(20, int(round(lot_raw / 2.0)) * 2))
        n_levels = 15

        want = {}
        if q < max_pos:
            room_b = max_pos - q
            taper_b = 1.0 if q <= 0.35 * max_pos else max(0.0, min(1.0, room_b / max(1.0, 0.65 * max_pos)))
            tot_b = min(room_b + lot_per_lvl, int(round(n_levels * lot_per_lvl * taper_b)))
            if room_b < lot_per_lvl:
                tot_b = room_b
            rem_b = tot_b
            for lvl in range(n_levels):
                px = best_bid_px - lvl
                if px < pmin or px > pmax or rem_b < api.qty_min:
                    break
                lq = min(lot_per_lvl, rem_b, api.qty_max)
                if lq >= api.qty_min:
                    want[(api.BUY, px)] = lq
                    rem_b -= lq

        if q > -max_pos:
            room_s = max_pos + q
            taper_s = 1.0 if q >= -0.35 * max_pos else max(0.0, min(1.0, room_s / max(1.0, 0.65 * max_pos)))
            tot_s = min(room_s + lot_per_lvl, int(round(n_levels * lot_per_lvl * taper_s)))
            if room_s < lot_per_lvl:
                tot_s = room_s
            rem_s = tot_s
            for lvl in range(n_levels):
                px = best_ask_px + lvl
                if px < pmin or px > pmax or rem_s < api.qty_min:
                    break
                lq = min(lot_per_lvl, rem_s, api.qty_max)
                if lq >= api.qty_min:
                    want[(api.SELL, px)] = lq
                    rem_s -= lq

        have = {}
        kept_count = 0
        for oid, side, price, left in zip(mine.order_id, mine.side, mine.price, mine.remaining):
            oid_i = int(oid)
            if oid_i in cancelled_ids:
                continue
            side_i, price_i, left_i = int(side), int(price), int(left)
            key = (side_i, price_i)
            target = want.get(key, 0)
            if target > 0 and have.get(key, 0) < target:
                cur = have.get(key, 0)
                if cur + left_i <= target:
                    have[key] = cur + left_i
                    kept_count += 1
                else:
                    new_left = target - cur
                    if new_left > 0:
                        ops.append(api.amend(oid_i, new_left))
                        have[key] = target
                        kept_count += 1
                    else:
                        ops.append(api.cancel(oid_i))
            else:
                ops.append(api.cancel(oid_i))

        room_ops = api.max_ops - len(ops)
        room_rest = api.max_resting - kept_count
        for (side_i, price_i), target in want.items():
            if room_ops <= 0 or room_rest <= 0:
                break
            missing = target - have.get((side_i, price_i), 0)
            if missing >= api.qty_min and (missing >= 4 or have.get((side_i, price_i), 0) == 0):
                q_new = min(missing, api.qty_max)
                ops.append(api.buy(price_i, q_new) if side_i == api.BUY else api.sell(price_i, q_new))
                room_ops -= 1
                room_rest -= 1

        return ops[: api.max_ops]
