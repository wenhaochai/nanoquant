"""V01: 2D EP-Kalman filter separating (FV, b*m) + inventory-skewed book-aware quoting + mild sniping."""

import math
import numpy as np

INV_SQRT2 = 1.0 / math.sqrt(2.0)
INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)


def _norm_cdf(x):
    if x < -8.0:
        return 0.0
    if x > 8.0:
        return 1.0
    return 0.5 * (1.0 + math.erf(x * INV_SQRT2))


def _norm_pdf(x):
    if abs(x) > 8.0:
        return 0.0
    return INV_SQRT2PI * math.exp(-0.5 * x * x)


def _trunc_mean_dv(a, b):
    """For Z ~ N(0, 1) conditioned on a < Z < b, return (E[Z], Var(Z) - 1)."""
    pa = _norm_cdf(a)
    pb = _norm_cdf(b)
    z = pb - pa
    if z < 1e-12:
        return 0.0, 0.0
    fa = _norm_pdf(a)
    fb = _norm_pdf(b)
    m1 = (fa - fb) / z
    afa = 0.0 if a < -8.0 else a * fa
    bfb = 0.0 if b > 8.0 else b * fb
    m2 = 1.0 + (afa - bfb) / z
    v = m2 - m1 * m1
    if v < 1e-6:
        v = 1e-6
    return m1, v - 1.0


class Bot:
    def __init__(self, **args):
        self.init = False
        # Initial geometric-mean guesses (overwritten from api ranges on step 1)
        self.sigma = 0.71
        self.s = 31.6
        self.b = 17.3
        self.D = 447.0
        self.qbar = 10.0

        # 2D state: x = [FV, b*m]
        self.x0 = 1000.0
        self.x1 = 0.0
        self.p00 = 0.0
        self.p01 = 0.0
        self.p11 = 300.0

        self.rho = 1.0 - 2.0 / self.D
        self.q00 = self.sigma * self.sigma
        self.q11 = self.b * self.b * (1.0 - self.rho * self.rho)
        self.r_var = self.s * self.s + self.b * self.b

        # Track our own aggressive trades from previous step to exclude them
        self.qbar_ema = 10.0
        self.qbar_n = 0

    def _setup(self, api):
        s_lo, s_hi = api.sigma_range
        self.sigma = math.sqrt(s_lo * s_hi)
        sr_lo, sr_hi = api.s_range
        self.s = math.sqrt(sr_lo * sr_hi)
        b_lo, b_hi = api.b_range
        self.b = math.sqrt(b_lo * b_hi)
        d_lo, d_hi = api.D_range
        self.D = math.sqrt(d_lo * d_hi)
        q_lo, q_hi = api.qbar_range
        self.qbar = math.sqrt(q_lo * q_hi)
        self.qbar_ema = self.qbar

        self.rho = 1.0 - 2.0 / self.D
        self.q00 = self.sigma * self.sigma
        self.q11 = self.b * self.b * (1.0 - self.rho * self.rho)
        self.r_var = self.s * self.s + self.b * self.b

        self.x0 = float(api.fv0)
        self.x1 = 0.0
        self.p00 = 0.0
        self.p01 = 0.0
        self.p11 = self.b * self.b
        self.init = True

    def _predict(self):
        rho = self.rho
        self.x1 *= rho
        p00 = self.p00 + self.q00
        p01 = self.p01 * rho
        p11 = self.p11 * rho * rho + self.q11
        self.p00, self.p01, self.p11 = p00, p01, p11

    def _update_filter(self, lo, hi, relax=1.0):
        """EP update for observation lo <= V <= hi."""
        mu_u = self.x0 + self.x1
        var_u = self.p00 + 2.0 * self.p01 + self.p11 + self.r_var
        if var_u < 1.0:
            var_u = 1.0
        sig_u = math.sqrt(var_u)
        a = -10.0 if lo is None else (lo - mu_u) / sig_u
        b = 10.0 if hi is None else (hi - mu_u) / sig_u
        if a >= b:
            return
        m1, dv = _trunc_mean_dv(a, b)
        m1 *= relax
        dv *= relax
        # PC = P @ [1, 1]
        pc0 = self.p00 + self.p01
        pc1 = self.p01 + self.p11
        k0 = pc0 / sig_u
        k1 = pc1 / sig_u
        self.x0 += k0 * m1
        self.x1 += k1 * m1
        c = dv / var_u
        self.p00 = max(1e-4, self.p00 + pc0 * pc0 * c)
        self.p01 = self.p01 + pc0 * pc1 * c
        self.p11 = max(1e-4, self.p11 + pc1 * pc1 * c)

    def _optimal_monopoly_offset(self, mu_diff, sig_v, sign):
        """Find delta >= 1 maximizing delta * P(sign * V > sign * (r + sign*delta))
        where V ~ N(mu_u, sig_v^2). mu_diff = sign * (mu_u - r)."""
        # Let d = delta; prob = 1 - Phi((d - mu_diff) / sig_v)
        # Golden/grid fast search over reasonable range
        best_d = 1
        best_ev = -1e18
        lo = 1
        hi = int(max(10, min(180, mu_diff + 2.5 * sig_v)))
        step = 1 if hi < 80 else 2
        for d in range(lo, hi + 1, step):
            z = (d - mu_diff) / sig_v
            ev = d * (1.0 - _norm_cdf(z))
            if ev > best_ev:
                best_ev = ev
                best_d = d
        return best_d

    def on_step(self, api):
        if not self.init:
            self._setup(api)

        t = api.step
        pmin = api.price_min
        pmax = api.price_max
        qmax = api.qty_max
        pos = api.position
        cash = api.cash

        # Step 1: Predict & observe step t-1
        book_all = api.book()
        bb_all = int(book_all.bid_px[0]) if len(book_all.bid_px) > 0 else -1
        ba_all = int(book_all.ask_px[0]) if len(book_all.ask_px) > 0 else -1

        if t > 1:
            self._predict()
            tr = api.new_trades()
            n_tr = len(tr.side)
            if n_tr == 0:
                lo = float(bb_all) if bb_all >= 0 else None
                hi = float(ba_all) if ba_all >= 0 else None
                self._update_filter(lo, hi)
            else:
                # Exclude our own aggressive trades from the observation count
                mt = api.new_my_trades()
                own_agg_buy = 0
                own_agg_sell = 0
                if len(mt.side) > 0:
                    agg = mt.aggressive
                    if np.any(agg):
                        ms = mt.side[agg]
                        mq = mt.qty[agg]
                        own_agg_buy = int(mq[ms == 1].sum())
                        own_agg_sell = int(mq[ms == -1].sum())

                sides = tr.side
                prices = tr.price
                qtys = tr.qty
                last_s = int(sides[-1])
                mask = sides == last_s
                tot_q = int(qtys[mask].sum())
                own_q = own_agg_buy if last_s == 1 else own_agg_sell
                net_q = tot_q - own_q
                if net_q > 0:
                    px = int(prices[mask].max()) if last_s == 1 else int(prices[mask].min())
                    # Check if NPC was likely price-limited vs size-limited
                    if last_s == 1:
                        lo = float(px)
                        hi = float(px + 1) if (ba_all == px and net_q < api.npc_max_lots) else None
                    else:
                        lo = float(px - 1) if (bb_all == px and net_q < api.npc_max_lots) else None
                        hi = float(px)
                    # Slightly relax if there were trades on both sides (possible bot activity)
                    has_both = bool(np.any(sides == -last_s))
                    self._update_filter(lo, hi, relax=0.5 if has_both else 1.0)
                    # Update qbar estimate when trade didn't hit npc_max_lots and no mixed sides
                    if not has_both and own_q == 0 and net_q < api.npc_max_lots:
                        # Only update cleanly on single-side sweeps
                        if self.qbar_n < 500:
                            self.qbar_n += 1
                            a_q = max(0.01, 1.0 / (20.0 + self.qbar_n))
                        else:
                            a_q = 0.002
                        self.qbar_ema = (1.0 - a_q) * self.qbar_ema + a_q * net_q
                else:
                    lo = float(bb_all) if bb_all >= 0 else None
                    hi = float(ba_all) if ba_all >= 0 else None
                    self._update_filter(lo, hi)

        # Keep FV estimate sane within price bounds
        if self.x0 < pmin:
            self.x0 = float(pmin)
        elif self.x0 > pmax:
            self.x0 = float(pmax)
        # Keep mood sane
        max_bm = 3.5 * self.b
        if self.x1 > max_bm:
            self.x1 = max_bm
        elif self.x1 < -max_bm:
            self.x1 = -max_bm

        fv = self.x0
        bm = self.x1
        mu_u = fv + bm
        sig_v = math.sqrt(self.p00 + 2.0 * self.p01 + self.p11 + self.r_var)

        # Equity & CRRA risk aversion
        eq = cash + pos * fv
        cushion = max(10000.0, eq - api.bust_level)
        # Gamma = 3; effective holding variance for mean-reverting inventory
        gamma_eff = api.crra_gamma / max(50000.0, eq)
        # Increase aversion smoothly if equity gets close to bust
        if eq < 70000.0:
            gamma_eff *= (70000.0 / cushion) ** 0.7

        rem_steps = max(100, api.T - t)
        # Effective inventory horizon (shorter than T - t because we trade out of inventory)
        tau_inv = min(float(rem_steps), 3500.0)
        inv_var_per_lot = self.sigma * self.sigma * tau_inv + 0.5 * self.p00
        # Reservation price: r = fv - gamma_eff * inv_var_per_lot * pos
        skew = gamma_eff * inv_var_per_lot * pos
        r = fv - skew

        # Read competitors' book (excluding our own resting orders)
        other = api.book(k=10, exclude_mine=True)
        o_bpx = other.bid_px
        o_blots = other.bid_lots
        o_apx = other.ask_px
        o_alots = other.ask_lots

        ops = []
        # ---- SNIPE clearly mispriced resting orders ----
        # Use conservative edge threshold + risk-aware sizing
        fv_std = math.sqrt(self.p00)
        snipe_thresh = max(6.0, 0.75 * fv_std)
        snipe_buy_px = int(math.floor(r - snipe_thresh))
        snipe_sell_px = int(math.ceil(r + snipe_thresh))

        agg_budget = min(api.max_aggressive_lots, 50)
        # Check if we should buy mispriced asks
        if len(o_apx) > 0 and int(o_apx[0]) <= snipe_buy_px and int(o_apx[0]) >= pmin:
            best_a = int(o_apx[0])
            edge = r - best_a
            max_lots = int(min(agg_budget, max(1.0, edge / max(1.0, gamma_eff * inv_var_per_lot))))
            avail = int(o_alots[o_apx <= snipe_buy_px].sum())
            qty = min(max_lots, avail, qmax)
            if qty >= 1:
                lim = min(pmax, snipe_buy_px)
                ops.append(api.buy_ioc(lim, qty))
                pos += qty
                r = fv - gamma_eff * inv_var_per_lot * pos
        elif len(o_bpx) > 0 and int(o_bpx[0]) >= snipe_sell_px and int(o_bpx[0]) <= pmax:
            best_b = int(o_bpx[0])
            edge = best_b - r
            max_lots = int(min(agg_budget, max(1.0, edge / max(1.0, gamma_eff * inv_var_per_lot))))
            avail = int(o_blots[o_bpx >= snipe_sell_px].sum())
            qty = min(max_lots, avail, qmax)
            if qty >= 1:
                lim = max(pmin, snipe_sell_px)
                ops.append(api.sell_ioc(lim, qty))
                pos -= qty
                r = fv - gamma_eff * inv_var_per_lot * pos

        # ---- OPTIMAL BOOK-AWARE QUOTING ----
        min_edge = max(2.0, 0.5 * gamma_eff * inv_var_per_lot * 10.0)
        # Compute optimal bid and ask given competing book
        qbar = max(3.0, min(30.0, self.qbar_ema))

        def best_quote(side):
            """Return (price, qty) for resting order maximizing expected profit per step."""
            if side == 1:  # BUY (bid <= r - min_edge)
                max_bid = int(math.floor(r - min_edge))
                if max_bid < pmin:
                    return None
                # Also never cross other ask
                if len(o_apx) > 0:
                    max_bid = min(max_bid, int(o_apx[0]) - 1)
                if max_bid < pmin:
                    return None
                # Monopoly optimal bid
                d_mono = self._optimal_monopoly_offset(r - mu_u, sig_v, -1)
                p_mono = max(pmin, min(max_bid, int(math.floor(r - d_mono))))
                # Evaluate candidate prices: p_mono, improve best comp bid, join best comp bid, and deeper levels
                candidates = {p_mono, max_bid}
                if len(o_bpx) > 0:
                    cb0 = int(o_bpx[0])
                    if cb0 + 1 <= max_bid:
                        candidates.add(cb0 + 1)
                    if cb0 <= max_bid:
                        candidates.add(cb0)
                    for k in range(1, min(4, len(o_bpx))):
                        ck = int(o_bpx[k]) + 1
                        if pmin <= ck <= max_bid:
                            candidates.add(ck)
                best_p = p_mono
                best_ev = -1e18
                for p in candidates:
                    if p < pmin or p > max_bid:
                        continue
                    # Lots strictly ahead of us (other bots at price > p)
                    ahead = int(o_blots[o_bpx > p].sum()) if len(o_bpx) > 0 else 0
                    # If joining an existing level, assume we're at the back of it
                    if len(o_bpx) > 0:
                        ahead += int(o_blots[o_bpx == p].sum())
                    fill_prob = _norm_cdf((p - mu_u) / sig_v)
                    q_prob = math.exp(-ahead / qbar)
                    edge = r - p
                    ev = edge * fill_prob * q_prob
                    if ev > best_ev:
                        best_ev = ev
                        best_p = p
                # Order size: smaller when edge is thin, larger when monopoly/wide edge
                edge = r - best_p
                qty = int(min(qmax, max(5, round(min(40.0, max(10.0, 2.5 * edge))))))
                return best_p, qty
            else:  # SELL (ask >= r + min_edge)
                min_ask = int(math.ceil(r + min_edge))
                if min_ask > pmax:
                    return None
                if len(o_bpx) > 0:
                    min_ask = max(min_ask, int(o_bpx[0]) + 1)
                if min_ask > pmax:
                    return None
                d_mono = self._optimal_monopoly_offset(mu_u - r, sig_v, 1)
                p_mono = min(pmax, max(min_ask, int(math.ceil(r + d_mono))))
                candidates = {p_mono, min_ask}
                if len(o_apx) > 0:
                    ca0 = int(o_apx[0])
                    if ca0 - 1 >= min_ask:
                        candidates.add(ca0 - 1)
                    if ca0 >= min_ask:
                        candidates.add(ca0)
                    for k in range(1, min(4, len(o_apx))):
                        ck = int(o_apx[k]) - 1
                        if min_ask <= ck <= pmax:
                            candidates.add(ck)
                best_p = p_mono
                best_ev = -1e18
                for p in candidates:
                    if p < min_ask or p > pmax:
                        continue
                    ahead = int(o_alots[o_apx < p].sum()) if len(o_apx) > 0 else 0
                    if len(o_apx) > 0:
                        ahead += int(o_alots[o_apx == p].sum())
                    fill_prob = 1.0 - _norm_cdf((p - mu_u) / sig_v)
                    q_prob = math.exp(-ahead / qbar)
                    edge = p - r
                    ev = edge * fill_prob * q_prob
                    if ev > best_ev:
                        best_ev = ev
                        best_p = p
                edge = best_p - r
                qty = int(min(qmax, max(5, round(min(40.0, max(10.0, 2.5 * edge))))))
                return best_p, qty

        # Quote two levels per side: optimal competitive + monopoly backup
        want = {}
        bq = best_quote(1)
        if bq is not None:
            bp, bqty = bq
            want[(1, bp)] = bqty
            # Also add a deeper high-edge backup quote if far from monopoly
            d_mono = self._optimal_monopoly_offset(r - mu_u, sig_v, -1)
            bp2 = max(pmin, int(math.floor(r - d_mono)))
            if bp2 < bp - 3:
                want[(1, bp2)] = min(qmax, 40)
        sq = best_quote(-1)
        if sq is not None:
            sp, sqty = sq
            want[(-1, sp)] = sqty
            d_mono = self._optimal_monopoly_offset(mu_u - r, sig_v, 1)
            sp2 = min(pmax, int(math.ceil(r + d_mono)))
            if sp2 > sp + 3:
                want[(-1, sp2)] = min(qmax, 40)

        # Hard sanity guard on extreme inventory near bust
        max_pos = max(100, int(0.003 * eq))
        if pos >= max_pos:
            want = {k: v for k, v in want.items() if k[0] == -1}
        elif pos <= -max_pos:
            want = {k: v for k, v in want.items() if k[0] == 1}

        # Reconcile resting orders (keep orders within 1 tick if they are good to save queue priority)
        mine = api.my_orders()
        have = {}
        for oid, side, price, left in zip(mine.order_id, mine.side, mine.price, mine.remaining):
            key = (int(side), int(price))
            if key in want:
                cur = have.get(key, 0)
                if cur + int(left) <= want[key] + 10:
                    have[key] = cur + int(left)
                else:
                    ops.append(api.cancel(int(oid)))
            else:
                ops.append(api.cancel(int(oid)))
        for (side, price), qty in want.items():
            missing = qty - have.get((side, price), 0)
            if missing >= 3:
                missing = min(missing, qmax)
                ops.append(api.buy(price, missing) if side == 1 else api.sell(price, missing))
        return ops
