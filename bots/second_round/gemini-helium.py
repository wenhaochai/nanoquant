"""v02: BMA-ExactEP2 (24-model RW+OU filter) + tight competitive quoting + deep NPC tail ladder
+ multi-level IOC sweep + mood-aware shading + queue-priority hysteresis + sigma-aware CRRA."""
import math

_ISQRT2 = 0.7071067811865475
_ISQRT2PI = 0.3989422804014327

def _norm_cdf(z):
    return 0.5 * math.erfc(-z * _ISQRT2)

def _norm_pdf(z):
    return _ISQRT2PI * math.exp(-0.5 * z * z)

def _mills_gt(z):
    if z < -8.0:
        return 0.0
    if z < 6.0:
        c = 1.0 - _norm_cdf(z)
        return _norm_pdf(z) / c if c > 1e-15 else z + 1.0 / z
    return z + 1.0 / z

def _mills_lt(z):
    return _mills_gt(-z)

def _interval_moments(a, b):
    """For Z ~ N(0,1) truncated to [a, b], return (log_prob, mean, var_reduction_frac)."""
    if a < -10.0: a = -10.0
    if b > 10.0: b = 10.0
    if b <= a:
        return -25.0, 0.5 * (a + b), 0.0
    prob = _norm_cdf(b) - _norm_cdf(a)
    if prob < 1e-12:
        mid = 0.5 * (a + b)
        return -25.0, max(-3.5, min(3.5, mid)), 0.0
    pa = _norm_pdf(a)
    pb = _norm_pdf(b)
    inv_p = 1.0 / prob
    ez = (pa - pb) * inv_p
    ez2 = 1.0 + (a * pa - b * pb) * inv_p
    vz = ez2 - ez * ez
    if vz < 0.0: vz = 0.0
    elif vz > 1.0: vz = 1.0
    return math.log(prob), ez, 1.0 - vz


class Bot:
    def __init__(
        self,
        # Filter config
        use_bma=True,
        use_bma_w_temper=0.5,
        obs_eps=0.015,
        downweight_mixed=0.75,
        # Pricing / CRRA config
        tau_eff=3500.0,
        risk_mult=1.0,
        min_inv_slope=0.025,
        # Quoting / execution config
        min_half_spread=1.0,
        unc_k=0.15,
        take_edge=2.0,
        take_unc_k=0.20,
        use_multilevel_ioc=True,
        use_deep_ladder=True,
        use_mood_skew=0.15,
        hysteresis=1,
        # Safety config
        buster_sigma_mult=4.5,
        max_pos_cap=320,
    ):
        self.use_bma = use_bma
        self.w_temper = use_bma_w_temper
        self.obs_eps = obs_eps
        self.downweight_mixed = downweight_mixed
        self.tau_eff = float(tau_eff)
        self.risk_mult = float(risk_mult)
        self.min_inv_slope = float(min_inv_slope)
        self.min_half_spread = float(min_half_spread)
        self.unc_k = float(unc_k)
        self.take_edge = float(take_edge)
        self.take_unc_k = float(take_unc_k)
        self.use_multilevel_ioc = use_multilevel_ioc
        self.use_deep_ladder = use_deep_ladder
        self.use_mood_skew = float(use_mood_skew)
        self.hysteresis = int(hysteresis)
        self.buster_sigma_mult = float(buster_sigma_mult)
        self.max_pos_cap = int(max_pos_cap)
        self.initialized = False

    def _init(self, api):
        self.initialized = True
        self.pmin = int(api.price_min)
        self.pmax = int(api.price_max)
        self.qmax = int(api.qty_max)
        self.max_resting = int(api.max_resting)
        self.max_ops = int(api.max_ops)
        self.max_agg = int(api.max_aggressive_lots)
        self.gamma = float(api.crra_gamma)
        self.bust_level = float(api.bust_level)
        self.T = int(api.T)
        self.BUY = int(api.BUY)
        self.SELL = int(api.SELL)

        # Build parameter grid from public api.*_range (log-spaced!)
        def _log_pts(lo, hi, n):
            if n == 1:
                return [math.sqrt(lo * hi)]
            # Quantile midpoints of log-uniform prior!
            lr = math.log(hi / lo)
            return [lo * math.exp(lr * (i + 0.5) / n) for i in range(n)]

        if self.use_bma:
            sigs = _log_pts(api.sigma_range[0], api.sigma_range[1], 2)
            ss = _log_pts(api.s_range[0], api.s_range[1], 3)
            bs = _log_pts(api.b_range[0], api.b_range[1], 2)
            Ds = _log_pts(api.D_range[0], api.D_range[1], 2)
        else:
            sigs = _log_pts(api.sigma_range[0], api.sigma_range[1], 1)
            ss = _log_pts(api.s_range[0], api.s_range[1], 1)
            bs = _log_pts(api.b_range[0], api.b_range[1], 1)
            Ds = _log_pts(api.D_range[0], api.D_range[1], 1)

        # Flat Python lists for maximum speed (0.02-0.04 ms/step!)
        models = []
        for sg in sigs:
            for sv in ss:
                for bv in bs:
                    for dv in Ds:
                        rho = 1.0 - 2.0 / dv
                        models.append((sg, sv, bv, dv, rho, sg * sg, bv * bv * (1.0 - rho * rho), sv * sv))
        self.K = len(models)
        self.m_sig = [m[0] for m in models]
        self.m_s = [m[1] for m in models]
        self.m_b = [m[2] for m in models]
        self.m_D = [m[3] for m in models]
        self.m_rho = [m[4] for m in models]
        self.m_Q00 = [m[5] for m in models]
        self.m_Q11 = [m[6] for m in models]
        self.m_s2 = [m[7] for m in models]

        fv0 = float(api.fv0)
        self.x = [fv0] * self.K
        self.mu = [0.0] * self.K
        self.P00 = [2.0] * self.K
        self.P01 = [0.0] * self.K
        self.P11 = [m[2] * m[2] for m in models]
        self.logw = [0.0] * self.K

        # Posterior summary
        self.fv_hat = fv0
        self.mu_hat = 0.0
        self.fv_var = 2.0
        self.sig_hat = math.sqrt(api.sigma_range[0] * api.sigma_range[1])
        self.s_hat = math.sqrt(api.s_range[0] * api.s_range[1])
        self.b_hat = math.sqrt(api.b_range[0] * api.b_range[1])
        self.D_hat = math.sqrt(api.D_range[0] * api.D_range[1])
        self.q_ema = math.sqrt(api.qbar_range[0] * api.qbar_range[1])

    def _update_filter(self, api):
        bb = api.best_bid
        ba = api.best_ask
        tr = api.new_trades()
        n = len(tr.side)

        obs_kind = 0  # 0=none, 1=gt, 2=lt, 3=interval
        p_lo = 0.0
        p_hi = 0.0
        w_obs = 1.0
        eps = self.obs_eps

        if n == 0:
            eps = 0.0  # Guaranteed exact!
            if bb is not None and ba is not None:
                if ba > bb:
                    obs_kind = 3
                    p_lo = float(bb)
                    p_hi = float(ba)
                else:
                    return
            elif bb is not None:
                obs_kind = 1
                p_lo = float(bb)
            elif ba is not None:
                obs_kind = 2
                p_hi = float(ba)
            else:
                return
        else:
            sides = tr.side
            prices = tr.price
            qtys = tr.qty
            last_s = int(sides[n - 1])
            last_p = int(prices[n - 1])
            q_run = int(qtys[n - 1])
            p_prev = last_p
            i = n - 2
            if last_s == self.BUY:
                while i >= 0 and int(sides[i]) == self.BUY and int(prices[i]) <= p_prev:
                    p_prev = int(prices[i])
                    q_run += int(qtys[i])
                    i -= 1
                obs_kind = 1
                p_lo = float(last_p)
            else:
                while i >= 0 and int(sides[i]) == self.SELL and int(prices[i]) >= p_prev:
                    p_prev = int(prices[i])
                    q_run += int(qtys[i])
                    i -= 1
                obs_kind = 2
                p_hi = float(last_p)
            if i >= 0:
                w_obs = self.downweight_mixed
                eps = min(0.10, eps * 2.5)
            else:
                self.q_ema = 0.99 * self.q_ema + 0.01 * min(100.0, float(q_run))

        K = self.K
        xs = self.x
        mus = self.mu
        P00s = self.P00
        P01s = self.P01
        P11s = self.P11
        rhos = self.m_rho
        Q00s = self.m_Q00
        Q11s = self.m_Q11
        s2s = self.m_s2
        logws = self.logw
        wt = self.w_temper

        max_lw = -1e18
        for k in range(K):
            r = rhos[k]
            mu_k = mus[k] * r
            x_k = xs[k]
            p00 = P00s[k] + Q00s[k]
            p01 = P01s[k] * r
            p11 = r * r * P11s[k] + Q11s[k]

            m_pred = x_k + mu_k
            v_state = p00 + 2.0 * p01 + p11
            v_obs = s2s[k] + mu_k * mu_k
            v_tot = v_state + v_obs
            inv_st = 1.0 / math.sqrt(v_tot)

            if obs_kind == 1:  # V > p_lo
                z = (p_lo - m_pred) * inv_st
                if z < -8.0:
                    p_raw = 1.0
                    ez = 0.0
                    dv = 0.0
                elif z > 6.0:
                    p_raw = 1e-12
                    ez = 3.5
                    dv = 0.6
                else:
                    p_raw = 1.0 - _norm_cdf(z)
                    if p_raw < 1e-12: p_raw = 1e-12
                    lam_z = _norm_pdf(z) / p_raw
                    ez = lam_z
                    dv = lam_z * (lam_z - z)
                    # Robust mixture adjustment when eps > 0
                    if eps > 0.0:
                        wt_clean = (1.0 - eps) * p_raw / ((1.0 - eps) * p_raw + 0.5 * eps)
                        ez *= wt_clean
                        dv *= wt_clean
                lp = math.log((1.0 - eps) * p_raw + 0.5 * eps)
            elif obs_kind == 2:  # V < p_hi
                z = (p_hi - m_pred) * inv_st
                if z > 8.0:
                    p_raw = 1.0
                    ez = 0.0
                    dv = 0.0
                elif z < -6.0:
                    p_raw = 1e-12
                    ez = -3.5
                    dv = 0.6
                else:
                    p_raw = _norm_cdf(z)
                    if p_raw < 1e-12: p_raw = 1e-12
                    lam_z = _norm_pdf(z) / p_raw
                    ez = -lam_z
                    dv = lam_z * (lam_z + z)
                    if eps > 0.0:
                        wt_clean = (1.0 - eps) * p_raw / ((1.0 - eps) * p_raw + 0.5 * eps)
                        ez *= wt_clean
                        dv *= wt_clean
                lp = math.log((1.0 - eps) * p_raw + 0.5 * eps)
            else:  # obs_kind == 3: p_lo <= V <= p_hi
                a = (p_lo - m_pred) * inv_st
                b = (p_hi - m_pred) * inv_st
                lp, ez, dv = _interval_moments(a, b)

            if ez > 3.5: ez = 3.5
            elif ez < -3.5: ez = -3.5
            if dv < 0.0: dv = 0.0
            elif dv > 0.95: dv = 0.95

            lam = ez * inv_st
            delta = (w_obs * dv) / v_tot
            k0 = p00 + p01
            k1 = p01 + p11
            xs[k] = x_k + w_obs * k0 * lam
            mus[k] = mu_k + w_obs * k1 * lam
            p00 = p00 - delta * k0 * k0
            p01 = p01 - delta * k0 * k1
            p11 = p11 - delta * k1 * k1
            if p00 < 0.25: p00 = 0.25
            if p11 < 1.0: p11 = 1.0
            max_c = 0.98 * math.sqrt(p00 * p11)
            if p01 > max_c: p01 = max_c
            elif p01 < -max_c: p01 = -max_c
            P00s[k] = p00
            P01s[k] = p01
            P11s[k] = p11

            lw = logws[k] + wt * lp
            logws[k] = lw
            if lw > max_lw:
                max_lw = lw

        # Normalize BMA weights with small floor (-20) so models can recover if regime/noise shifts
        wsum = 0.0
        ws = [0.0] * K
        for k in range(K):
            lw = logws[k] - max_lw
            if lw < -20.0:
                lw = -20.0
            logws[k] = lw
            wk = math.exp(lw)
            ws[k] = wk
            wsum += wk
        inv_ws = 1.0 / wsum
        xh = 0.0; mh = 0.0; sigh = 0.0; sh = 0.0; bh = 0.0; dh = 0.0
        for k in range(K):
            wk = ws[k] * inv_ws
            ws[k] = wk
            xh += wk * xs[k]
            mh += wk * mus[k]
            sigh += wk * self.m_sig[k]
            sh += wk * self.m_s[k]
            bh += wk * self.m_b[k]
            dh += wk * self.m_D[k]
        # Total posterior variance = E[Var] + Var[E] (law of total variance!)
        fv_v = 0.0
        for k in range(K):
            d = xs[k] - xh
            fv_v += ws[k] * (P00s[k] + d * d)
        self.fv_hat = xh
        self.mu_hat = mh
        self.fv_var = fv_v
        self.sig_hat = sigh
        self.s_hat = sh
        self.b_hat = bh
        self.D_hat = dh

    def on_step(self, api):
        if not self.initialized:
            self._init(api)
        else:
            self._update_filter(api)

        pos = int(api.position)
        fv = self.fv_hat
        mu = self.mu_hat
        fv_std = math.sqrt(self.fv_var)
        sig = self.sig_hat
        eq = float(api.cash) + pos * fv
        steps_left = max(1.0, float(self.T - api.step))

        # Dynamic CRRA risk aversion with bust-buffer protection
        cushion = max(5000.0, eq - self.bust_level)
        eff_w = min(eq, cushion * 1.5) if eq < 70000.0 else eq
        eff_w = max(10000.0, eff_w)
        tau = min(steps_left, self.tau_eff)
        inv_slope = self.risk_mult * (self.gamma / eff_w) * (sig * sig) * tau
        inv_slope = max(inv_slope, self.min_inv_slope)

        # Sigma-aware bust-proof max position cap
        risk_per_lot = self.buster_sigma_mult * sig * math.sqrt(min(steps_left, 16000.0)) + 200.0
        max_pos = int(max(10.0, min(float(self.max_pos_cap), cushion / risk_per_lot)))

        # Reservation price (with optional mood-aware inventory advantage)
        res = fv - inv_slope * pos + self.use_mood_skew * mu
        unc_pad = self.unc_k * fv_std
        bb = api.best_bid
        ba = api.best_ask
        book = None
        if self.use_multilevel_ioc:
            book = api.book(k=16, exclude_mine=True)
            ob_bb = int(book.bid_px[0]) if len(book.bid_px) > 0 else None
            ob_ba = int(book.ask_px[0]) if len(book.ask_px) > 0 else None
        else:
            ob_bb = bb
            ob_ba = ba

        ops = []
        agg_rem = self.max_agg
        pos_eff = pos

        # 1. Aggressive IOC taking (single or multi-level sweep!)
        take_thr = self.take_edge + self.take_unc_k * fv_std
        if ob_ba is not None and ob_ba < res - take_thr and pos_eff < max_pos:
            if self.use_multilevel_ioc:
                # Sweep up through resting asks while marginal price stays profitable vs post-trade res!
                cum_q = 0
                limit_p = None
                for pr, qt in zip(book.ask_px, book.ask_lots):
                    pr_i = int(pr)
                    qt_i = int(qt)
                    if pr_i >= fv - inv_slope * (pos_eff + cum_q) + self.use_mood_skew * mu - take_thr:
                        break
                    room = min(agg_rem, max_pos - pos_eff) - cum_q
                    if room <= 0:
                        break
                    # Marginal break-even qty at this price
                    edge_p = (fv + self.use_mood_skew * mu) - pr_i - take_thr
                    q_lim = int(edge_p / inv_slope) - pos_eff - cum_q if inv_slope > 0 else room
                    take_lvl = min(qt_i, room, max(1, q_lim))
                    if take_lvl <= 0:
                        break
                    cum_q += take_lvl
                    limit_p = pr_i
                    if take_lvl < qt_i:
                        break
                if cum_q > 0 and limit_p is not None:
                    q_take = min(cum_q, self.qmax, agg_rem)
                    ops.append(api.buy_ioc(limit_p, q_take))
                    agg_rem -= q_take
            else:
                edge = res - ob_ba
                desired = int(max(1.0, min(agg_rem, max_pos - pos_eff, edge / inv_slope)))
                if desired > 0:
                    q_take = min(desired, self.qmax)
                    ops.append(api.buy_ioc(int(ob_ba), q_take))
                    agg_rem -= q_take
        elif ob_bb is not None and ob_bb > res + take_thr and pos_eff > -max_pos:
            if self.use_multilevel_ioc:
                cum_q = 0
                limit_p = None
                for pr, qt in zip(book.bid_px, book.bid_lots):
                    pr_i = int(pr)
                    qt_i = int(qt)
                    if pr_i <= fv - inv_slope * (pos_eff - cum_q) + self.use_mood_skew * mu + take_thr:
                        break
                    room = min(agg_rem, pos_eff + max_pos) - cum_q
                    if room <= 0:
                        break
                    edge_p = pr_i - (fv + self.use_mood_skew * mu) - take_thr
                    q_lim = int(edge_p / inv_slope) + pos_eff - cum_q if inv_slope > 0 else room
                    take_lvl = min(qt_i, room, max(1, q_lim))
                    if take_lvl <= 0:
                        break
                    cum_q += take_lvl
                    limit_p = pr_i
                    if take_lvl < qt_i:
                        break
                if cum_q > 0 and limit_p is not None:
                    q_take = min(cum_q, self.qmax, agg_rem)
                    ops.append(api.sell_ioc(limit_p, q_take))
                    agg_rem -= q_take
            else:
                edge = ob_bb - res
                desired = int(max(1.0, min(agg_rem, pos_eff + max_pos, edge / inv_slope)))
                if desired > 0:
                    q_take = min(desired, self.qmax)
                    ops.append(api.sell_ioc(int(ob_bb), q_take))
                    agg_rem -= q_take

        # 2. Passive Laddered Market Making
        base_half = self.min_half_spread + unc_pad
        want = {}
        if self.use_deep_ladder:
            # Tight inside (modest size to avoid bot AS) + HUGE deep tail ladder (vacuum NPC sweeps!)
            ladder = (
                (base_half, 10),
                (base_half + 2, 12),
                (base_half + 5, 14),
                (base_half + 9, 16),
                (base_half + 15, 20),
                (base_half + 23, 28),
                (base_half + 33, 38),
                (base_half + 45, 50),
                (base_half + 60, 65),
                (base_half + 78, 80),
                (base_half + 100, 100),
                (base_half + 128, 100),
            )
        else:
            ladder = (
                (base_half, 6),
                (base_half + 3, 8),
                (base_half + 8, 10),
                (base_half + 16, 12),
                (base_half + 28, 15),
                (base_half + 44, 18),
                (base_half + 64, 22),
                (base_half + 90, 25),
            )

        buy_room = max_pos - pos
        sell_room = max_pos + pos

        if buy_room > 0:
            used_b = 0
            cap_b = max(1, buy_room)
            for off, qty in ladder:
                if used_b >= cap_b:
                    break
                p = int(math.floor(res - off))
                if ba is not None and p >= ba:
                    p = ba - 1
                if p < self.pmin or p > self.pmax:
                    continue
                q = min(qty, self.qmax, cap_b - used_b)
                if q <= 0:
                    continue
                key = (self.BUY, p)
                want[key] = min(self.qmax, want.get(key, 0) + q)
                used_b += q

        if sell_room > 0:
            used_s = 0
            cap_s = max(1, sell_room)
            for off, qty in ladder:
                if used_s >= cap_s:
                    break
                p = int(math.ceil(res + off))
                if bb is not None and p <= bb:
                    p = bb + 1
                if p < self.pmin or p > self.pmax:
                    continue
                q = min(qty, self.qmax, cap_s - used_s)
                if q <= 0:
                    continue
                key = (self.SELL, p)
                want[key] = min(self.qmax, want.get(key, 0) + q)
                used_s += q

        # 3. Reconcile resting orders (with optional hysteresis to protect FIFO queue priority!)
        mine = api.my_orders()
        have = {}
        cancels = []
        hyst = self.hysteresis
        kept_near = {}  # track total kept orders
        for oid, side, price, rem in zip(mine.order_id, mine.side, mine.price, mine.remaining):
            oid_i = int(oid)
            sd = int(side)
            pr = int(price)
            rem_i = int(rem)
            key = (sd, pr)
            target = want.get(key, 0)
            cur = have.get(key, 0)
            if target > 0 and cur < target:
                if cur + rem_i <= target:
                    have[key] = cur + rem_i
                else:
                    new_q = target - cur
                    if new_q > 0:
                        ops.append(api.amend(oid_i, new_q))
                        have[key] = target
                    else:
                        cancels.append(oid_i)
            elif hyst > 0 and target == 0:
                # Keep order if within hyst ticks of a wanted order on same side with deficit!
                matched = None
                for d in (1, -1) if hyst == 1 else (1, -1, 2, -2):
                    nk = (sd, pr + d)
                    if nk in want and have.get(nk, 0) < want[nk]:
                        # Don't accidentally keep an order that's now crossed or too close
                        if sd == self.BUY and (ba is None or pr < ba) and pr <= math.floor(res - base_half + hyst):
                            matched = nk
                            break
                        if sd == self.SELL and (bb is None or pr > bb) and pr >= math.ceil(res + base_half - hyst):
                            matched = nk
                            break
                if matched is not None:
                    need = want[matched] - have.get(matched, 0)
                    if rem_i <= need:
                        have[matched] = have.get(matched, 0) + rem_i
                    else:
                        ops.append(api.amend(oid_i, need))
                        have[matched] = want[matched]
                else:
                    cancels.append(oid_i)
            else:
                cancels.append(oid_i)

        # Ensure cancels fit first so we don't exceed max_resting
        for oid_i in cancels:
            if len(ops) >= self.max_ops:
                break
            ops.append(api.cancel(oid_i))

        for (side, price), target in want.items():
            if len(ops) >= self.max_ops:
                break
            missing = target - have.get((side, price), 0)
            if missing > 0:
                q = min(missing, self.qmax)
                ops.append(api.buy(price, q) if side == self.BUY else api.sell(price, q))

        return ops
