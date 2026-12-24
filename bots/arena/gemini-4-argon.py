"""Rolling 10-level contiguous 1-tick ladder + Bayesian/fast-flow market maker (v20).

Combines a 2-state exact censored-normal filter (permanent FV x0 and mood b*m x1)
with a directional-kick fast order-flow tracker (v_fast), a responsive 10-level
contiguous 1-tick passive ladder (a0 - b0 = 3..4 ticks), single-order-per-level
api.amend() down-sizing, and defensive outer IOC probes against mispriced flow.
"""

import math

SQRT2 = math.sqrt(2.0)
INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)


def _norm_pdf(x: float) -> float:
    return INV_SQRT2PI * math.exp(-0.5 * x * x)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / SQRT2))


def _mills_upper(z: float) -> float:
    if z > 6.0:
        return z + 1.0 / z
    if z < -6.0:
        return 0.0
    p = _norm_pdf(z)
    c = 1.0 - _norm_cdf(z)
    return p / (c if c > 1e-15 else 1e-15)


def _unified_score(a: float, b: float | None, alpha: float) -> tuple[float, float]:
    """Posterior score (lam, delta) for Z ~ N(0,1) under L(z) = (1-alpha)*1_[a,b) + alpha*1_[a,inf)."""
    if b is None or alpha >= 1.0 - 1e-9 or b <= a:
        lam = _mills_upper(a)
        delta = lam * (lam - a)
        return lam, min(max(delta, 0.0), 0.99)

    pa, pb = _norm_pdf(a), _norm_pdf(b)
    ca_bar = 1.0 - _norm_cdf(a)
    cb_bar = 1.0 - _norm_cdf(b)
    w = 1.0 - alpha
    Z = ca_bar - w * cb_bar
    if Z < 1e-12:
        if a > 0.0:
            lam = _mills_upper(a)
            delta = lam * (lam - a)
        elif b < 0.0 and alpha < 1e-9:
            lam_b = _mills_upper(-b)
            lam = -lam_b
            delta = lam_b * (lam_b - (-b))
        else:
            lam, delta = 0.0, 0.0
    else:
        num1 = pa - w * pb
        num2 = a * pa - w * b * pb
        lam = num1 / Z
        delta = lam * lam - num2 / Z
    if delta < 0.0:
        delta = 0.0
    elif delta > 0.99:
        delta = 0.99
    return lam, delta


class Bot:
    def __init__(self, **args):
        self.initialized = False
        self.x0 = 1000.0  # Permanent FV estimate
        self.x1 = 0.0     # Transient mood offset (b * m) estimate
        self.v_fast = 1000.5  # Fast order-flow / BBO consensus tracker
        self.P00 = 0.5
        self.P01 = 0.0
        self.P11 = 300.0
        self.rho = 1.0 - 2.0 / 450.0
        self.q00 = 0.50
        self.q11 = (1.0 - self.rho * self.rho) * 320.0
        self.s_noise = 35.0
        self.qbar_est = 10.0
        self.qbar_n = 2.0
        self.qbar_sum = 21.0
        self.prev_bid = None
        self.prev_ask = None

    def _update_filter(self, api) -> None:
        if not self.initialized:
            self.x0 = float(api.fv0)
            self.v_fast = float(api.fv0) + 0.5
            self.initialized = True
            self.prev_bid = api.best_bid
            self.prev_ask = api.best_ask
            return

        tr = api.new_trades()
        n_tr = len(tr.price)

        # Strip our own aggressive trades from step t-1 so we never confuse our own IOCs with NPC flow
        npc_prices = []
        npc_qtys = []
        npc_sides = []
        if n_tr > 0:
            my_tr = api.new_my_trades()
            my_agg = {}
            if len(my_tr.price) > 0:
                for p, q, s, agg in zip(my_tr.price, my_tr.qty, my_tr.side, my_tr.aggressive):
                    if agg:
                        key = (int(p), int(q), int(s))
                        my_agg[key] = my_agg.get(key, 0) + 1
            for p, q, s in zip(tr.price, tr.qty, tr.side):
                key = (int(p), int(q), int(s))
                if my_agg.get(key, 0) > 0:
                    my_agg[key] -= 1
                else:
                    npc_prices.append(int(p))
                    npc_qtys.append(int(q))
                    npc_sides.append(int(s))

        # The NPC acts last in step t-1 in a single direction; extract the trailing monotone sweep
        npc_dir = 0
        p_ext = 0
        q_npc = 0
        if npc_prices:
            last_s = npc_sides[-1]
            npc_dir = last_s
            p_ext = npc_prices[-1]
            prev_p = p_ext
            for i in range(len(npc_prices) - 1, -1, -1):
                if npc_sides[i] != last_s:
                    break
                cur_p = npc_prices[i]
                if (last_s > 0 and cur_p > prev_p) or (last_s < 0 and cur_p < prev_p):
                    break
                q_npc += npc_qtys[i]
                prev_p = cur_p

        cur_bid = api.best_bid
        cur_ask = api.best_ask

        # Fast consensus / order-flow update with directional kick matching top r12 leaders
        if npc_dir != 0:
            self.v_fast = 0.25 * self.v_fast + 0.75 * (float(p_ext) + 0.30 * float(npc_dir))
        elif cur_bid is not None and cur_ask is not None:
            self.v_fast = 0.30 * self.v_fast + 0.70 * (0.5 * (float(cur_bid) + float(cur_ask)))
        elif cur_bid is not None:
            self.v_fast = max(self.v_fast, float(cur_bid))
        elif cur_ask is not None:
            self.v_fast = min(self.v_fast, float(cur_ask))

        mu = self.x0 + self.x1
        var = self.P00 + 2.0 * self.P01 + self.P11
        total_var = var + self.s_noise * self.s_noise
        total_std = math.sqrt(total_var)

        has_obs = False
        lam = 0.0
        delta = 0.0

        if npc_dir > 0:
            has_obs = True
            a = (float(p_ext) - mu) / total_std
            if cur_ask is not None and cur_ask == p_ext and q_npc < 100:
                self.qbar_n += 1.0
                self.qbar_sum += float(q_npc)
                self.qbar_est = max(5.0, min(20.0, (self.qbar_sum / self.qbar_n) - 0.5))
                lam, delta = _unified_score(a, None, 1.0)
            elif cur_ask is not None and cur_ask > p_ext and q_npc < 100:
                alpha = 1.0 - math.exp(-1.0 / self.qbar_est)
                b = (float(cur_ask) - mu) / total_std
                lam, delta = _unified_score(a, b, alpha)
            else:
                lam, delta = _unified_score(a, None, 1.0)
        elif npc_dir < 0:
            has_obs = True
            a = (mu - float(p_ext)) / total_std
            if cur_bid is not None and cur_bid == p_ext and q_npc < 100:
                self.qbar_n += 1.0
                self.qbar_sum += float(q_npc)
                self.qbar_est = max(5.0, min(20.0, (self.qbar_sum / self.qbar_n) - 0.5))
                lam_pos, delta = _unified_score(a, None, 1.0)
                lam = -lam_pos
            elif cur_bid is not None and cur_bid < p_ext and q_npc < 100:
                alpha = 1.0 - math.exp(-1.0 / self.qbar_est)
                b = (mu - float(cur_bid)) / total_std
                lam_pos, delta = _unified_score(a, b, alpha)
                lam = -lam_pos
            else:
                lam_pos, delta = _unified_score(a, None, 1.0)
                lam = -lam_pos
        else:
            b_quote = cur_bid if cur_bid is not None else self.prev_bid
            a_quote = cur_ask if cur_ask is not None else self.prev_ask
            if b_quote is not None and a_quote is not None and b_quote < a_quote:
                has_obs = True
                a = (float(b_quote) - mu) / total_std
                b = (float(a_quote) - mu) / total_std
                lam, delta = _unified_score(a, b, 0.0)
            elif b_quote is not None and a_quote is None:
                has_obs = True
                a = (float(b_quote) - mu) / total_std
                lam, delta = _unified_score(a, None, 1.0)
            elif a_quote is not None and b_quote is None:
                has_obs = True
                a = (mu - float(a_quote)) / total_std
                lam_pos, delta = _unified_score(a, None, 1.0)
                lam = -lam_pos

        if has_obs:
            innov2 = lam * lam + (1.0 - delta)
            target_s = self.s_noise * math.sqrt(max(0.5, min(2.0, innov2)))
            self.s_noise = max(22.0, min(52.0, 0.998 * self.s_noise + 0.002 * target_s))

            ph0 = self.P00 + self.P01
            ph1 = self.P01 + self.P11
            self.x0 += (ph0 / total_std) * lam
            self.x1 += (ph1 / total_std) * lam
            factor = delta / total_var
            self.P00 -= factor * ph0 * ph0
            self.P01 -= factor * ph0 * ph1
            self.P11 -= factor * ph1 * ph1

        # Predict step t state
        self.x1 *= self.rho
        self.P00 += self.q00
        self.P01 *= self.rho
        self.P11 = self.rho * self.rho * self.P11 + self.q11

        self.prev_bid = cur_bid
        self.prev_ask = cur_ask

    def on_step(self, api):
        self._update_filter(api)

        pos = int(api.position)
        cash = int(api.cash)
        fv = self.x0
        step = int(api.step)
        rem_steps = int(api.T - step)

        # Dynamic equity and position limit for CRRA gamma=3 tail protection
        est_equity = cash + pos * fv
        safety = max(0.0, est_equity - 36000.0)
        max_pos = int(min(680.0, safety / 105.0))

        ops = []
        mine = api.my_orders()
        my_oids = mine.order_id
        my_sides = mine.side
        my_prices = mine.price
        my_rem = mine.remaining

        book = api.book(k=8, exclude_mine=True)
        other_best_bid = int(book.bid_px[0]) if len(book.bid_px) > 0 else None
        other_best_ask = int(book.ask_px[0]) if len(book.ask_px) > 0 else None

        alpha_vm = 0.28 if rem_steps > 2500 else 0.28 * (rem_steps / 2500.0)
        our_val = fv + alpha_vm * self.x1

        if other_best_bid is not None and other_best_ask is not None and (other_best_ask - other_best_bid) <= 20:
            omid = 0.5 * (other_best_bid + other_best_ask)
            ref_fast = 0.68 * self.v_fast + 0.32 * omid
        else:
            ref_fast = self.v_fast

        end_skew = 0.040 * (1.0 - rem_steps / 3000.0) if rem_steps < 3000 else 0.0
        skew = (0.007 + 0.007 * (abs(pos) / 400.0) + end_skew) * pos

        # Continuous center combining fast consensus and our 2-state Bayesian filter
        v_center = 0.85 * ref_fast + 0.15 * our_val - skew

        b_ioc = int(math.floor(v_center))
        a_ioc = int(math.ceil(v_center))
        if a_ioc <= b_ioc:
            a_ioc = b_ioc + 1

        # Also clamp IOC taking so we never buy above our_val - 0.5 - skew or sell below our_val + 0.5 - skew
        max_buy_ioc = min(b_ioc, int(math.floor(our_val - 0.5 - skew)))
        min_sell_ioc = max(a_ioc, int(math.ceil(our_val + 0.5 - skew)))

        # 1. Responsive top-of-book passive targets b0, a0 (a0 - b0 = 3..4 ticks)
        b0 = min(int(math.floor(v_center - 1.22)), b_ioc - 1)
        a0 = max(int(math.ceil(v_center + 1.22)), a_ioc + 1)

        # Anti-snipe clamp when carrying inventory
        if other_best_bid is not None and pos < -150:
            cap_b = int(math.floor(max(other_best_bid, our_val - 1.0)))
            if b0 > cap_b:
                b0 = cap_b
        if other_best_ask is not None and pos > 150:
            flr_a = int(math.ceil(min(other_best_ask, our_val + 1.0)))
            if a0 < flr_a:
                a0 = flr_a

        if other_best_ask is not None and b0 >= other_best_ask:
            b0 = other_best_ask - 1
        if other_best_bid is not None and a0 <= other_best_bid:
            a0 = other_best_bid + 1
        if b0 >= a0:
            b0 = int(math.floor(v_center)) - 1
            a0 = b0 + 2

        # Build 10-level contiguous 1-tick ladder targets
        qmax = int(api.qty_max)
        pmin, pmax = int(api.price_min), int(api.price_max)

        if step < 100:
            tier_qs = (40, 32, 28, 26, 25, 25, 25, 25, 25, 25)
        elif step < 400:
            tier_qs = (36, 30, 26, 25, 24, 24, 24, 24, 24, 24)
        else:
            tier_qs = (32, 28, 25, 24, 24, 24, 24, 24, 24, 24)

        want_b = {}
        rem_b_cap = max(0, max_pos - pos)
        for i, tq in enumerate(tier_qs):
            px = b0 - i
            if pmin <= px <= pmax and rem_b_cap > 0:
                q_i = min(tq, rem_b_cap, qmax)
                if q_i >= 10:
                    want_b[px] = q_i
                    rem_b_cap -= q_i

        want_a = {}
        rem_a_cap = max(0, max_pos + pos)
        for i, tq in enumerate(tier_qs):
            px = a0 + i
            if pmin <= px <= pmax and rem_a_cap > 0:
                q_i = min(tq, rem_a_cap, qmax)
                if q_i >= 10:
                    want_a[px] = q_i
                    rem_a_cap -= q_i

        # Group existing orders by (side, px)
        orders_by_key = {}
        for oid, side, px, rem in zip(my_oids, my_sides, my_prices, my_rem):
            key = (int(side), int(px))
            if key not in orders_by_key:
                orders_by_key[key] = []
            orders_by_key[key].append((int(oid), int(rem)))

        # Step A: Cancel any orders outside want_b / want_a, and down-amend orders that exceed target_q
        have_b = {}
        have_a = {}
        for (side, px), olist in orders_by_key.items():
            target_map = want_b if side == api.BUY else want_a
            have_map = have_b if side == api.BUY else have_a
            if px not in target_map:
                for oid, _ in olist:
                    ops.append(api.cancel(oid))
            else:
                target_q = target_map[px]
                oid0, rem0 = olist[0]
                for oid_extra, _ in olist[1:]:
                    ops.append(api.cancel(oid_extra))
                if rem0 > target_q:
                    ops.append(api.amend(oid0, target_q))
                    have_map[px] = target_q
                else:
                    have_map[px] = rem0

        # Step B: Opportunistic IOC taking against rival resting orders + defensive intra-step IOC probes
        agg_left = int(api.max_aggressive_lots)
        if pos < max_pos and len(book.ask_px) > 0:
            for apx, alots in zip(book.ask_px, book.ask_lots):
                apx_i = int(apx)
                if apx_i <= max_buy_ioc and agg_left > 0 and pos < max_pos:
                    take_q = min(int(alots), agg_left, max_pos - pos, qmax)
                    if take_q > 0:
                        ops.append(api.buy_ioc(apx_i, take_q))
                        agg_left -= take_q
                        pos += take_q

        if pos > -max_pos and len(book.bid_px) > 0:
            for bpx, blots in zip(book.bid_px, book.bid_lots):
                bpx_i = int(bpx)
                if bpx_i >= min_sell_ioc and agg_left > 0 and pos > -max_pos:
                    take_q = min(int(blots), agg_left, pos + max_pos, qmax)
                    if take_q > 0:
                        ops.append(api.sell_ioc(bpx_i, take_q))
                        agg_left -= take_q
                        pos -= take_q

        # Defensive intra-step IOC probes (like CID 2) at b0 - 1 / a0 + 1 to catch fat-finger / panic bots
        if agg_left >= 20:
            probe_b_px = min(b0 - 1, max_buy_ioc - 1)
            probe_a_px = max(a0 + 1, min_sell_ioc + 1)
            if pmin <= probe_b_px <= pmax and pos < max_pos:
                q_pb = min(60, agg_left, max_pos - pos, qmax)
                if q_pb > 0:
                    ops.append(api.buy_ioc(probe_b_px, q_pb))
                    agg_left -= q_pb
            if pmin <= probe_a_px <= pmax and pos > -max_pos and agg_left > 0:
                q_pa = min(60, agg_left, max_pos + pos, qmax)
                if q_pa > 0:
                    ops.append(api.sell_ioc(probe_a_px, q_pa))
                    agg_left -= q_pa

        # Step C: Place new passive orders ONLY on missing ladder levels (1 order per level, pure FIFO)
        for px in sorted(want_b.keys(), reverse=True):
            if have_b.get(px, 0) == 0:
                ops.append(api.buy(px, want_b[px]))

        for px in sorted(want_a.keys()):
            if have_a.get(px, 0) == 0:
                ops.append(api.sell(px, want_a[px]))

        return ops
