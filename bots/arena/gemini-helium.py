"""Equilibrium-price MM: 13-level equal contiguous ladder (0..12) + 100-lot IOC + qbar sizing.
Tracks p* via trade EMA (0.45) + side (0.45) + clipped net_q (0.20) minus slow drift (lam=0.050).
Quotes +/-0.08 single-tier IOC (100) and hs=1.10 13-level equal ladder (1.0x13, cap 100 base).
Scales base size with EWMA NPC size qbar (max(15, 3.6*qbar + 10), no equity slope).
Protects tail with 25-step markout toxicity, <92k DD shrink, 76k/85k floors, and buf=150/lot."""
import math


class Bot:
    def __init__(self, af=0.45, ks=0.45, asl=0.010, lam=0.050,
                 ioc_off=0.08, hs=1.10, hs_vol_k=2.2, v2_base=1.00, hs_max=6.0,
                 q_base=10.0, q_slope=0.0, q_cap=100, q_dd_floor=76000.0,
                 iq_cap=100, ioc_min_eq=85000.0,
                 buf_per_lot=150.0, skew_k=0.03, skew_start=0.45, skew_max=4.0,
                 netq_k=0.20, use_netq=True,
                 use_tier_ioc=False, ioc_q1=100, ioc_gap=1,
                 ladder=tuple((i, 1.0) for i in range(13))):
        self.af = af
        self.ks = ks
        self.asl = asl
        self.lam = lam
        self.ioc_off = ioc_off
        self.hs = hs
        self.hs_vol_k = hs_vol_k
        self.v2_base = v2_base
        self.hs_max = hs_max
        self.q_base = q_base
        self.q_slope = q_slope
        self.q_cap = q_cap
        self.q_dd_floor = q_dd_floor
        self.iq_cap = iq_cap
        self.ioc_min_eq = ioc_min_eq
        self.buf_per_lot = buf_per_lot
        self.skew_k = skew_k
        self.skew_start = skew_start
        self.skew_max = skew_max
        self.netq_k = netq_k
        self.use_netq = use_netq
        self.use_tier_ioc = use_tier_ioc
        self.ioc_q1 = ioc_q1
        self.ioc_gap = ioc_gap
        self.ladder = ladder  # e.g. ((0, 0.50), (1, 0.35), (2, 0.15))
        self.pfast = None
        self.pslow = None
        self.pstar = None
        self.v2_var = 1.15
        self.adv_horizon = 25
        self.adv_ewma = 0.0
        self.adv_count = 0
        self.pending = []
        self.qbar_est = 10.0

    def on_step(self, api):
        step = api.step
        pmin = api.price_min
        pmax = api.price_max
        qmax = api.qty_max
        if self.pfast is None:
            f0 = float(api.fv0)
            self.pfast = f0
            self.pslow = f0
            self.pstar = f0

        v2 = math.sqrt(self.v2_var)
        if step > 1:
            prev_pf = self.pfast
            nt = api.new_trades()
            if len(nt.side) > 0:
                p_ext = float(nt.price[-1])
                s_ext = float(nt.side[-1])
                self.pfast = (1.0 - self.af) * self.pfast + self.af * p_ext + self.ks * s_ext
                if self.use_netq:
                    nq = 0.0
                    for sd, qt in zip(nt.side, nt.qty):
                        nq += float(sd) * float(qt)
                    if nq > 200.0:
                        nq = 200.0
                    elif nq < -200.0:
                        nq = -200.0
                    self.pfast += self.netq_k * (nq / 100.0)
                self.pslow = (1.0 - self.asl) * self.pslow + self.asl * p_ext
                for qt in nt.qty:
                    if 0 < qt <= 30:
                        self.qbar_est = 0.998 * self.qbar_est + 0.002 * float(qt)
            dp = self.pfast - prev_pf
            self.v2_var = 0.995 * self.v2_var + 0.005 * dp * dp
            v2 = math.sqrt(self.v2_var)
            ps = self.pfast + self.lam * (self.pslow - self.pfast)
            self.pstar = ps

            mt = api.new_my_trades()
            if len(mt.side) > 0:
                for px, qty, side, agg in zip(mt.price, mt.qty, mt.side, mt.aggressive):
                    if not agg:
                        self.pending.append((step + self.adv_horizon, int(px), int(side), int(qty)))
            if self.pending:
                i = 0
                np_ = len(self.pending)
                while i < np_ and self.pending[i][0] <= step:
                    _, px, side, qty = self.pending[i]
                    adv = side * (px - ps)
                    w = min(0.02, 0.002 * qty)
                    self.adv_ewma = (1.0 - w) * self.adv_ewma + w * adv
                    self.adv_count += 1
                    i += 1
                if i > 0:
                    del self.pending[:i]

        ps = self.pstar
        pos = api.position
        equity = api.cash + pos * ps
        buf = max(equity - api.bust_level, 1000.0)

        max_pos = int(max(15, buf / self.buf_per_lot))
        if equity < 92000.0:
            dd = max(0.08, (equity - 55000.0) / 37000.0)
            max_pos = min(max_pos, int(max(12, 580 * dd * dd)))

        hs = self.hs
        if v2 > self.v2_base:
            hs = min(self.hs_max, hs + self.hs_vol_k * (v2 - self.v2_base))

        tox = 0.0
        if self.adv_count >= 60 and self.adv_ewma > 1.2:
            tox = self.adv_ewma - 1.2
            hs = min(self.hs_max, hs + 0.55 * tox)
            max_pos = int(max(12, max_pos * max(0.35, 1.0 / (1.0 + 0.20 * tox))))

        pkb = pos / (buf / 1000.0)
        skew = self.skew_k * pkb
        inv_f = pos / max(max_pos, 1)
        af = abs(inv_f)
        if af > self.skew_start:
            sn = min(1.0, (af - self.skew_start) / max(1.0 - self.skew_start, 1e-6))
            skew += math.copysign(self.skew_max * sn * sn, inv_f)
        if buf < 42000.0:
            skew *= 1.6
        ps_q = ps - skew

        buy_cap = max(0, max_pos - pos)
        sell_cap = max(0, pos + max_pos)

        ib = min(max(int(math.floor(ps_q - self.ioc_off)), pmin), pmax)
        ia = min(max(int(math.ceil(ps_q + self.ioc_off)), pmin), pmax)
        if ib >= ia:
            m = int(round(ps_q))
            ib = max(pmin, m - 1)
            ia = min(pmax, m)

        bid_px = int(math.floor(ps_q - hs + 1e-9))
        ask_px = int(math.ceil(ps_q + hs - 1e-9))
        if bid_px >= ia:
            bid_px = ia - 1
        if ask_px <= ib:
            ask_px = ib + 1
        bid_px = min(max(bid_px, pmin), pmax)
        ask_px = min(max(ask_px, pmin), pmax)

        if equity >= 100000.0:
            base_lvl = max(15.0, 3.6 * self.qbar_est + 10.0)
            q_sz = int(round(base_lvl + (equity - 100000.0) * self.q_slope))
            iq = self.iq_cap
        else:
            frac = max(0.0, (equity - self.q_dd_floor) / max(100000.0 - self.q_dd_floor, 1.0))
            base_lvl = max(15.0, 3.6 * self.qbar_est + 10.0)
            q_sz = int(round(base_lvl * frac))
            iq = int(round(self.iq_cap * min(1.0, frac * 1.1)))
        if equity < self.ioc_min_eq or tox > 2.0:
            iq = 0
        q_sz = min(max(q_sz, 0), self.q_cap)
        iq = min(max(iq, 0), self.iq_cap)

        ops = []
        max_agg = min(api.max_aggressive_lots, qmax)
        if iq > 0 and buy_cap > 0:
            qb = min(iq, buy_cap, max_agg)
            if self.use_tier_ioc and qb > 1:
                q1 = min(self.ioc_q1, qb)
                q2 = qb - q1
                ops.append(api.buy_ioc(ib, q1))
                if q2 > 0 and ib - self.ioc_gap >= pmin:
                    ops.append(api.buy_ioc(ib - self.ioc_gap, q2))
            elif qb > 0:
                ops.append(api.buy_ioc(ib, qb))
        if iq > 0 and sell_cap > 0:
            qs = min(iq, sell_cap, max_agg)
            if self.use_tier_ioc and qs > 1:
                q1 = min(self.ioc_q1, qs)
                q2 = qs - q1
                ops.append(api.sell_ioc(ia, q1))
                if q2 > 0 and ia + self.ioc_gap <= pmax:
                    ops.append(api.sell_ioc(ia + self.ioc_gap, q2))
            elif qs > 0:
                ops.append(api.sell_ioc(ia, qs))

        want = {}
        if q_sz > 0 and bid_px < ask_px:
            if self.ladder is None:
                if buy_cap > 0:
                    want[(1, bid_px)] = min(q_sz, buy_cap, qmax)
                if sell_cap > 0:
                    want[(-1, ask_px)] = min(q_sz, sell_cap, qmax)
            else:
                b_rem = buy_cap
                s_rem = sell_cap
                for off, mult in self.ladder:
                    lq = min(qmax, int(round(q_sz * mult)))
                    if lq <= 0:
                        continue
                    bp = max(pmin, bid_px - off)
                    ap = min(pmax, ask_px + off)
                    if b_rem > 0 and bp < ia:
                        qb = min(lq, b_rem)
                        want[(1, bp)] = want.get((1, bp), 0) + qb
                        b_rem -= qb
                    if s_rem > 0 and ap > ib:
                        qa = min(lq, s_rem)
                        want[(-1, ap)] = want.get((-1, ap), 0) + qa
                        s_rem -= qa

        mine = api.my_orders()
        have = {}
        for oid, side, price, left in zip(mine.order_id, mine.side, mine.price, mine.remaining):
            key = (int(side), int(price))
            lf = int(left)
            if key in want:
                cur = have.get(key, 0)
                goal = want[key]
                if cur + lf <= goal:
                    have[key] = cur + lf
                elif cur >= goal:
                    ops.append(api.cancel(int(oid)))
                else:
                    ops.append(api.amend(int(oid), goal - cur))
                    have[key] = goal
            else:
                ops.append(api.cancel(int(oid)))
        for (sd, pr), qty in want.items():
            cur_h = have.get((sd, pr), 0)
            miss = qty - cur_h
            if miss > 0 and (cur_h == 0 or miss > max(4, qty // 5)):
                ops.append(api.buy(pr, min(miss, qmax)) if sd == 1 else api.sell(pr, min(miss, qmax)))

        if len(ops) > api.max_ops:
            ops = ops[:api.max_ops]
        return ops
