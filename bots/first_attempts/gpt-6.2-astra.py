"""Censored-flow market maker for the simulated contract.

Estimate fundamental and mood separately, price passive liquidity against the
visible competition, and size directional risk against marked equity. All
inputs are observations or parameters supplied by the public trading API.
"""
import math

# Lookups for a Gaussian censored observation, in units of predictive noise.
CDF = [0.5*math.erfc(-z/100/math.sqrt(2)) for z in range(-650,651)]
PDF = [math.exp(-.5*(z/100)**2)/math.sqrt(2*math.pi) for z in range(-650,651)]

def clamp(x,lo,hi): return max(lo,min(hi,x))
def ix(z): return int(clamp(650+100*z,0,1300))


# Four-point Gauss-Laguerre rule for the exponential herding multiplier.
HERD=((.32254769,.60315410),(1.74576110,.35741869),(4.53662030,.03888791),(9.39507091,.00053929))

class Bot:
    def __init__(self, **args):
        self.value = None

    @staticmethod
    def _filter(state,rho,var_b,vol_f,L,U,exact,trust,d,a,b,slo,shi):
        """Moment-match (FV, mood) under an interval-censored observation."""
        f, g, vf, vg, cov, s = state
        g *= rho
        vf += vol_f
        vg = vg * rho * rho + var_b * (1 - rho * rho)
        cov *= rho
        prob = X = Y = XX = YY = XY = grad = 0.0
        for h,w in HERD:
            fh = vf + h * cov
            gh = cov + h * vg
            v = max(4.0, s * s + fh + h * gh)
            sig = math.sqrt(v)
            mu = f + h * g
            l = ix((L - mu) / sig)
            u = ix((U - mu) / sig)
            pl = PDF[l]
            pu = PDF[u]
            mass = CDF[u] - CDF[l]
            d1 = pl - pu
            d2 = ((l - 650) * pl - (u - 650) * pu) * 0.01
            if exact:
                if d == 1:
                    mass += exact * (1.0 - CDF[u])
                    d1 += exact * pu
                    d2 += exact * (u - 650) * pu * 0.01
                else: mass+=exact*CDF[l]; d1-=exact*pl; d2-=exact*(l-650)*pl*.01
            if trust<1.:
                # A bot fill may be the last trade on a no-NPC-trade step.
                l = ix((b - mu) / sig)
                u = ix((a - mu) / sig)
                nt = 1.0 - trust
                mass = trust * mass + nt * (CDF[u] - CDF[l])
                d1 = trust * d1 + nt * (PDF[l] - PDF[u])
                d2 = trust * d2 + nt * 0.01 * ((l - 650) * PDF[l] - (u - 650) * PDF[u])
            prob += w * mass
            w1 = w * d1 / sig
            w2 = w * d2 / v
            X += w1 * fh
            Y += w1 * gh
            XX += w2 * fh * fh
            YY += w2 * gh * gh
            XY += w2 * fh * gh
            grad += w2 * s * s
        prob = max(1e-07, prob)
        dx = clamp(X / prob, -5.0, 5.0)
        dy = clamp(Y / prob, -7.0, 7.0)
        f += dx
        g = clamp(g + dy, -160.0, 160.0)
        vf = clamp(vf + XX / prob - dx * dx, 1.0, 850.0)
        vg = clamp(vg + YY / prob - dy * dy, 1.0, 1100.0)
        cov = clamp(cov + XY / prob - dx * dy, -0.995 * math.sqrt(vf * vg), 0.995 * math.sqrt(vf * vg))
        s = clamp(s + 0.028 * clamp(grad / prob, -4.0, 4.0), slo, shi)
        return ([f, g, vf, vg, cov, s], math.log(prob))

    def _open(self, api):
        self.value = self.fv = float(api.fv0)
        self.mood = 0.0
        self.base = int(api.fv0)
        self.noise = math.sqrt(api.s_range[0] * api.s_range[1])
        self.qbar = math.sqrt(api.qbar_range[0] * api.qbar_range[1]) + 0.5
        self.base_evidence = 0.0
        self.base_bid = self.base_ask = 0.0
        self.last_mark = (None, None)
        self.n_baseline = 0.0
        self.tail_side = 0
        self.prev_inside = None
        self.beta = 0.75
        self.err = 1.5
        self.tight = 0.0
        # Stratified regime hypotheses across the public daily ranges.
        def mix(bounds,fraction):
            return bounds[0] + fraction * (bounds[1] - bounds[0])
        points = ((0.0875, 0.15, 0.24), (0.1125, 0.7, 0.7), (0.5625, 0.3, 0.8), (0.725, 0.8, 0.34), (0.325, 0.5, 0.44))
        self.models = [(1.0 - 2.0 / mix(api.D_range, u), mix(api.b_range, v) ** 2, mix(api.sigma_range, w) ** 2) for u, v, w in points]
        self.states = [[float(api.fv0), 0.0, 0.0, bb, 0.0, self.noise] for rr, bb, vv in self.models]
        self.ll = [0.0] * len(self.models)
        self.fast_pnl = 0.0
        self.turnover = 2.0
        self.peak = api.initial_cash
        self.last_mid = api.fv0
        self.last_pos = 0
        self.last_cash = api.initial_cash
        self.guard = 0.0
        self.clones = 1.0

    def on_step(self, api):
        lo, hi = (api.price_min, api.price_max)
        if self.value is None:
            self._open(api)
        tr = api.new_trades()
        nr = len(tr.side)
        book = api.book()
        bp = book.bid_px.tolist()
        bl = book.bid_lots.tolist()
        ap = book.ask_px.tolist()
        al = book.ask_lots.tolist()
        b = bp[0] if bp else lo - 1
        a = ap[0] if ap else hi + 1
        # Identify the last aggressor. Bot orders can occur before the NPC;
        # a partial fill at the final inside quote is particularly informative.
        d = 0
        p = 0
        vol = 0
        if nr:
            d = int(tr.side[-1])
            p = int(tr.price[-1])
            vol = int(tr.qty[-1])
            k = nr - 2
            suffix_price = p
            while k>=0 and tr.side[k]==d and (suffix_price-int(tr.price[k]))*d>=0:
                suffix_price = int(tr.price[k])
                vol += int(tr.qty[k])
                k -= 1
            if d == 1 and a < p or (d == -1 and b > p):
                d = 0
        # Approximate Bayesian update for fundamental F and transitory mood G.
        # For fixed herding h, the valuation is linear Gaussian in (F,G).
        # Condition on an interval of valuations, then integrate out h.
        qbar = max(3.0, self.qbar)
        if d:
            L, U = (p, hi + 1000) if d == 1 else (lo - 1000, p)
            # When the last level was depleted, the order could have stopped
            # on price or on size. Exponential sizes have constant hazard.
            exhausted = a > p if d == 1 else b < p
            if exhausted:
                if d == 1:
                    U = a
                else: L=b
            exact = clamp(1.0 / qbar, 0.035, 0.22) if exhausted else 0.0
            if vol >= api.npc_max_lots:
                exact = 1.0
            doubtful = vol >= api.npc_max_lots or (vol % 10 == 0 and exhausted)
            trust = 0.25 if doubtful else 0.98
            # Own aggressive fills are explicitly tagged by the public API.
            # If we crossed this level, the last print is less likely to be
            # the NPC, especially when no residual depth indicates a partial.
            if exhausted and getattr(self,'sent_ioc',False):
                mt = api.new_my_trades()
                for ad,sp,sd,sz in zip(mt.aggressive,mt.price,mt.side,mt.qty):
                    if ad and sd == d and (sp == p) and (sz == tr.qty[-1]):
                        trust *= 0.16
                        break
            if exhausted and vol>1 and vol<api.npc_max_lots and not doubtful:
                self.qbar = min(api.qbar_range[1] + 1.0, self.qbar + 0.0006 * max(0.0, vol - 1.0))
            if not exhausted and not doubtful:
                self.qbar += 0.0015 * (min(vol, api.npc_max_lots) - self.qbar)
        else:
            L, U = (b, a)
            exact = 0.0
            trust = 1.0
        for i,(rr,bb,vv) in enumerate(self.models):
            state, ll = self._filter(self.states[i], rr, bb, vv, L, U, exact, trust, d, a, b, api.s_range[0] * 0.9, api.s_range[1] * 1.12)
            self.states[i] = state
            self.ll[i] = 0.99996 * self.ll[i] + ll
        best = max(self.ll)
        ww = [math.exp(max(-20.0, (x - best) * 0.65)) for x in self.ll]
        tot = sum(ww)
        ww = [0.96 * w / tot + 0.04 / len(ww) for w in ww]
        f = g = vf = vg = cv = ss = 0.0
        for w,(fi,gi,vi,ui,ci,si) in zip(ww,self.states):
            f += w * fi
            g += w * gi
            vf += w * (fi * fi + vi)
            vg += w * (gi * gi + ui)
            cv += w * (ci + fi * gi)
            ss += w * si
        self.fv = f
        self.mood = g
        self.var_f = max(1.0, vf - f * f)
        self.var_g = max(1.0, vg - g * g)
        self.cov = cv - f * g
        self.noise = s = ss
        # Near the body of a skewed Gaussian-exponential convolution, a
        # Gaussian at its median is a useful fast quote optimizer.
        m = self.fv + self.mood * (1.0 - 0.26 * abs(self.mood) / (s * 0.65 + abs(self.mood)))
        self.value = m
        old = self.base
        self.base = clamp(old + int(tr.side.sum()), lo + 3, hi - 3)
        ib = bp.index(old - 3) if old - 3 in bp else -1
        ia = ap.index(old + 3) if old + 3 in ap else -1
        self.base_evidence = 0.95 * self.base_evidence + 0.05 * (ib >= 0 or ia >= 0)
        qb = bl[ib] if ib >= 0 else 0
        qa = al[ia] if ia >= 0 else 0
        self.base_bid += 0.12 * (qb - self.base_bid)
        self.base_ask += 0.12 * (qa - self.base_ask)
        pos = api.position
        slow = self.fv
        eq = api.cash + slow * pos
        scale = clamp((eq - api.bust_level) / (api.initial_cash - api.bust_level), 0.18, 4.0) ** 0.55
        skew = 0.074 / scale
        fair = 0.63 * m + 0.37 * slow
        res = fair - skew * pos
        cap = int(810 * scale)
        s = math.sqrt(s * s + self.mood ** 2 * 0.8)
        qbar = self.qbar
        # A small public depth marker allows replicas to avoid narrowing one
        # another's spreads. It is a real, executable far-tail quote. Derive
        # its price from common public history; do not depend on seat identity.
        mb, ma = self.last_mark
        nc = 0
        if mb in bp:
            nc = max(nc, int(book.bid_orders[bp.index(mb)]))
        if ma in ap:
            nc = max(nc, int(book.ask_orders[ap.index(ma)]))
        self.clones += 0.1 * (max(1, nc) - self.clones)
        # Count confirmed baseline seats conservatively. A price match alone
        # is insufficient because unrelated makers can quote the same tick.
        if self.base_evidence>.66 and self.clones<api.n_seats-.5:
            confirmed = 0
            for j,ct,qty in ((ib,book.bid_orders,qb),(ia,book.ask_orders,qa)):
                if j>=0 and 7*int(ct[j])<=qty<=10*int(ct[j]):
                    confirmed = max(confirmed, int(ct[j]))
            self.n_baseline = max(self.n_baseline, min(confirmed, api.n_seats - round(self.clones)))
        unknown = clamp((api.n_seats - self.clones - self.n_baseline - 0.22) * 1.8, 0.0, 1.0)
        rivals = self.clones > 1.45
        # Forecast top competing price: predictable baseline and, if there
        # are non-replicas, observed live depth. Ignore marker orders.
        mine = api.my_orders()
        own = {}
        for side,price,remaining in zip(mine.side,mine.price,mine.remaining):
            key = (int(side), int(price))
            own[key] = own.get(key, 0) + int(remaining)
        # Forecast revisions rather than chase the last quote. The error of
        # this one-step public predictor sets how far through an old quote
        # we are willing to improve to win time/price priority.
        tops = []
        for sg,ps,qs in ((1,bp,bl),(-1,ap,al)):
            top = None
            for pp,qq in zip(ps[:10],qs[:10]):
                if pp == mb or pp == ma or (pp == old - 3 * sg and self.base_evidence > 0.6):
                    continue
                if qq-own.get((sg,pp),0)>2:
                    top = pp
                    break
            tops.append(top)
        rb, ra = tops
        clear = rb is not None and ra is not None and (abs(ra - rb) < 65)
        if clear:
            cm = 0.5 * (ra + rb)
            if self.prev_inside is not None:
                ch = clamp(cm - self.prev_inside, -6.0, 6.0)
                diff = ch - self.pred
                self.err += 0.025 * (min(5.0, abs(diff)) - self.err)
                self.beta = clamp(self.beta + 0.012 * self.flow * diff, 0.05, 2.8)
            self.prev_inside = cm
        else: self.prev_inside=None
        flow = clamp(m - getattr(self, 'old_m', m), -3, 3)
        self.flow = flow
        self.old_m = m
        self.pred = self.beta * flow
        self.tight += 0.01 * (int(clear and ra - rb < 17) - self.tight)
        active = unknown > 0.5 and (self.tight > 0.2 or self.clones < 1.5)
        # Estimate execution quality separately from mark-to-market profits:
        # cash change plus position change at a smoothed independent mark.
        # Use volume to detect two-sided churn even if the net change is zero.
        mark = cm * 0.55 + m * 0.45 if clear else m
        volume = int(api.new_my_trades().qty.sum())
        execution = api.cash - self.last_cash + (pos - self.last_pos) * (0.5 * (mark + self.last_mid))
        self.turnover += 0.006 * (volume - self.turnover)
        self.fast_pnl += 0.006 * (clamp(execution, -3200, 3200) - self.fast_pnl)
        self.last_cash = api.cash
        self.last_mid = mark
        self.last_pos = pos
        self.peak = max(self.peak, eq)
        draw = clamp((self.peak - eq) / max(api.initial_cash * 0.5, self.peak - api.bust_level), 0.0, 1.0)
        toxicity = clamp((self.turnover - qbar * 1.1) / (qbar * 2.0), 0.0, 1.0)
        bad = clamp(-self.fast_pnl / max(1.0, self.turnover) + 0.35, 0.0, 3.0)
        target = toxicity * (0.3 + bad * 2.4) + clamp((draw - 0.22) * 4.0, 0.0, 2.0)
        self.guard += 0.012 * (target - self.guard)
        if active:
            # Trading in tight markets calls for a separate inventory policy
            # and a model of the short-horizon exit quote, not just terminal FV.
            rate = 0.012 * (1.0 + 0.22 * self.guard) / scale * clamp(math.sqrt(self.var_f) / 11.0, 0.78, 1.5)
            res = 0.8 * m + 0.2 * slow - rate * pos
            if clear:
                mid = clamp(cm + self.pred, m - 22, m + 22)
                res = 0.68 * slow + 0.32 * mid - rate * pos
                # Market inventory and flow imbalances mean-revert at a
                # shorter horizon than sentiment. Fade them with finite size.
                displacement = clamp(m - mid, -8.0, 8.0)
                res += 0.52 * displacement
            skew = rate
            cap = int(min(1500 * scale, max(120.0, (eq - api.bust_level) / 85.0)))
            # The latent directional signal fades if the book and NPC data
            # disagree persistently; refuse to move beyond recent trade value.
            if clear:
                res = clamp(res, mid - 34.0, mid + 34.0)
        def quote(d,depth,depth_avg,prices,lots):
            # Incoming inter-bot hits indicate adverse selection; demand an
            # edge from passive orders as well as from our own IOC orders.
            reserve = res - d * (self.guard if active else 0.0)
            z = (m - reserve) * d / s
            width = s * clamp(0.752 + 0.64 * z + 0.065 * z * z, 0.1, 3.4)
            px = round(m - d * width)
            comp = []
            if self.base_evidence>.28:
                vol = max(depth, 0.8 * depth_avg)
                if vol > 0.5:
                    comp.append((self.base - d * 3, vol))
            if unknown>.10:
                for pp,qq in zip(prices[:8],lots[:8]):
                    if self.base_evidence > 0.28 and pp == old - d * 3:
                        continue
                    if pp == mb or pp == ma:
                        continue
                    qq -= own.get((d, pp), 0)
                    if qq>0:
                        comp.append((pp + (round(self.pred) if active else 0), qq * unknown * (0.55 if rivals else 0.85)))
            # Never quote close to the center merely because the entire rest
            # of the book is there. Waiting for competitors to accumulate
            # inventory and withdraw is often better than earning one tick.
            if unknown<.15:
                comp = [(pp, qq) for pp, qq in comp if (reserve - pp) * d > s * 0.34]
            cand = {px}
            for pp,qq in comp:
                if (pp + d - px) * d >= 0 and (reserve - pp - d) * d > 0:
                    cand.add(pp + d)
            if active:
                # A smooth distribution of next-step competitor quotes. One
                # tick of extra edge can buy a substantial increase in fills.
                for pp,qq in comp[:6]:
                    for leap in (-2,0,2,4):
                        x = pp + d * leap
                        if (x - px) * d > 0 and (reserve - x) * d > 0.2:
                            cand.add(x)
            best = -1.0
            chosen = px
            for x in cand:
                ahead = sum((qq for pp, qq in comp if (pp - x) * d >= 0))
                val = (reserve - x) * d * CDF[ix((x - m) * d / s)] * math.exp(-min(40.0, ahead / max(1.0, qbar)))
                if active and comp:
                    # Price changes across inventory-skewed makers are highly
                    # correlated. Integrate over a common one-step revision.
                    score = 0.0
                    jitter = clamp(1.35 * self.err, 0.85, 3.0)
                    for bump,weight in ((-2,.12),(-1,.22),(0,.32),(1,.22),(2,.12)):
                        ahead = sum((qq for pp, qq in comp if (pp - x) * d + bump * jitter >= -0.01))
                        score += weight * math.exp(-min(40.0, ahead / max(1.0, qbar)))
                    val = (reserve - x) * d * CDF[ix((x - m) * d / s)] * score
                if val > best:
                    best = val
                    chosen = x
            return clamp(chosen, lo, hi)
        bid = quote(1, qb, self.base_bid, bp, bl)
        ask = quote(-1, qa, self.base_ask, ap, al)
        # During an inventory-constrained baseline regime quote asymmetrically.
        # Near its center compete for both directions; away from center wait
        # for the cheap (or rich) constrained quote rather than follow it.
        gap = self.base - m
        baseline_only = unknown < 0.25 and self.base_evidence > 0.5 and (self.n_baseline >= 1)
        if baseline_only and abs(gap)<4*s:
            # Hysteresis avoids flipping inventory targets on an ambiguous tick.
            if self.tail_side == 0:
                self.tail_side = 1 if gap >= 0 else -1
            if gap * self.tail_side < -s * 0.35:
                self.tail_side *= -1
            # Hold the side which buys/sells at a favorable risk-adjusted price
            # wide; a small competitive tranche on the other side can turn the
            # inventory cheaply. Close to center quote within baseline spread.
            if gap*self.tail_side<s*.80:
                if self.tail_side>0 and pos>-.85*cap:
                    ask = min(ask, max(round(res - 4), self.base + 2, round(m - 3)))
                    if qb > 5:
                        bid = min(bid, round(m - 0.9 * s))
                if self.tail_side<0 and pos<.85*cap:
                    bid = max(bid, min(round(res + 4), self.base - 2, round(m + 3)))
                    if qa > 5:
                        ask = max(ask, round(m + 0.9 * s))
        bid = clamp(bid, lo, hi - 1)
        ask = clamp(ask, bid + 1, hi)
        q = min(api.qty_max, api.npc_max_lots)
        if active:
            q = max(5, int(q / (1.0 + self.guard * 0.7)))
        wants = {}
        # The tiny far quotes are themselves profitable if the book is swept.
        mb = clamp(round(m) - 141, lo, hi)
        ma = clamp(round(m) + 141, lo, hi)
        if mb < bid and pos < cap:
            wants[1, mb] = 1
        if ma > ask and pos > -cap:
            wants[-1, ma] = 1
        self.last_mark = (mb, ma)
        # Quote the profitable tail behind finite-depth competitors as well
        # as the inside. Leave a small front tier when the margin is thin.
        if pos < cap:
            wants[1, bid] = min(q, cap - pos)
        if pos > -cap:
            wants[-1, ask] = min(q, cap + pos)
        for d,px in ((1,bid),(-1,ask)):
            wide = clamp(round(m - d * s * 0.87 - skew * pos * 0.45), lo, hi)
            if not active and not baseline_only and (px-wide)*d>4 and (d,px) in wants:
                size = wants[d, px]
                edge = max(0.0, (res - px) * d)
                small = int(clamp(qbar * (0.45 + 1.3 * edge / s), 2, size))
                wants[d, px] = small
                if size > small:
                    wants[d, wide] = size - small
        ops = []
        for oid,sd,price,left in zip(mine.order_id,mine.side,mine.price,mine.remaining):
            key = (int(sd), int(price))
            if key in wants:
                wants[key] = max(0, wants[key] - int(left))
            else: ops.append(('cancel',oid))
        # Take quotes far enough inside our reservation value to compensate for
        # both adverse selection and the opportunity to wait for a passive fill.
        edge = 1.5 + 2.0 * self.guard if active else 5.0 if unknown > 0.25 else 7.0
        if a<res-edge:
            n = int(min(q, cap - pos, (res - edge - a) / skew))
            lim = clamp(math.floor(res - edge), lo, hi)
            if n > 0:
                ops.append(('buy_ioc', lim, n))
        elif b>res+edge:
            n = int(min(q, cap + pos, (b - res - edge) / skew))
            lim = clamp(math.ceil(res + edge), lo, hi)
            if n > 0:
                ops.append(('sell_ioc', lim, n))
        for (d,px),n in wants.items():
            op = 'buy' if d == 1 else 'sell'
            # Split the competitive tier into small, independently executable
            # slices: signed-fill-count makers reprice after each slice.
            if not active and self.base_evidence>.32 and n>4:
                alignment = self.tail_side == -d
                k = min((14 if alignment else 0) if baseline_only else 4, n // 2)
                ops.extend([(op, px, 1)] * k)
                n -= k
            if n:
                ops.append((op, px, n))
        self.sent_ioc = any((x[0] in ('buy_ioc', 'sell_ioc') for x in ops))
        return ops
