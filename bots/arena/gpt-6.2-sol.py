"""Estimate settlement value from censored order flow and a mean-reverting sentiment model.
Quote for customer flow on both sides, improving rival quotes only at a useful edge.
Manage inventory through reservation prices, order sizing and selective IOC trades.
"""
from math import ceil, erfc, exp, floor, log, sqrt

INV_SQRT2 = 0.7071067811865476
INV_SQRT2PI = 0.3989422804014327


class Bot:
    NOISE = 43.0
    FV_VAR = 0.53
    MOOD_SD = 17.0
    REVERSION = 0.0045
    MIN_EDGE = 0.45
    MAX_QUOTE = 80
    RISK = 0.023

    MIX = ((0.263560, 0.521756), (1.413403, 0.398667),
           (3.596426, 0.075942), (7.085810, 0.003612), (12.640801, 0.0000234))
    SIZE_DECAY = 0.085
    BOOK_CENSOR = 0.88
    CONTAMINATION = 0.004

    SCALES = tuple((sigma, noise, mood, rate)
                   for noise in (23., 32., 45.)
                   for sigma, mood, rate in ((.73, 13., .006), (.73, 20., .0048),
                                             (.66, 26., .0033), (.84, 18., .008)))
    TEMPERATURE = 0.65
    FORGET = 0.00008

    def __init__(self, **args):
        self.fair = None
        self.states = None
        self.p = self.bias = 0.
        self.noise_hat = self.NOISE
        self.weights = [1/len(self.SCALES)]*len(self.SCALES)

    TOX_DECAY = .016
    TOX_BASE = .65
    TOX_LOTS = 5.0
    TOX_PRICE = 0.9
    TOX_AGE = .0
    TOX_RESERVE = 0.85
    TOX_BACKOFF = 0.
    TOX_UNWIND = 0.8

    def _measure_pickoffs(self, api, trades, first_npc):
        """Only count passive fills compatible with pre-customer public trades.

        The terminal monotone sweep may also include a rival. Treating it
        all as customer flow excludes ambiguous fills from this signal.
        """
        marks = self.pickoff_rate
        marks[1] *= 1.-self.TOX_DECAY
        marks[-1] *= 1.-self.TOX_DECAY
        if not first_npc:
            return
        fills = api.new_my_trades()
        if not len(fills.qty):
            return
        customer = {}
        for i in range(first_npc, len(trades.qty)):
            key = -int(trades.side[i]), int(trades.price[i])
            customer[key] = customer.get(key,0)+int(trades.qty[i])
        # Subtract even customer trades that might not be ours, giving
        # a lower bound on our passive rival volume at each price.
        hit = {1:0., -1:0.}
        for side, price, lots, aggressive in zip(fills.side,fills.price,fills.qty,fills.aggressive):
            if aggressive:
                continue
            side, price, lots = int(side), int(price), int(lots)
            key = side,price
            npc = min(lots,customer.get(key,0))
            customer[key] = customer.get(key,0)-npc
            estimated_loss = max(0.,min(8., side*(price-self.fair)))
            hit[side] += (lots-npc)*(1.+self.TOX_AGE*estimated_loss)
        for side in (1,-1):
            marks[side] += self.TOX_DECAY*min(120.,hit[side])

    def _interval(self, api, bid, ask):
        """Translate the public tape into a valuation interval and an optional soft bound."""
        tr = api.new_trades()
        if len(tr.side):
            side, px = int(tr.side[-1]), int(tr.price[-1])
            after = ask if side > 0 else bid
            # An NPC sweep must leave no better quote on the side it hit.
            if after is None or side*(after-px) >= 0:
                total = int(tr.qty[-1])
                if after is not None and after != px:
                    prev = px
                    for i in range(len(tr.side)-2, -1, -1):
                        price = int(tr.price[i])
                        if tr.side[i] != side or side*(prev-price) < 0:
                            break
                        total += int(tr.qty[i])
                        prev = price
                j = len(tr.side)-1
                while j > 0 and tr.side[j-1] == side and side*(int(tr.price[j])-int(tr.price[j-1])) >= 0:
                    j -= 1
                self._measure_pickoffs(api,tr,j)
                weight = self.BOOK_CENSOR if total < api.npc_max_lots else 0.0
                if side > 0:
                    return px, None, after, weight, side
                return None, px, after, weight, side
        self._measure_pickoffs(api,tr,len(tr.side))
        return bid, ask, None, 0.0, 0

    def _update(self, low, high, soft, weight, side, scale, state):
        sigma, noise, mood_sd, reversion = scale
        fair, bias, p, c, r = state
        rho = 1.-reversion
        x, b = fair, bias*rho
        p, c = p+sigma*sigma, c*rho
        r = r*rho*rho + mood_sd*mood_sd*(1-rho*rho)
        if low is None and high is None:
            return (x,b,p,c,r), 1.0
        if soft == (low if side > 0 else high):
            weight = 0.0
        lower_bound = -1e20 if low is None else low
        upper_bound = 1e20 if high is None else high
        noise2 = noise*noise
        norm = self.CONTAMINATION
        ex = eb = vx = cb = vb = 0.0
        for h, prior in self.MIX:
            mean = x+h*b
            s = sqrt(p+2*h*c+h*h*r+noise2)
            l = max(-9.0, min(9.0, (lower_bound-mean)/s))
            u = max(-9.0, min(9.0, (upper_bound-mean)/s))
            cl, cu = erfc(-l*INV_SQRT2)*0.5, erfc(-u*INV_SQRT2)*0.5
            dl, du = exp(-l*l*0.5)*INV_SQRT2PI, exp(-u*u*0.5)*INV_SQRT2PI
            prob = cu-cl
            mean_z = dl-du
            second_z = l*dl-u*du
            if weight and soft is not None:
                t = max(-9.0, min(9.0, (soft-mean)/s))
                ct = erfc(-t*INV_SQRT2)*0.5
                dt = exp(-t*t*0.5)*INV_SQRT2PI
                if side > 0:
                    prob -= weight*(cu-ct)
                    mean_z -= weight*(dt-du)
                    second_z -= weight*(t*dt-u*du)
                else:
                    prob -= weight*(ct-cl)
                    mean_z -= weight*(dl-dt)
                    second_z -= weight*(l*dl-t*dt)
            a, d = (p+h*c)/s, (c+h*r)/s
            norm += prior*prob
            ex += prior*a*mean_z
            eb += prior*d*mean_z
            vx += prior*a*a*second_z
            cb += prior*a*d*second_z
            vb += prior*d*d*second_z
        dx, db = ex/norm, eb/norm
        p, r = max(0.01,p+vx/norm-dx*dx), max(0.001,r+vb/norm-db*db)
        c = c+cb/norm-dx*db
        cmax = 0.999*sqrt(p*r)
        return (x+dx,b+db,p,max(-cmax,min(cmax,c)),r), norm

    BANK_FRACTION = 0.65
    ADAPT_POLICY = .5
    DEFENSE = 2.0
    MIN_MARKET_RISK = 0.

    def _observe(self, api, bid, ask):
        if self.states is None:
            self.states = [(self.fair,0.,0.,0.,mood*mood) for _,_,mood,_ in self.SCALES]
            self.reference = self.fair, 0., 0., 0., self.MOOD_SD**2
        interval = self._interval(api,bid,ask)
        likelihood = []
        for j, scale in enumerate(self.SCALES):
            st, pr = self._update(*interval,scale,self.states[j])
            self.states[j] = st
            likelihood.append(pr)
        updated = [w*exp(self.TEMPERATURE*log(v)) for w,v in zip(self.weights,likelihood)]
        norm = sum(updated)
        self.weights = weights = [(1-self.FORGET)*w/norm+self.FORGET/len(updated) for w in updated]
        self.fair = sum(w*s[0] for w,s in zip(weights,self.states))
        self.bias = sum(w*s[1] for w,s in zip(weights,self.states))
        self.p = sum(w*(s[2]+(s[0]-self.fair)**2) for w,s in zip(weights,self.states))
        self.noise_hat = sum(w*scale[1] for w,scale in zip(weights,self.SCALES))
        self.reference, _ = self._update(*interval, (.728, 43., 17., .0045), self.reference)
        fair0, mood0, p0, _, _ = self.reference
        w = self.BANK_FRACTION
        self.p = w*self.p+(1.-w)*p0+w*(1.-w)*(self.fair-fair0)**2
        self.fair = w*self.fair+(1.-w)*fair0
        self.bias = w*self.bias+(1.-w)*mood0

    EDGE = -0.6
    EARLY = 1.6
    QUOTE_BETA = 0.15
    WEIGHT = 0.45
    DRAW = 0.55
    MOM = 0.0
    TAKE_BETA = 0.0
    EDGE_BETA = 1.6
    MAX_TILT = 70
    SHOCK = 0.25
    MIN_LOTS = 15
    TIGHT_LOTS = 45
    WIDE_LOTS = 100
    RISK = 0.023
    TAKE_EDGE = 5.9
    TAKE_SKEW = 0.85
    MIN_PASSIVE = -7.0
    MIN_TAKE = 2
    TIE = 1
    VOL_PAD = 0.075
    QUIET = 0.0
    PORTFOLIO_RISK = 0.0
    SAFE_ENTRY = 1.07
    RISK_WINDOW = 0.2
    MAX_LOSING = 360.0
    MIN_LOSING = 110.0
    UNWIND = 17.0
    SKEW_BRAKE = 0.6
    MID_WEIGHT = 0.6
    CANDIDATE = 0.
    END_RISK = 0.
    ES = 0.25
    RISK_VOL = 0.0
    DELEVER = 6.0
    FINISH = 2.0
    QUOTE_CE = 0.
    CAP_CE = 0.0
    VAR_SKEW = 0.
    TAU = .03
    JOIN_EDGE = 0.
    LADDER = ((0, 30), (1, 65), (4, 85))
    BASE_GAP = 0.
    FRONT_VOL = 2.0
    MODE = 0
    BEHIND = 0.0
    BACK_MARGIN = 2.5
    BACK_RISK = 0.17
    BACK_STOP = 0.22
    BACK_POS = 210.0
    BACK_BIAS = 0.0
    BACK_FILLED = 10.0
    BACK_HIGH = 0.0
    TAKE_RISK = 0.
    ACTIVE_WEIGHT = 0.7
    ACTIVE_RELIEF = 4.2
    ACTIVE_SIZE = 45.0
    ACTIVE_CAP = 150.0
    ACTIVE_SKEW = 1.6
    ACTIVE_MIN = 8.
    ACTIVE_MOOD = 0.
    QUEUE_SCALE = 15.
    QUEUE_BLUR = 0.17
    QUEUE_WINDOW = 4
    QUEUE_OPP = 0.75
    QUEUE_BIAS = .0
    QUEUE_RES = 0.25
    QUEUE_GAIN = 1.8
    QUEUE_PRICE = 0.26
    QUEUE_RISK = .0
    QUEUE_WIDE = .0
    QUEUE_RET = 0.24
    JUMP_EDGE = 3.8
    JUMP_EST = 3.0
    JUMP_TWICE = 0
    JUMP_MOTION = 3.0
    JUMP_KEEP = 1.4
    JUMP_SIZE = 0.
    JUMP_RELIEF = 1.4
    RESTORE = False
    KEEP_FRACTION = .5

    def on_step(self, api):
        if self.fair is None:
            self.fair = float(api.fv0)
            self.previous = self.fair
            self.shock = 0.0
            self.peak = api.initial_cash
            self.trend = 0.0
            self.pickoff_rate = {1:0., -1:0.}
        else:
            self._observe(api, api.best_bid, api.best_ask)
        move = self.fair-self.previous
        self.previous = self.fair
        self.shock = 0.984*self.shock+0.016*move*move
        self.trend = .95*self.trend+.05*move

        mine = api.my_orders()
        order_rows = list(zip(map(int, mine.order_id), map(int, mine.side), map(int, mine.price),
                              map(int, mine.remaining), map(int, mine.lots_ahead)))
        own = {}
        for _, side, px, qty, ahead in order_rows:
            key = side, px
            if key in own:
                q, a = own[key]
                own[key] = q+qty, min(a, ahead)
            else:
                own[key] = qty, ahead
        book = api.book()
        best = {}
        ladders = {}
        for side, prices, sizes in ((api.BUY, book.bid_px, book.bid_lots),
                                    (api.SELL, book.ask_px, book.ask_lots)):
            ladder = ladders[side] = []
            for pp, qq in zip(prices[:9], sizes[:9]):
                px, qty = int(pp), int(qq)
                others = qty-own.get((side, px), (0, 0))[0]
                if others > 0:
                    ladder.append((px, others))
                    if side not in best:
                        best[side] = px, others
            if side not in best:
                for pp, qq in zip(prices[9:], sizes[9:]):
                    px, qty = int(pp), int(qq)
                    others = qty-own.get((side, px),(0,0))[0]
                    if others > 0:
                        best[side] = px, others
                        ladder.append((px,others))
                        break

        pos = int(api.position)
        if self.JUMP_MOTION:
            prev = getattr(self,'last_rival',best)
            motion = getattr(self,'side_motion', {1:.10,-1:.10})
            for side in (api.BUY,api.SELL):
                if side in best and side in prev:
                    hit = side*(best[side][0]-prev[side][0]) > 0
                    motion[side] += .028*(hit-motion[side])
            self.last_rival, self.side_motion = best, motion
        wealth = api.cash+pos*self.fair
        margin = max(0.0, wealth-api.bust_level-17000)
        sd = sqrt(self.p)
        cap = min(2000, int(margin/(84+1.6*sd)))
        # The sizing mark is conservative when the book and our model
        # disagree in the unfavorable direction. Do not pull the fair
        # value estimate toward prices that include inventory pressure.
        safety = wealth
        if len(best)==2:
            mid = .5*(best[1][0]+best[-1][0])
            safety -= self.MID_WEIGHT*max(0., -pos*max(-20., min(20., mid-self.fair)))
        self.guard_mark = getattr(self, 'guard_mark', api.initial_cash)
        self.guard_mark += .018*(safety-self.guard_mark)
        safety = .65*safety+.35*self.guard_mark
        safety -= self.ES*sd*abs(pos)
        stress = max(0., min(1., (self.SAFE_ENTRY-safety/api.initial_cash)/self.RISK_WINDOW))
        risk_cap = int(self.MIN_LOSING+(self.MAX_LOSING-self.MIN_LOSING)*(1.-stress))
        if stress:
            cap = int((1.-stress)*cap+stress*min(cap,risk_cap))
        if self.CAP_CE:
            cap = min(cap,int(max(25., self.CAP_CE*max(0., safety-api.bust_level)/(max(8.,sd)*10.))))
        wealth_scale = api.initial_cash/max(api.initial_cash*0.42, wealth)
        self.peak = max(self.peak, wealth)
        self.lowpass_wealth = getattr(self, 'lowpass_wealth', api.initial_cash)
        self.lowpass_wealth += (wealth-self.lowpass_wealth)*.003
        survival = max(0., 1.-self.lowpass_wealth/api.initial_cash)
        defense = 1.+self.DEFENSE*min(3., 5.*survival)
        draw = min(1.5, max(0., 1-wealth/self.peak)*4)
        rival_spread = best.get(api.SELL,(0,))[0]-best.get(api.BUY,(0,))[0] if len(best)==2 else 99
        tightness = max(0., 1.-rival_spread/10)
        mid_age = min(1., (api.T-api.step)/450.)
        intensity = 1. + self.DRAW*draw + self.SHOCK*sqrt(self.shock)
        initial_decay = 1.+(self.EARLY-1.)*max(0., 1.-api.step/1600.)
        wealth_scale = wealth_scale*(1-self.WEIGHT)+self.WEIGHT
        risk = ((self.RISK+self.MIN_MARKET_RISK*tightness)*wealth_scale*initial_decay*intensity
                *(1+self.PORTFOLIO_RISK*sd*sd/100)*(.3+.7*mid_age))
        risk *= defense*(1.+self.SKEW_BRAKE*stress)
        risk *= max(.55, min(2.25, (sd/12.)**self.RISK_VOL))
        risk += self.VAR_SKEW*max(0., .8-safety/api.initial_cash)
        if self.FINISH:
            close = max(0.,1.-(api.T-api.step)/900.)
            risk += self.FINISH*close*sd*sd/max(40_000.,safety)
        if self.END_RISK:
            risk += self.END_RISK*min(1.,max(0., (sd-7)/10.))*(1.-mid_age)
        cushion = max(1, cap*0.55)
        u = abs(pos)/cushion
        skew = risk*pos*(1+max(0, u-1)**2)
        edge = self.EDGE+self.VOL_PAD*sd+self.QUIET*sqrt(self.shock)
        skew = max(-self.MAX_TILT,min(self.MAX_TILT,skew))
        center = self.fair+self.QUOTE_BETA*self.bias + self.MOM*self.trend-skew
        take_fair = self.fair+self.TAKE_BETA*self.bias+self.MOM*self.trend
        edge += self.EDGE_BETA*tightness
        tick = api.tick
        spread = 0.68*((1-self.ADAPT_POLICY)*self.NOISE+self.ADAPT_POLICY*self.noise_hat)
        flow_center = self.fair+self.bias
        edges = {}
        for direction in (api.BUY,api.SELL):
            depth = 0.
            frontier = best.get(direction,(None,))[0]
            if frontier is None:
                continue
            # Quote levels with genuine displayed size are more robust than
            # leaning on a single small top-of-book order.
            edges[direction] = frontier
            for price, amount in ladders[direction][:5]:
                depth += min(35., amount)
                if depth >= self.ACTIVE_MIN:
                    edges[direction] = price
                    break
        consensus = .5*(edges[api.BUY]+edges[api.SELL]) if len(edges)==2 else take_fair
        selected = {}
        take = None
        for side in (api.BUY, api.SELL):
            other, rival_qty = best.get(side, (None, 0))
            opp, opp_qty = best.get(-side, (None, 0))
            pressure = max(0.,min(3.,self.pickoff_rate[side]-self.TOX_BASE))
            pressure *= 1.-.65*max(0.,min(1.,-side*pos/100.))
            room = cap-side*pos
            if room <= 0:
                continue
            if opp is not None:
                gross = side*(take_fair-opp)
                agree = side*(consensus-take_fair)
                reprice = self.ACTIVE_WEIGHT * max(-4., min(7., agree))
                reprice += self.ACTIVE_MOOD*max(-1.5,min(3.,side*self.bias/8.))
                adjusted = gross-side*skew*self.TAKE_SKEW+reprice
                if -side*pos > 0:
                    adjusted += self.TOX_UNWIND*max(0.,min(2.,self.pickoff_rate[-side]-self.TOX_BASE))
                reducible = -side*pos
                relief = stress*self.UNWIND*max(0., min(1., (reducible-0.55*cap)/max(35.,.22*cap)))
                if self.DELEVER and reducible > cap:
                    pressure = min(1., (reducible-cap)/max(50.,.4*cap))
                    relief += self.DELEVER*pressure
                favorable = max(0.,min(1.,reducible/125.))
                specific = self.ACTIVE_RELIEF*favorable
                gross_floor = self.MIN_TAKE-relief-.25*specific
                take_edge = self.TAKE_EDGE-relief-specific+self.TAKE_RISK*max(0., sd-12.)
                take_edge += self.ACTIVE_SKEW*stress*max(0.,1.+side*pos/125.)
                if gross >= gross_floor and adjusted >= take_edge:
                    qty = int((adjusted-take_edge+2)/max(0.01,risk))
                    if relief and gross < self.MIN_TAKE:
                        qty = min(qty, max(0, int(reducible-cap*.50)))
                    ceiling = self.ACTIVE_SIZE
                    if self.ACTIVE_CAP:
                        ceiling = min(ceiling, max(0., self.ACTIVE_CAP-side*pos))
                    take = (side, opp, min(qty, room, opp_qty, int(ceiling), api.qty_max, api.max_aggressive_lots))
            side_edge = edge+self.TOX_PRICE*pressure
            furthest = floor(center-side_edge) if side == api.BUY else ceil(center+side_edge)
            flat_limit = floor(self.fair-self.MIN_PASSIVE) if side == api.BUY else ceil(self.fair+self.MIN_PASSIVE)
            furthest = side*min(side*flat_limit, side*furthest)
            ideal = 0.65*center+0.35*flow_center-side*spread
            px = floor(ideal) if side == api.BUY else ceil(ideal)
            if other is not None and side*(other-px) >= 0:
                quantity_ahead = own.get((side, other), (0, rival_qty))[1]
                # Keep an existing front-of-queue quote when one tick of improvement buys little.
                if self.TIE and quantity_ahead <= 2 and (side, other) in own:
                    px = other
                elif self.JOIN_EDGE and side*(furthest-other) <= tick and quantity_ahead <= self.JOIN_EDGE:
                    px = other
                elif self.TIE > 1 and side*(furthest-other) < tick and quantity_ahead <= 10:
                    px = other
                else:
                    px = other+side*tick
            px = side*min(side*px, side*furthest)
            if opp is not None:
                px = side*min(side*px, side*opp-tick)
            if not api.price_min <= px <= api.price_max:
                continue
            # Compare joining a small queue with moving one tick in front.
            # Rival quotes are not guaranteed to survive until the NPC arrives.
            if other is not None and abs(px-other) <= self.QUEUE_WINDOW:
                depth = ladders[side]
                best_score = -1.e30
                current_px = px
                tradeoff = self.QUEUE_OPP + self.QUEUE_RISK*stress
                candidate_hi = min(side*furthest, side*other+tick)
                if opp is not None:
                    candidate_hi = min(candidate_hi, side*opp-tick)
                for key_px in range(candidate_hi, candidate_hi-self.QUEUE_WINDOW-1, -tick):
                    pp = side*key_px
                    if not api.price_min <= pp <= api.price_max:
                        continue
                    ahead = 0.
                    existing = own.get((side,pp))
                    for level, lots in depth:
                        delta = side*(level-pp)
                        if delta < 0:
                            break
                        if delta == 0 and existing is not None:
                            ahead += existing[1]
                        else:
                            ahead += lots*(1. if delta==0 else 1.15)
                    participation = self.QUEUE_BLUR+(1.-self.QUEUE_BLUR)*exp(-ahead/self.QUEUE_SCALE)
                    concession = side*(center-pp)
                    utility = concession + tradeoff + self.QUEUE_BIAS*max(-5.,min(5.,side*self.bias))
                    # Waiting has an inventory carry cost that is larger on
                    # the inventory-reducing side of the book.
                    utility += self.QUEUE_GAIN*max(-1., min(1., -side*pos/155.))
                    if existing is not None and existing[0] >= 5 and existing[1] <= 2:
                        lead = side*(pp-other)
                        if lead == 0:
                            # Queue head at the observed best price still
                            # participates after some one-tick improvements.
                            participation *= 1.-.13*self.KEEP_FRACTION
                        elif lead == -1:
                            participation += self.KEEP_FRACTION*(.39-participation)
                        elif lead == 1 and concession >= 2. and pressure < 1.:
                            # Remaining ahead of the first rival queue is
                            # better than reposting alongside that rival.
                            utility += self.KEEP_FRACTION*.70
                    value = participation*utility - self.QUEUE_PRICE*abs(pp-current_px)
                    if existing is not None and existing[1] <= 2:
                        value += self.QUEUE_RET
                    if value > best_score:
                        best_score, px = value, pp
            jumped = False
            if other is not None and opp is not None and side*(other-px) <= tick:
                improve = other+side*2*tick
                ceiling = min(side*furthest, side*opp-tick)
                held = side*pos
                cushion = self.JUMP_RELIEF*max(0.,min(1.,-held/125.))
                bias = max(-3.,min(3.,side*self.bias*.12))
                step_edge = self.TOX_PRICE*pressure+self.JUMP_EDGE + .13*max(0.,sd-11.) + .022*max(0,held)+3.0*stress
                if self.JUMP_MOTION:
                    step_edge += self.JUMP_MOTION*(.24-self.side_motion[side])
                if (side*improve <= ceiling and side*(center-improve) >= step_edge-cushion
                        and side*(self.fair-improve)+bias >= self.JUMP_EST-.55*cushion
                        and (own.get((side, px), (0, 100))[1] > 1
                             or side*(center-improve) >= step_edge+self.JUMP_KEEP-cushion)):
                    if self.JUMP_TWICE and side*improve+tick <= ceiling and side*(center-improve)>step_edge+3.2:
                        improve += side*tick
                    px = improve
                    jumped = True
            gross = side*(self.fair-px)
            qty = min(self.WIDE_LOTS, int(self.TIGHT_LOTS+max(0,gross-3)*2.9))
            if self.QUOTE_CE:
                qty = int(qty*max(.40,1.-self.QUOTE_CE*min(.9,max(-.30,side*pos/230.))*(1.+stress)))
            if side*pos < 0:
                qty = min(self.WIDE_LOTS, qty+int(-side*pos*0.20))
            qty = max(self.MIN_LOTS, min(qty, int((side*(center-px)+1.2)/max(0.01, risk))))
            # Front quote competes for small market orders. Deeper orders offer
            # reserve liquidity only at increasingly favorable prices.
            anchor = center - side*(edge+self.BASE_GAP)
            for j,(gap, depth_lots) in enumerate(self.LADDER):
                if j==0:
                    pxj = px
                    lots = max(1,min(qty,int(depth_lots+self.FRONT_VOL*max(0.,side*(center-px)-2.)
                                           -self.JUMP_SIZE*jumped-self.TOX_LOTS*pressure)))
                else:
                    target = anchor-side*gap if self.MODE else px-side*gap
                    pxj = floor(target) if side==api.BUY else ceil(target)
                    pxj = side*min(side*pxj,side*previous-tick)
                    if self.BEHIND and other is not None:
                        pxj = side*min(side*pxj,side*other-self.BEHIND)
                        pxj = int(pxj)
                    # A deeper quote is supplemental, not a license to
                    # double down on an already one-sided book.
                    increasing = max(0.,side*pos)
                    threshold = (self.BACK_MARGIN+self.BACK_RISK*max(0.,sd-10.)
                                 +self.BACK_BIAS*max(0., -side*self.bias))
                    threshold += increasing*.012+self.QUEUE_RES*tightness+self.TOX_RESERVE*pressure
                    if stress+self.TOX_BACKOFF*pressure > self.BACK_STOP or increasing > self.BACK_POS:
                        break
                    if side*(self.fair-pxj) < threshold:
                        target = self.fair-side*threshold
                        pxj = floor(target) if side==api.BUY else ceil(target)
                        pxj = side*min(side*pxj,side*previous-tick)
                    lots = int(depth_lots*max(.35,1.-increasing/max(1.,self.BACK_POS))*(1-.55*stress))
                    if self.BACK_FILLED and other is not None and side*(other-pxj)>self.BACK_FILLED:
                        break
                    if self.BACK_HIGH and wealth < api.initial_cash*self.BACK_HIGH and side*pos>=0:
                        break
                if not api.price_min <= pxj <= api.price_max or room <= 0:
                    break
                lots = min(lots,room,api.qty_max)
                selected[side,pxj] = lots
                previous = pxj
                room -= lots

        if take is not None:
            selected = {key: qty for key,qty in selected.items() if key[0] != take[0]}
        ops = []
        for oid, side, px, qty, _ in order_rows:
            key = side,px
            need = selected.get(key,0)
            if not need:
                ops.append(api.cancel(oid))
            else:
                if qty > need:
                    ops.append(api.amend(oid, need))
                selected[key] = max(0, need-qty)
        if take is not None:
            side, px, qty = take
            if qty > 0:
                ops.append(api.buy_ioc(px, qty) if side == api.BUY else api.sell_ioc(px, qty))
        for (side, px), qty in selected.items():
            if qty > 0:
                ops.append(api.buy(px, qty) if side == api.BUY else api.sell(px, qty))
        return ops
