"""Market maker on the NPC flow. A censored-flow filter tracks mu, the NPCs' consensus valuation (= FV plus the day's mood); a
long average of mu takes the stationary mood out, and the quotes lean back from mu by a capped
share of that mood premium, so the inventory ends up short the mood and earns its reversion.
The inventory cap is the FV risk of a holding period, and the quote size follows the cushion.
"""

import math

import numpy as np

_SQ2 = math.sqrt(2.0)


def _phi(x):
    """Standard normal CDF."""
    if x > 6.0:
        return 1.0
    if x < -6.0:
        return 0.0
    return 0.5 * (1.0 + math.erf(x / _SQ2))


_INV_SQ2PI = 0.3989422804014327


def _pdf(x):
    """Standard normal density."""
    if x > 8.0 or x < -8.0:
        return 0.0
    return _INV_SQ2PI * math.exp(-0.5 * x * x)


class Bot:
    ETA = 0.45  # filter gain: ticks of mu per standard unit of the censored residual
    ZCAP = 3.0  # cap on that residual, in scatters
    LOTS = 22  # lots per quote
    DELTA = 0.26  # half spread, in units of the valuation scatter
    MIN_EDGE = 0.14  # never quote closer to mu than this, in units of the scatter
    TAKE = 0.60  # cross only this far inside mu, in units of the scatter
    SKEW = 0.60  # quote skew at a full inventory, in units of the scatter
    RISK = 0.18  # share of the distance to the bust line put at a one-sigma FV move
    SIG = 0.9  # assumed FV step sigma (true range 0.5 - 1.0)
    TAU = 1200.0  # steps of smoothing that take the mood out of mu
    TILT = 0.60  # share of the mood premium the quote centre leans against
    TCAP = 20.0  # most ticks the lean can be worth
    TSD = 1.30  # cap on the lean, in standard deviations of the premium
    GMIN = 0.30  # least of the base size, with the cushion nearly gone
    GMAX = 1.40  # most of the base size, after a big win
    HOR = 3000.0  # steps of FV risk an inventory really runs before it turns over
    NLEV = 4  # price levels quoted per side (a ladder catches the NPCs' sweeps)
    GAP = 0.07  # spacing of the ladder levels, in units of the scatter
    EPOW = 1.5  # how strongly the quote size follows the edge it captures
    EMIN = 0.6  # least of the base size on a quote with a thin edge
    EMAX = 2.0  # most of the base size on a quote far behind the centre
    DECAY = 1.3  # size of each ladder level relative to the one in front of it

    def __init__(self, **args):
        self.mu = None
        self.fvh = None  # mu with the mood averaged out: the estimate of FV itself
        self.scatter = 40.0
        self.spread = 6.0  # smoothed bid-ask spread
        self.quiet = 0.12  # smoothed share of steps without a trade
        self.CUSH0 = 75000.0  # the cushion above the bust line at the open
        self.pvar = 100.0  # smoothed variance of the mood premium mu - fvh

    # -- the valuation filter -------------------------------------------------------

    def _observe(self, api):
        """Bound the NPC's valuation by how deep its sweep ran, and move mu by that.

        Every step bounds V: no order means bid <= V <= ask; a buy sweep that cleared a level
        means V is above the deepest fill and at most the price that stopped it. That censored
        observation of V ~ N(mu, scatter^2) moves mu by the inverse Mills ratio of the interval.
        """
        bb, ba = api.best_bid, api.best_ask
        tr = api.new_trades()
        side = tr.side
        n = side.size
        lo = hi = None  # bounds on the NPC's valuation V; None = unbounded on that side
        a_ex, b_ex = ba, bb
        if n:
            # The NPC acts last in a step, so the last rows of the step are its own sweep.
            last = int(side[-1])
            jumps = np.nonzero(side != last)[0]
            start = int(jumps[-1]) + 1 if jumps.size else 0
            seg = tr.price[start:]
            qty = int(tr.qty[start:].sum())
            if last > 0:
                top = int(seg.max())
                lo, a_ex = float(top), int(seg.min())  # it bought up to `top`, so V > top
                # The level that stopped it bounds V from above -- unless its size ran out,
                # which is what a part-eaten level (the best ask has not moved) or the lot
                # cap tells us.
                if ba is not None and ba > top and qty < 100:
                    hi = float(ba)
            else:
                bot = int(seg.min())
                hi, b_ex = float(bot), int(seg.max())
                if bb is not None and bb < bot and qty < 100:
                    lo = float(bb)
        else:
            lo = None if bb is None else float(bb)
            hi = None if ba is None else float(ba)

        mu, sc = self.mu, self.scatter
        if a_ex is not None and b_ex is not None:
            # Scatter from the frequency of steps the whole spread sits inside the valuation.
            self.spread += 0.01 * (max(1, a_ex - b_ex) - self.spread)
            self.quiet += 0.01 * ((1.0 if n == 0 else 0.0) - self.quiet)
            self.scatter = min(150.0, max(15.0, 0.8 * self.spread / max(self.quiet, 0.02)))
        if lo is not None or hi is not None:
            if lo is None:
                pa, ca = 0.0, 0.0
            else:
                x = (lo - mu) / sc
                pa, ca = _pdf(x), _phi(x)
            if hi is None:
                pb, cb = 0.0, 1.0
            else:
                x = (hi - mu) / sc
                pb, cb = _pdf(x), _phi(x)
            den = cb - ca
            if den > 1e-6:
                z = (pa - pb) / den
            else:  # the interval sits far in the tail: walk toward the nearer bound
                z = (lo - mu) / sc if lo is not None and lo > mu else (hi - mu) / sc
            self.mu = mu + self.ETA * max(-self.ZCAP, min(self.ZCAP, z))
        # Price = FV + b*m with m a stationary AR(1); smoothing mu leaves the FV part.
        self.fvh += (self.mu - self.fvh) / self.TAU
        d = self.mu - self.fvh
        self.pvar += (d * d - self.pvar) * 0.0005
        return bb, ba

    # -- the step -------------------------------------------------------------------

    def on_step(self, api):
        if self.mu is None:
            self.mu = self.fvh = float(api.fv0)
            self.lots = min(self.LOTS, api.qty_max)
            self.lo, self.hi = api.price_min + 1, api.price_max - 1
            return [api.buy(int(self.mu) - 10, self.lots), api.sell(int(self.mu) + 10, self.lots)]

        bb, ba = self._observe(api)
        mu, sc = self.mu, self.scatter
        q = int(api.position)

        # How much inventory the distance to the bust line can carry over the steps left.
        left = min(self.HOR, max(1, api.T - api.step))
        equity = api.cash + q * mu
        room = max(0.0, equity - api.bust_level) * self.RISK
        # Trade big only while the cushion is big: a thin cushion is what gamma = 3 punishes.
        grow = min(self.GMAX, max(self.GMIN, (equity - api.bust_level) / self.CUSH0))
        qmax = min(600.0, max(10.0, room / (self.SIG * math.sqrt(left) + 1.0)))

        # Cap the lean at one standard deviation of the premium itself, not a fixed 20 ticks.
        cap = max(8.0, min(40.0, self.TSD * math.sqrt(self.pvar)))
        prem = max(-cap, min(cap, mu - self.fvh))
        fair = mu - self.TILT * prem
        center = fair - sc * self.SKEW * max(-2.0, min(2.0, q / qmax))
        delta = max(1.0, self.DELTA * sc)
        edge = max(1.0, self.MIN_EDGE * sc)
        take = self.TAKE * sc

        ob = api.book(k=1, exclude_mine=True)
        ob_b = int(ob.bid_px[0]) if ob.bid_px.size else None
        ob_a = int(ob.ask_px[0]) if ob.ask_px.size else None

        # Bid: step inside the best bid when that is still cheap enough; cross only for `take`.
        pb = center - delta
        if ob_b is not None and ob_b + 1 > pb:
            pb = ob_b + 1.0
        pb = min(pb, center - edge)
        if ob_a is not None and pb >= ob_a:
            pb = center - take if ob_a <= center - take else ob_a - 1.0
        # Ask, mirrored.
        pa = center + delta
        if ob_a is not None and ob_a - 1 < pa:
            pa = ob_a - 1.0
        pa = max(pa, center + edge)
        if ob_b is not None and pa <= ob_b:
            pa = center + take if ob_b >= center + take else ob_b + 1.0

        ipb = max(self.lo, min(self.hi, int(math.floor(pb))))
        ipa = max(self.lo, min(self.hi, int(math.ceil(pa))))
        if ipa <= ipb:  # never let the two sides of my own quote touch
            ipa = ipb + 1

        # Size: fades out as the inventory runs into its cap.
        r = max(-1.0, min(1.0, q / qmax))
        lots = max(4.0, self.lots * grow)
        # A quote that ends up far from the centre earns more per lot, so it deserves more
        # lots: the book often leaves room well behind `delta`.
        eb = min(self.EMAX, max(self.EMIN, (max(0.0, center - ipb) / delta) ** self.EPOW))
        ea = min(self.EMAX, max(self.EMIN, (max(0.0, ipa - center) / delta) ** self.EPOW))
        bl = int(lots * eb * min(2.50, max(0.0, 1.0 - 1.50 * r)) * min(1.0, 2.0 * (1.0 - r)))
        sl = int(lots * ea * min(2.50, max(0.0, 1.0 + 1.50 * r)) * min(1.0, 2.0 * (1.0 + r)))

        # A ladder: deeper levels only fill when a sweep runs through them, at better prices.
        gap = max(1, int(round(self.GAP * sc)))
        qmx = int(api.qty_max)  # an order above this is rejected, so split into chunks
        want = {}
        f = 1.0
        for k in range(self.NLEV):
            b_k, a_k = int(bl * f), int(sl * f)
            pbk, pak = ipb - k * gap, ipa + k * gap
            if b_k > 0 and pbk >= self.lo:
                want[(1, pbk)] = b_k
            if a_k > 0 and pak <= self.hi:
                want[(-1, pak)] = a_k
            f *= self.DECAY

        ops = []
        have = {}
        mine = api.my_orders()
        for oid, s, p, left_qty in zip(mine.order_id, mine.side, mine.price, mine.remaining):
            key = (int(s), int(p))
            if key in want and have.get(key, 0) < want[key]:
                have[key] = have.get(key, 0) + int(left_qty)
            else:
                ops.append(api.cancel(int(oid)))
        for (s, p), want_qty in want.items():
            miss = want_qty - have.get((s, p), 0)
            # An order above qty_max is rejected outright, so send the lots in chunks.
            while miss > 0:
                n = miss if miss < qmx else qmx
                ops.append(api.buy(p, n) if s > 0 else api.sell(p, n))
                miss -= n
        return ops
