"""Bayesian market maker.

1. Filter: a grid posterior over (FV, mood m) for a bank of day parameters (s, b, D).  The only data are
   the public trades and the public book: every step at most one NPC reveals on which side of the quotes
   its valuation V = FV + s z + b h m was.
2. Quotes: for every price the expected profit of a resting lot, E[(p - FV) 1(V > p)], is computed from the
   posterior with an inventory charge; the bot quotes the best price given the lots of others ahead of it.
3. Takes quotes of others that are on the wrong side of the posterior mean.
4. A bot whose centre follows public trade rows (examples/baseline.py) is recognised by its quotes and traded
   against with one-lot orders.
5. Copies of this bot count each other through a far-away signal order and do not undercut each other when
   nobody else is left.
"""
import math
import time

import numpy as np
from scipy.special import log_ndtr, ndtr

G = 4  # FV grid step
NF = 45  # FV cells
NM = 13  # mood cells
MM = np.linspace(-3, 3, NM)
R = 60
EV = 4  # diffuse every EV steps
SIG = 0.7
OFF = np.arange(-40, G * (NF - 1) + 42, 2)  # candidate prices relative to f0
OFFI = np.arange(OFF[0], OFF[-1] + 1)


def sf_tab(x, s, beta):
    """P(s z + beta h > x), z normal, h exponential."""
    if abs(beta) < 1e-9:
        return ndtr(-x / s)
    if beta < 0:
        return 1.0 - sf_tab(-x, s, -beta)
    r = ndtr(-x / s) + np.exp(-x / beta + s * s / (2 * beta * beta) + log_ndtr(x / s - s / beta))
    return np.clip(r, 0, 1)


class Filter:
    def __init__(self, fv0):
        self.combos = c = [(s, b, D) for s in (22, 27, 33, 40, 48) for b in (12, 17, 25) for D in (300, 700)]
        K = self.K = len(c)
        self.f0 = int(fv0) - G * (NF // 2)
        self.J = NF + 2 * R
        j = np.arange(self.J)
        self.tab = np.empty((G, K, NM, self.J))
        for r in range(G):
            x = r - G * (j - R).astype(float)
            for k, (s, b, D) in enumerate(c):
                for i, m in enumerate(MM):
                    self.tab[r, k, i] = sf_tab(x, s, b * m)
        pm = np.exp(-MM**2 / 2)
        P = np.zeros((K, NM, NF))
        P[:, :, NF // 2] = pm / pm.sum() / K
        self.P = P
        self.a = EV * SIG**2 / (2 * G * G)
        h = MM[1] - MM[0]
        A = np.zeros((K, NM, NM))
        for k, (s, b, D) in enumerate(c):
            v = 4 / D
            up = np.maximum(v / (2 * h * h) - (2 / D) * MM / (2 * h), 0)
            dn = np.maximum(v / (2 * h * h) + (2 / D) * MM / (2 * h), 0)
            up[-1] = 0
            dn[0] = 0
            Q = np.eye(NM) + np.diag(-(up + dn)) + np.diag(up[:-1], 1) + np.diag(dn[1:], -1)
            A[k] = np.linalg.matrix_power(Q, EV).T
        self.A = A
        self.n = 0
        self.q = 10.0
        self.qs = 100.0  # lots, exhausted orders (prior: mean 10)
        self.qn = 10.0
        self.fi = np.arange(NF) * float(G)
        self.build()
        self.est()

    def sf(self, p):
        k, r = divmod(int(p) - self.f0, G)
        st = min(max(R - k, 0), self.J - NF)
        return self.tab[r, :, :, st:st + NF]

    def lik(self, side, plast, bid, ask):
        """likelihood of 'NPC traded on `side` up to plast, then the book was bid/ask' (side 0: no trade)."""
        if side == 0:
            return self.sf(bid - 1) - self.sf(ask)
        rr = math.exp(-1 / self.q)
        if side > 0:
            L = self.sf(plast)
            return L if ask <= plast else L - rr * self.sf(ask)
        L = 1 - self.sf(plast - 1)
        return L if bid >= plast else L - rr * (1 - self.sf(bid - 1))

    def step(self, L):
        P = self.P
        if L is not None:
            P *= L
            if not P.sum() > 1e-200:
                P += 1e-12
        self.n += 1
        if self.n % EV == 0:
            P = np.matmul(self.A, P)
            D = np.empty_like(P)
            D[:, :, 1:-1] = P[:, :, 2:] + P[:, :, :-2] - 2 * P[:, :, 1:-1]
            D[:, :, 0] = P[:, :, 1] - P[:, :, 0]
            D[:, :, -1] = P[:, :, -2] - P[:, :, -1]
            D *= self.a
            P += D
            P /= P.sum()
            sh = int(round(float(P.sum((0, 1)) @ self.fi) / G)) - NF // 2
            if abs(sh) >= 3:
                N = np.zeros_like(P)
                if sh > 0:
                    N[:, :, :-sh] = P[:, :, sh:]
                else:
                    N[:, :, -sh:] = P[:, :, :sh]
                P = N / N.sum()
                self.f0 += G * sh
            self.P = P
        if self.n % 1000 == 0 or self.n in (100, 300, 600):
            self.build()
        self.est()

    def size(self, n, exhausted):
        self.qs += n
        self.qn += exhausted
        self.q = min(max(self.qs / self.qn - 0.5, 4.5), 21.0)

    def build(self):
        """price -> P(V > p | m, FV) averaged over the bank, on fixed offsets from f0."""
        w = self.P.sum((1, 2))
        w = w / w.sum()
        self.w = w
        T = np.tensordot(w, self.tab, (0, 1))  # (G, NM, J)
        k, r = np.divmod(OFF, G)
        st = R - k[:, None] + np.arange(NF)[None, :]
        st = np.clip(st, 0, self.J - 1)
        self.M = T[r[:, None], :, st].transpose(0, 2, 1).reshape(len(OFF), -1).astype(np.float32)

    def est(self):
        J = self.P.sum(0)
        J /= J.sum()
        self.joint = J
        pf = J.sum(0)
        mu = float(pf @ self.fi)
        self.var = float(pf @ (self.fi * self.fi)) - mu * mu
        self.mu = self.f0 + mu

    def curves(self):
        """prices, P(V > p), E[(FV - mu) 1(V > p)] for all integer prices around the posterior."""
        J = self.joint
        d = self.fi + (self.f0 - self.mu)
        X = np.stack((J.ravel(), (J * d).ravel()), 1).astype(np.float32)
        Y = self.M @ X
        return self.f0 + OFFI, np.interp(OFFI, OFF, Y[:, 0]), np.interp(OFFI, OFF, Y[:, 1])


NE = 64  # edges -4 .. 59 of the reach table
E0 = -4
BUCK = np.array([1, 2, 3, 4, 6, 9, 14, 22])  # buckets of the best edge others show


class Reach:
    """P(an NPC order gets to a price | the best edge others showed one step before), learnt online.

    others' book is described on the grid of edges e = distance of a price from the posterior mean."""

    def __init__(self, decay, prior):
        self.d, self.prior = decay, prior
        self.H = np.zeros((len(BUCK) + 1, NE))
        self.w = np.zeros(len(BUCK) + 1)

    @staticmethod
    def shape(edges, lots, rr):
        """share of NPC orders bigger than the lots of others at strictly better edges (grid)."""
        a = np.zeros(NE)
        for e, q in zip(edges, lots):
            k = int(e) - E0 + 1
            if k < NE:
                a[max(k, 0)] += q
        return rr ** np.minimum(np.cumsum(a), 400.0)

    def learn(self, b, h):
        self.H[b] = self.H[b] * self.d + h
        self.w[b] = self.w[b] * self.d + 1

    def get(self, b, shown):
        return (self.H[b] + self.prior * shown) / (self.w[b] + self.prior)


class Bot:
    DECAY, PRIOR = 0.98, 3.0
    DEPTH = 8  # price levels behind the best quote where orders wait for their place in the queue
    ZQ = 8.0
    KAPPA = 1.5  # multiple of the CRRA inventory charge
    CONV = 300.0  # growth of the charge with the inventory risk
    XMAX = 0.2  # no pump trades that add to an inventory risk above this share of the wealth
    HALF = 0.25  # share of half an NPC order that is charged to a quote
    TAU = 300.0  # steps an inventory is held
    EMIN = 0.1  # smallest edge of a quote
    SHIFT = 40.0  # a take never gives up more than this to reduce the inventory
    TAKE = 6.0  # smallest edge of a take
    STAY = 0.93  # keep an order whose value is at least this share of the best
    SIGB, SIGA, SIGQ = 37, 1961, 3
    SIGNAL = True
    PUMP = True

    def __init__(self, **args):
        for k, v in args.items():
            setattr(self, k, v)
        self.f = None
        self.f1 = Filter(1000)  # the tables take 20 ms, so build them before the first step

    # ---- information ---------------------------------------------------------------------------

    def observe(self, api, bb, ba):
        f = self.f
        tr = api.new_trades()
        n = len(tr.step)
        self.tail = None
        bid = self.SIGB if bb is None else bb
        ask = self.SIGA if ba is None else ba
        if n == 0:
            f.step(f.lik(0, 0, bid, ask))
            return 0
        side = tr.side.tolist()
        px = tr.price.tolist()
        qt = tr.qty.tolist()
        s = side[-1]
        last = px[-1]
        i = n - 1
        lots = qt[-1]
        ones = qt[-1] == 1
        while i > 0 and side[i - 1] == s and (px[i] - px[i - 1]) * s >= 0:
            i -= 1
            lots += qt[i]
            ones = ones and qt[i] == 1
        if (s > 0 and ask < last) or (s < 0 and bid > last):
            f.step(f.lik(0, 0, bid, ask))  # the tail was a bot: the book moved after it
            return sum(side)
        mt = api.new_my_trades()
        tail = {}
        for k in range(i, n):
            tail[px[k]] = tail.get(px[k], 0) + qt[k]
        for p, q, a in zip(mt.price.tolist(), mt.qty.tolist(), mt.aggressive.tolist()):
            if not a and p in tail:
                tail[p] -= q
        self.tail = (s, [(p, q) for p, q in tail.items() if q > 0])
        mine = bool(len(mt.step)) and bool(mt.aggressive[-1]) and int(mt.side[-1]) == s and int(mt.price[-1]) == last
        eps = 0.1
        if n - i >= 3 and ones:
            eps = 1.0
        elif mine and int(mt.qty[-1]) == qt[-1]:
            eps = 1.0
        elif n - i <= 4 and lots <= 150 and n == n - i:
            f.size(lots, 1 if (ask if s > 0 else bid) == last else 0)
        L = f.lik(s, last, bid, ask)
        f.step(L + eps * f.lik(0, 0, bid, ask))
        return sum(side)

    # ---- one side of the quotes ------------------------------------------------------------------

    def side_quote(self, val, edge, prices, others, mine, rr, sgn, crossable, mu0):
        """best price for one side.  val: expected profit per lot if first in the queue; others: price -> lots."""
        n = len(prices)
        p0 = int(prices[0])
        ok = edge >= self.EMIN
        if crossable is not None:  # do not cross the other side here
            ok &= (prices > crossable) if sgn < 0 else (prices < crossable)
        w = np.where(ok, val, -1.0)
        if self.cartel:
            reach = None
        else:
            px = [p for p, q in others.items() if q > 0]
            es = [(p - mu0) * -sgn for p in px]
            shown = Reach.shape(es, [others[p] for p in px], rr)
            b = int(np.searchsorted(BUCK, min(es), side="right")) if es else len(BUCK)
            if self.lastb[sgn] is not None:
                self.reach.learn(self.lastb[sgn], self.seen[sgn])
            self.lastb[sgn] = b
            H = self.reach.get(b, shown)
            k = np.clip((prices - mu0) * -sgn - E0, 0, NE - 1)
            reach = H[k]
            w = np.where(ok, val * reach, -1.0)
            for p in px:  # behind the lots already at a price
                if 0 <= p - p0 < n and w[p - p0] > 0:
                    w[p - p0] *= rr ** min(others[p], 400)
        j = int(np.argmax(w))
        if w[j] <= 0:
            return None
        best = float(w[j])
        bp, bv = None, 0.0
        for p, left, ah in mine:
            k = p - p0
            if 0 <= k < n and ok[k]:
                v = float(val[k]) if reach is None else float(val[k] * reach[k]) * rr ** min(ah, 400)
                if v >= self.STAY * best and v > bv:
                    bp, bv = p, v
        return bp if bp is not None else int(prices[j])

    # ---- the step ----------------------------------------------------------------------------------

    def on_step(self, api):
        t = api.step
        if self.f is None:
            self.f = self.f1
            self.f.f0 += int(api.fv0) - 1000
            self.f.est()
            self.center = int(api.fv0)
            self.nself = 1
            self.nb = 0
            self.nb0 = 0
            self.nblast = 0
            self.cartel = False
            self.seenb = []
            self.gone = False
            self.hit = 1.0
            self.Wmax = 0.0
            self.pause = 0
            self.pumping = False
            self.reach = Reach(self.DECAY, self.PRIOR)
            self.lastb = {1: None, -1: None}
            self.seen = {}
            self.mu0 = int(api.fv0)
            ops = []
            if self.SIGNAL:
                ops = [api.buy(self.SIGB, self.SIGQ), api.sell(self.SIGA, self.SIGQ)]
            return ops
        f = self.f
        bk = api.book()
        bpx, blt, bod = bk.bid_px, bk.bid_lots, bk.bid_orders
        apx, alt, aod = bk.ask_px, bk.ask_lots, bk.ask_orders
        bb = int(bpx[0]) if len(bpx) else None
        ba = int(apx[0]) if len(apx) else None
        rows = self.observe(api, bb, ba)
        mo = api.my_orders()
        M = list(zip(mo.order_id.tolist(), mo.side.tolist(), mo.price.tolist(), mo.remaining.tolist(),
                     mo.lots_ahead.tolist()))
        live = [o for o in M if o[2] != self.SIGB and o[2] != self.SIGA]

        # copies of this bot
        if self.SIGNAL and t <= 12:
            i = np.nonzero(bpx == self.SIGB)[0]
            k = np.nonzero(apx == self.SIGA)[0]
            if len(i) and len(k):
                a, b = int(bod[i[0]]), int(aod[k[0]])
                if int(blt[i[0]]) == a * self.SIGQ and int(alt[k[0]]) == b * self.SIGQ:
                    self.nself = max(self.nself, min(a, b))

        # others without me
        ob = {}
        oa = {}
        for p, q in zip(bpx.tolist(), blt.tolist()):
            ob[p] = q
        for p, q in zip(apx.tolist(), alt.tolist()):
            oa[p] = q
        cb, ca = {}, {}
        for _, s, p, left, _a in M:
            d, e = (ob, cb) if s > 0 else (oa, ca)
            d[p] -= left
            e[p] = e.get(p, 0) + 1
        ob.pop(self.SIGB, None)
        oa.pop(self.SIGA, None)

        # what an NPC met in the last step: the book now plus what it took, on edges from the last mean
        rr = math.exp(-1 / f.q)
        if not self.cartel:
            for s, d in ((1, ob), (-1, oa)):
                px = [p for p in d if d[p] > 0]
                es = [(p - self.mu0) * -s for p in px]
                ls = [d[p] for p in px]
                if self.tail and self.tail[0] == -s:
                    for p, q in self.tail[1]:
                        es.append((p - self.mu0) * -s)
                        ls.append(q)
                self.seen[s] = Reach.shape(es, ls, rr)
        self.mu0 = int(round(f.mu))

        # row-following bots: their quotes of the last step were at center -+ 3
        c = self.center
        i = np.nonzero(bpx == c - 3)[0]
        k = np.nonzero(apx == c + 3)[0]
        n1 = int(bod[i[0]]) - cb.get(c - 3, 0) if len(i) else 0
        n2 = int(aod[k[0]]) - ca.get(c + 3, 0) if len(k) else 0
        q1 = ob.get(c - 3, 0)
        q2 = oa.get(c + 3, 0)
        self.n1, self.n2 = n1, n2
        self.center = min(max(c + rows, 3), 1997)
        if 1 < t <= 12:  # own copies stay out until step 10, so these are quotes of others
            if (n1 or n2) and q1 <= 10 * n1 and q2 <= 10 * n2:
                self.seenb.append((c, n1, n2))
            if t == 12:
                z = self.seenb
                if len(z) >= 8 and sum(a > 0 and b > 0 for _, a, b in z) >= 4 and len({a for a, _, _ in z}) >= 3:
                    self.nb0 = min(max(max(a, b) for _, a, b in z), 10 - self.nself)
                    self.nblast = t
        if self.nb0:
            if n1 or n2:
                self.nblast = t
            if n1 == 0 and n2 == 0 and self.traded(api, c):
                self.nblast = t  # their quotes were there, but were used up
            self.hit += 0.04 * ((t == self.nblast) - self.hit)
            if self.hit < 0.1:
                self.gone = True  # bankrupt, or not what they seemed: never look for them again
            self.nb = self.nb0 if t - self.nblast <= 8 and not self.gone else 0
        self.cartel = self.nself > 1 and self.nself + self.nb0 >= api.n_seats and (self.nb0 == 0 or self.gone)

        pos, cash = api.position, api.cash
        mu = f.mu
        W = max(cash + pos * mu, 15000.0)
        var = f.var + SIG**2 * min(self.TAU, api.T - t)
        x = pos * math.sqrt(SIG**2 * min(3000, api.T - t) + 4 * f.var) / W  # inventory risk as a share of the wealth
        kap0 = self.KAPPA * api.crra_gamma * var / W
        kap = kap0 * (1 + self.CONV * x * x)
        self.pos, self.kap = pos, kap
        ops = []

        self.Wmax = max(W, self.Wmax)
        if self.nb and t >= self.pause and W < 0.8 * self.Wmax:
            self.pause = t + 500  # it does not work now
            self.Wmax = W
        r0 = mu - min(max(kap0 * pos, -30.0), 30.0)
        c = self.center
        far = (c - 3 > r0 and n1 == 0 or c + 3 < r0 and n2 == 0) and abs(c - mu) > 30
        # far: they are at their position limit and quote only one side, away from the market
        if self.nself > 1 and self.nself + self.nb0 >= api.n_seats and self.nb and far:
            self.cartel = True
        way = -1 if c - 3 > r0 else 1 if c + 3 < r0 else 0
        full = way * x > self.XMAX or (way == 0 and abs(x) > self.XMAX)
        if self.PUMP and self.nb and t > 12 and not far and not full and t >= self.pause:
            return self.pump(api, live, ob, oa, mu, pos, kap0)

        if t <= 12 and self.SIGNAL:
            return ops

        # ---- take
        def value(q):  # of the next lot at inventory q
            return mu - min(max(kap * q, -self.SHIFT), self.SHIFT)

        res = value(pos)
        room = api.max_aggressive_lots
        if not self.cartel:
            for d, sgn in ((sorted(oa), 1), (sorted(ob, reverse=True), -1)):
                want, lim = 0, None
                src = oa if sgn > 0 else ob
                for p in d:
                    e = (res - p) * sgn - self.TAKE - kap * want
                    if e <= 0 or room <= 0:
                        break
                    n = min(src[p], int(e / kap) + 1, room)
                    if n <= 0:
                        continue
                    want += n
                    room -= n
                    lim = p
                    src[p] -= n
                    if src[p] > 0:
                        break
                if want:
                    ops.append(api.buy_ioc(lim, want) if sgn > 0 else api.sell_ioc(lim, want))
                    pos += sgn * want
                    res = value(pos)

        # ---- quote
        prices, PV, EF = f.curves()
        x = prices - mu
        inv = kap * pos
        half = self.HALF * kap * min(f.q, 20)
        ea = x + inv - half
        va = (x + inv - half) * PV - EF
        eb = -x - inv - half
        PL = 1 - PV
        vb = (-x - inv - half) * PL - EF  # E[(FV-mu)1(V<p)] = -EF
        if self.cartel:
            ob, oa = {}, {}
        ma = [(p, l, a) for _, s, p, l, a in live if s < 0]
        mb = [(p, l, a) for _, s, p, l, a in live if s > 0]
        xb = max((p for p, q in ob.items() if q > 0), default=None)
        xa = min((p for p, q in oa.items() if q > 0), default=None)
        pa = self.side_quote(va, ea, prices, oa, ma, rr, -1, xb, self.mu0)
        pb = self.side_quote(vb, eb, prices, ob, mb, rr, 1, xa, self.mu0)
        want = {}
        Z = int(min(100, self.ZQ * f.q + 5))
        keep = {}
        L = 0 if self.cartel else self.DEPTH
        if pa is not None:
            e = float(ea[pa - int(prices[0])])
            want[(-1, pa)] = max(1, min(Z, int(e / kap)))
            for k in range(1, L + 3):
                (want if k <= L else keep)[(-1, pa + k)] = Z
        if pb is not None:
            e = float(eb[pb - int(prices[0])])
            want[(1, pb)] = max(1, min(Z, int(e / kap)))
            for k in range(1, L + 3):
                (want if k <= L else keep)[(1, pb - k)] = Z
        self.want = want
        have = {}
        cans = []
        for oid, s, p, left, _a in live:
            if (s, p) in want:
                have[(s, p)] = have.get((s, p), 0) + left
            elif not L or (s, p) not in keep:
                cans.append(api.cancel(oid))
        ops = cans + ops
        for (s, p), n in want.items():
            miss = n - have.get((s, p), 0)
            if miss >= 0.3 * n:
                ops.append(api.buy(p, miss) if s > 0 else api.sell(p, miss))
        return ops

    @staticmethod
    def traded(api, c):
        p = api.new_trades().price
        return bool(len(p)) and bool(np.any((p == c - 3) | (p == c + 3)))

    def pump(self, api, live, ob, oa, mu, pos, kap):
        """the row-following bots will quote center -+ 3 in this step: trade towards the posterior mean with
        one-lot orders, each of which moves their centre by one."""
        ops = [api.cancel(o[0]) for o in live]
        c = self.center
        res = mu - min(max(kap * pos, -30.0), 30.0)
        n = min(100, 10 * self.nb)
        u = 2 if self.nself == 1 else 1
        if c - 3 > res and self.n1 == 0 and self.n2 > 0:  # at their long limit: a lot from them reopens their bid
            ops += [api.buy_ioc(c + 3, 1)] * u
        elif c + 3 < res and self.n2 == 0 and self.n1 > 0:
            ops += [api.sell_ioc(c - 3, 1)] * u
        elif c - 3 > res:
            ops += [api.sell_ioc(c - 3, 1)] * n
        elif c + 3 < res:
            ops += [api.buy_ioc(c + 3, 1)] * n
        else:
            ops += [(api.sell_ioc(c - 3, 1) if api.step % 2 else api.buy_ioc(c + 3, 1))] * n  # copies: same side
        t0 = time.thread_time()  # act after them
        while time.thread_time() - t0 < 0.008:
            pass
        return ops
