"""Market maker with a Bayesian filter: a grid posterior over the true value, the NPC mood and the day's noise scales.
The reservation price is the mid of the others' book plus its next move, predicted by a regression fitted online, pulled
towards fair value - aversion x position; the pull grows with the gap. An immediate order takes what is beyond the price;
a ladder of quotes rests early for a good queue place, with a margin that grows with the day's volatility of the mid.
Orders shrink when wealth is low, a curve in wealth caps the position; near the close the price goes over to fair value."""
import math

import numpy as np
from scipy.special import ndtr

DX = 2          # grid step of the true value
HALF = 26       # grid half width in cells
# largest position (lots) by wealth: small after losses, no longer growing when rich
CAP_W = (25e3, 50e3, 70e3, 85e3, 95e3, 105e3, 115e3, 125e3, 145e3, 160e3, 180e3, 200e3, 220e3)
CAP_LOTS = (0, 80, 170, 255, 376, 517, 593, 631, 665, 713, 771, 818, 840)


class Bot:
    def __init__(self, a0=0.014, a1=1.6, av=0.0, aw=1.0, m0=0.0, m1=0.9, q0=1.0, dq=1.0, size=1.0, aref=0.0165, alien=0.1,
                 wfloor=20000.0, sig=0.8, dur=450.0, loss=1.0, kap=0.08, wl=0.13, wd=0.2, kred=1.0, wide=14, nx=4, sx=20, qs=0.0, ws=0.56, wi=0.35, wi2=0.29, l1=47, l2=47, l3=47, nd=13, qe=0.83, ioc=60, zlo=0.4, zhi=2.0, cum=0, shq=1.0, xm=2, qa=0.0, fut=0.0, wi3=0.0, rl=50.0, rh=3, rg=1, rs=1.0, kg=10.0, kmax=1.0, ge=2.0, mv=0.0, eh=300.0, eg=4.0, ec=1.0, ep=2.0, kv=0.0, qv=0.7, vb=5.0, wm=0.1):
        self.qv, self.vb, self.v30, self.mids, self.q0 = qv, vb, vb * vb, [], q0    # margin of the quotes: effect of the volatility of the mid over 30 steps, its usual level
        self.eh, self.eg, self.ec, self.ep, self.kv = eh, eg, ec, ep, kv   # settlement: horizon in steps, risk aversion, extra position room, steepness
        self.kg, self.kmax, self.ge, self.mv = kg, kmax, ge, mv
        self.rl, self.rh, self.rg, self.rs = rl, int(rh), int(rg), rs   # online fit of the next move of the mid: weight of the start values (steps), horizon, gap to fair value as a feature, scale
        self.wt0 = np.array([wl, wd, ws, wi, wi2, wi3, 0.0, 0.0, -wm])
        self.wt = self.wt0.copy()
        self.xx, self.xy, self.past = np.diag(max(rl, 1.0) * np.array([0.25, 0.1, 1.0, 0.3, 0.3, 0.3, 0.5, 30.0, 1.0])), np.zeros(9), []
        self.wi3 = wi3
        self.xm, self.qa, self.fut = int(xm), qa, fut
        self.wi2, self.qe = wi2, qe
        self.zlo, self.zhi, self.cum, self.shq = zlo, zhi, cum, shq
        self.ws, self.wi, self.flow = ws, wi, 0     # market reference: weights of the last trade's side and of the imbalance of lots at the best prices
        self.qs = qs                                # exponent of the quote size in the day's mean NPC order size
        self.kap, self.wl, self.wd, self.kred, self.wide = kap, wl, wd, kred, wide   # pull to the own value; weights of last price and of news in the market reference
        self.last, self.fair, self.var = None, 1000.0, 1.0
        self.a0, self.a1, self.av, self.aw = a0, a1, av, aw     # inventory aversion: level, growth over the day, effect of the variance, of wealth
        self.takes = ((m0, ioc),) if ioc > 0 else ((m0, 70), (m1, 30))   # margin and lots of the immediate orders
        self.layers = tuple((i * dq, (l1, l2)[i] if i < 2 else l3) for i in range(int(nd) + 2))   # margin and lots of the quotes; the deep ones wait for a good place in the queue
        self.size, self.aref = size, aref           # scale of the quotes; aversion above which all orders shrink
        self.alien = alien                          # chance that the last trade was another bot's
        self.wfloor = wfloor                        # least wealth used in the risk formula
        self.loss = loss                            # scale of the position cap CAP_LOTS
        self.sig = sig                              # volatility of the true value per step
        s = np.array([22.0, 29.0, 37.0, 46.0])
        b = np.array([12.0, 17.5, 25.5])
        m = np.linspace(-2.8, 2.8, 9)
        nx = 2 * HALF + 1
        self.xi = DX * np.arange(-HALF, HALF + 1)
        # P(V - FV > d) for integer d, by quadrature over the herding factor
        h, wh = np.polynomial.laguerre.laggauss(40)
        self.dmax = 260
        d = np.arange(-self.dmax, self.dmax + 1)
        shift = (b[:, None] * m[None, :])[..., None] * h                      # b, m, h
        g = np.empty((len(s), len(b), len(m), len(d)))
        for i, si in enumerate(s):
            g[i] = np.tensordot(ndtr((shift[..., None] - d) / si), wh, axes=([2], [0]))
        self.g = np.clip(g, 1e-9, 1.0)
        # prior
        pm = np.exp(-0.5 * m * m)
        pm /= pm.sum()
        w = np.zeros((len(s), len(b), len(m), nx))
        w[..., HALF] = pm / (len(s) * len(b))
        self.w = w
        # mood transition (discrete Ornstein-Uhlenbeck with a normal stationary law)
        dm = m[1] - m[0]
        up = 2.0 / dur / dm ** 2
        tr = np.zeros((9, 9))
        for i in range(9):
            for j in (i - 1, i + 1):
                if 0 <= j < 9:
                    tr[j, i] = up * min(1.0, pm[j] / pm[i]) * 1.3
            tr[i, i] = 1.0 - tr[:, i].sum()
        self.tr = tr
        self.pd = sig * sig / (2 * DX * DX)
        self.c = 1000
        self.q_lots, self.q_n = 40.0, 4.0

    # ---- filter ----
    def up(self, p):
        """P(V > p) for every state."""
        k = int(p) - self.c
        lo = self.dmax + k
        lo = min(max(lo, DX * HALF), 2 * self.dmax - DX * HALF)
        i0 = lo + DX * HALF
        stop = lo - DX * HALF - 1
        return self.g[..., i0:(stop if stop >= 0 else None):-DX]

    def observe(self, api, bb, ba):
        w = self.w
        no_order = 1.0
        if ba is not None:
            no_order = no_order - self.up(ba)
        if bb is not None:
            no_order = no_order - (1.0 - self.up(bb))
        tr = api.new_trades()
        self.flow = 0
        n = len(tr.step)
        lik = None
        if n:
            side = tr.side.tolist()
            side_all = side[-1]
            price = tr.price.tolist()
            qty = tr.qty.tolist()
            mine = api.new_my_trades()
            own = [(int(p), int(q), int(s)) for p, q, s, a in zip(mine.price, mine.qty, mine.side, mine.aggressive) if a]
            for i in range(n):          # drop my own aggressive trades
                k = (price[i], qty[i], side[i])
                if k in own:
                    own.remove(k)
                    side[i] = 0
            self.last = price[-1]
            self.flow = side_all
            if side[-1] != 0:
                sd, last, lots, i = side[-1], price[-1], qty[-1], n - 2
                while i >= 0 and side[i] == sd and (price[i] - price[i + 1]) * sd <= 0:
                    lots += qty[i]
                    i -= 1
                lots = min(lots, 100)
                qb = self.q_lots / self.q_n
                r = math.exp(1.0 / qb) - 1.0
                nxt = ba if sd > 0 else bb
                gone = nxt is None or (nxt - last) * sd > 0
                a = self.up(last) if sd > 0 else 1.0 - self.up(last)
                lik = r * a
                if gone:
                    lik = lik + a
                    if nxt is not None:
                        lik = lik - (self.up(nxt) if sd > 0 else 1.0 - self.up(nxt))
                # the last order may be another bot's: then the NPC did not order
                other = self.alien * math.exp(-lots / 25.0) / 25.0 * math.exp(lots / qb)
                pn, po = float((w * lik).sum()), other * float((w * no_order).sum())
                own_p = pn / (pn + po + 1e-12)
                lik = lik + other * no_order
                f = 0.9998
                self.q_lots = self.q_lots * f + own_p * lots
                self.q_n = self.q_n * f + own_p * (r * float((w * a).sum()) / max(pn, 1e-9))
                self.q_lots = min(max(self.q_lots, 4.5 * self.q_n), 22 * self.q_n)
                self.alien += 0.002 * (1.0 - own_p - self.alien) + 0.0005 * (len(set(side[:i + 1])) > 0)
                self.alien = min(max(self.alien, 0.02), 1.0)
            else:
                self.alien += 0.002 * (0.02 - self.alien)
        if lik is None:
            lik = no_order
        w = w * np.maximum(lik, 1e-6)
        # dynamics
        w = np.matmul(self.tr, w)
        pd = self.pd
        y = w * (1 - 2 * pd)
        y[..., 1:] += pd * w[..., :-1]
        y[..., :-1] += pd * w[..., 1:]
        y /= y.sum()
        px = y.sum(axis=(0, 1, 2))
        mean = float(px @ self.xi)
        self.var = float(px @ (self.xi - mean) ** 2)
        if abs(mean) > 5:
            k = int(round(mean / DX))
            z = np.zeros_like(y)
            if k > 0:
                z[..., :-k] = y[..., k:]
            else:
                z[..., -k:] = y[..., :k]
            y = z / z.sum()
            self.c += k * DX
            mean -= k * DX
        self.w = y
        self.fair = self.c + mean

    def learn(self, t, m, x):
        """Regression of the move of the mid over the next rh steps on the book features, from the day so far."""
        past = self.past
        while past and past[0][0] <= t - self.rh:
            t0, m0, x0 = past.pop(0)
            if t0 == t - self.rh:
                self.xx += np.outer(x0, x0)
                self.xy += x0 * (m - m0 - float(self.wt0 @ x0))
        past.append((t, m, x))
        if t % 25 == 0:
            self.wt = self.wt0 + np.linalg.solve(self.xx, self.xy)

    def on_step(self, api):
        t = api.step
        before = self.fair
        bb, ba = api.best_bid, api.best_ask
        if t == 1:
            self.fair, self.var = 1000.0, 1.0
        else:
            self.observe(api, bb, ba)
        fair, pos = self.fair, api.position
        mid = fair if bb is None or ba is None else 0.5 * (bb + ba)
        wealth = max(api.cash + min(pos * fair, pos * mid), self.wfloor)
        cap = self.loss * float(np.interp(wealth, CAP_W, CAP_LOTS))      # largest position, in lots
        self.mids.append(mid)
        if t > 60:
            self.v30 += 0.0007 * (min((mid - self.mids[-31]) ** 2, 400.0) - self.v30)
        A = self.a0 * (1.0 + self.a1 * t / api.T) * (1.0 + self.av * (self.var / 140.0 - 1.0)) * (1e5 / wealth) ** self.aw
        qb = self.q_lots / self.q_n
        if self.fut:                                # wealth to come backs the risk of today
            A = self.a0 * 1.8 * 1e5 / (wealth + self.fut * 1e5 * (qb / 10.0) ** self.qa * (1.0 - t / api.T))
        else:
            A *= (10.0 / qb) ** self.qa
        left = api.T - t
        end = 1.0 / (1.0 + (left / self.eh) ** self.ep) if self.eh else 0.0     # near the close only the true value counts
        if end > 0.01:
            A = (1.0 - end) * A + end * self.eg * (self.var + self.sig ** 2 * left) / wealth
            cap *= 1.0 + self.ec * end
        f = min(1.0, self.aref / A)                 # smaller orders when a fill moves the reservation price a lot
        goal = fair - A * pos                       # price at which the position would be right in the long run
        ref = fair                                  # where the market will trade next
        if bb is not None and ba is not None and ba - bb <= self.wide:
            last = mid if self.last is None else min(max(self.last, bb - 1), ba + 1)
            book = api.book(6)
            if self.xm:
                other = api.book(6, exclude_mine=True)
                if len(other.bid_px) and len(other.ask_px):
                    book = other
                    if self.xm == 2:
                        bb, ba = int(book.bid_px[0]), int(book.ask_px[0])
            m1 = 0.5 * (bb + ba)
            x, y = bb - book.bid_px, book.ask_px - ba
            feat = [last - m1 if self.xm == 2 else last - mid, fair - before, float(self.flow)]
            for lo, hi in ((0, 0), (1, 2), (3, 5)):
                nb, na = int(book.bid_lots[(x >= lo) & (x <= hi)].sum()), int(book.ask_lots[(y >= lo) & (y <= hi)].sum())
                feat.append((nb - na) / (nb + na + 1.0))
                if lo == 0:
                    lg = math.log((nb + 1.0) / (na + 1.0)) / 3.0
            feat += [lg, 0.1 * min(max(fair - m1, -20.0), 20.0)] if self.rg else [lg, 0.0]
            feat.append(0.2 * min(max(mid - self.mids[-21], -20.0), 20.0) if t > 60 else 0.0)
            feat = np.array(feat)
            if self.rl:
                self.learn(t, m1, feat)
            ref = m1 + self.rs * float(self.wt @ feat)
        kap = self.kap
        if self.kg:                                 # a market far from the own value is believed less
            kap = min(max(kap, self.kmax), kap * (1.0 + (abs(fair - ref) / self.kg) ** self.ge))
        if self.kv:
            kap = min(1.0, kap * (140.0 / max(self.var, 5.0)) ** self.kv)
        kap = max(kap, end)
        r = ref + kap * (goal - ref)           # reservation price: patient, close to the market
        mine = api.my_orders()
        have = {1: {}, -1: {}}
        for oid, sd, p, rem in zip(mine.order_id.tolist(), mine.side.tolist(), mine.price.tolist(), mine.remaining.tolist()):
            have[sd].setdefault(p, []).append((oid, rem))
        first, ioc, new = [], [], []
        for sd in (1, -1):
            room = max(0, int(cap - sd * pos))
            # immediate orders for everything on the wrong side of the reservation price
            free = min(room, api.max_aggressive_lots)
            ri = r
            for m, n in self.takes:
                p = math.floor((ri - m * sd) * sd) * sd
                n = min(int(math.ceil((n + 40 * end) * f)), free)
                if n > 0 and api.price_min <= p <= api.price_max and t > 1:
                    ioc.append(api.buy_ioc(p, n) if sd > 0 else api.sell_ioc(p, n))
                    free -= n
            # layers of resting quotes; what is there already keeps its place in the queue
            q0 = self.q0 + min(max(self.qv * 0.5 * math.log(self.v30 / self.vb ** 2), -0.25), 0.5)
            target = {}
            z = self.size * f ** self.shq * min(max((self.q_lots / self.q_n / 11.0) ** self.qe, self.zlo), self.zhi)
            for m, n in self.layers:
                p = math.floor((r - (q0 + m) * sd) * sd) * sd
                n = min(int(math.ceil(n * z)), room)
                if n > 0 and api.price_min <= p <= api.price_max:
                    target[p] = target.get(p, 0) + n
                    room -= n * self.cum
            for p, l in have[sd].items():
                want = target.pop(p, 0)
                for oid, rem in l:
                    if want <= 0:
                        first.append(api.cancel(oid))
                    elif rem > want:
                        first.append(api.amend(oid, want))
                        want = 0
                    else:
                        want -= rem
                if want > 0:
                    target[p] = want
            for p, n in target.items():
                n = min(n, api.qty_max)
                new.append(api.buy(p, n) if sd > 0 else api.sell(p, n))
        return first + ioc + new
