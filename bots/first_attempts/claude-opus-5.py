"""Market maker for the bot-trading contest.

Market model (from RULES.md): one NPC per step arrives with valuation
V = FV + s*z + b*h*m and sweeps the book; NPCs never rest.  So liquidity
provision earns the spread off noise traders, and the only real risks are
inventory and a wrong view of fair value.

How this bot works
------------------
center  an estimate of the price at which NPC buy and sell flow balances
        (that is FV + b*m, the fair value plus the sentiment premium).
        It is driven by a Robbins-Monro update on the sign of each step's
        net NPC flow, and tied to an EWMA of recent trade prices so it can
        never run away from the market.
quotes  a ladder, posted one tick inside the best price of the *other*
        participants but never nearer to `center` than `min_edge`.  Orders
        are left alone while they stay within `tol` ticks of their target,
        which keeps queue position instead of churning every step.
risk    quotes are shifted by `kappa` ticks per lot held and sized down on
        the side that would add to the position; the position is hard
        capped, the cap tapers to zero into the close, and it collapses if
        equity ever approaches the bust level.
take    when the far side's resting price is a long way through `center`,
        the bot lifts it with an IOC: on trending days the other bots run
        out of inventory and leave stale quotes behind.
"""

import numpy as np


class Bot:
    def __init__(self, **args):
        g = args.get
        # --- fair value -------------------------------------------------
        self.mode = int(g("mode", 0))            # 0 row-sign, 1 step-sign, 2 qty-normalised
        self.gain = float(g("gain", 1.0))        # ticks per unit of signed flow
        self.cap_f = float(g("cap_f", 4.0))      # clip on mode-0 flow
        self.anc_w = float(g("anc_w", 400.0))    # EWMA window for the price anchor
        self.pull = float(g("pull", 0.01))        # pull of center toward the anchor
        self.leash = float(g("leash", 25.0))     # center may not exceed anchor by more
        # --- quoting ----------------------------------------------------
        self.min_edge = float(g("min_edge", 2.0))
        self.lots = int(g("lots", 50))
        self.levels = int(g("levels", 4))
        self.gap = int(g("gap", 3))
        self.grow = float(g("grow", 1.0))
        self.tol = float(g("tol", 1.0))          # keep an order within this many ticks
        # --- risk -------------------------------------------------------
        self.kappa = float(g("kappa", 0.03))
        self.maxpos = int(g("maxpos", 1000))
        self.taper = int(g("taper", 2000))
        self.shock = float(g("shock", 150.0))   # adverse move (ticks) the book must survive
        self.margin = float(g("margin", 1.2))   # keep equity this far above the bust level
        self.unwind = int(g("unwind", 1))       # actively cut a position above the cap
        # --- taking -----------------------------------------------------
        self.take_edge = float(g("take_edge", 0.0))   # 0 disables taking
        self.take_lots = int(g("take_lots", 50))
        self.ready = False

    # ------------------------------------------------------------------ setup
    def _setup(self, api):
        self.ready = True
        self.center = float(api.fv0)
        self.anchor = float(api.fv0)
        self.pmin = int(api.price_min)
        self.pmax = int(api.price_max)
        self.qmax = int(api.qty_max)
        self.T = int(api.T)
        self.bust = float(api.bust_level)
        self.aggr_cap = int(api.max_aggressive_lots)
        self.a_anc = 2.0 / (self.anc_w + 1.0)

    # ------------------------------------------------------- others' best px
    @staticmethod
    def _others(bk, mine):
        mb = {}
        ma = {}
        for sd, px, left in zip(mine.side, mine.price, mine.remaining):
            d = mb if sd > 0 else ma
            p = int(px)
            d[p] = d.get(p, 0) + int(left)
        ob = oa = None
        ob_lots = oa_lots = 0
        for px, lots in zip(bk.bid_px, bk.bid_lots):
            p = int(px)
            n = int(lots) - mb.get(p, 0)
            if n > 0:
                ob, ob_lots = p, n
                break
        for px, lots in zip(bk.ask_px, bk.ask_lots):
            p = int(px)
            n = int(lots) - ma.get(p, 0)
            if n > 0:
                oa, oa_lots = p, n
                break
        return ob, oa, ob_lots, oa_lots

    # ------------------------------------------------------------------- step
    def on_step(self, api):
        if not self.ready:
            self._setup(api)

        # ---- fair value update ----------------------------------------
        tr = api.new_trades()
        if tr.side.size:
            sd = tr.side
            q = tr.qty
            qb = float(q[sd > 0].sum())
            qs = float(q[sd < 0].sum())
            if self.mode == 0:
                f = float(sd.sum())
                c = self.cap_f
                f = c if f > c else (-c if f < -c else f)
            elif self.mode == 1:
                f = 1.0 if qb > qs else (-1.0 if qs > qb else 0.0)
            else:
                t = qb + qs
                f = (qb - qs) / t if t > 0 else 0.0
            self.center += self.gain * f
            # anchor: EWMA of this step's mean trade price
            self.anchor += self.a_anc * (float(tr.price.mean()) - self.anchor)

        if self.pull > 0.0:
            self.center += self.pull * (self.anchor - self.center)
        d = self.center - self.anchor
        if d > self.leash:
            self.center = self.anchor + self.leash
        elif d < -self.leash:
            self.center = self.anchor - self.leash
        lo = self.pmin + 25.0
        hi = self.pmax - 25.0
        if self.center < lo:
            self.center = lo
        elif self.center > hi:
            self.center = hi
        c = self.center

        pos = int(api.position)
        mine = api.my_orders()
        bk = api.book(k=10)
        ob, oa, ob_lots, oa_lots = self._others(bk, mine)

        # ---- risk limits ----------------------------------------------
        cap = self.maxpos
        left = self.T - api.step
        if left < self.taper:
            cap = int(cap * left / self.taper)
        # Solvency cap: survive a `shock`-tick adverse move without busting.
        # This degrades smoothly as equity falls instead of falling off a cliff.
        equity = float(api.cash) + pos * c
        room = equity - self.bust * self.margin
        solv = room / self.shock if room > 0.0 else 0.0
        if solv < cap:
            cap = int(solv)
        if cap < 0:
            cap = 0

        ops = []
        # ---- cut a position that is over the cap ------------------------
        if self.unwind and abs(pos) > cap:
            excess = abs(pos) - cap
            n = min(excess, self.aggr_cap, self.qmax)
            if pos > 0 and ob is not None and ob > c - 25.0:
                n = min(n, ob_lots)
                if n >= 1:
                    ops.append(("sell_ioc", int(ob), int(n)))
                    pos -= n
            elif pos < 0 and oa is not None and oa < c + 25.0:
                n = min(n, oa_lots)
                if n >= 1:
                    ops.append(("buy_ioc", int(oa), int(n)))
                    pos += n

        # ---- take stale quotes -----------------------------------------
        te = self.take_edge
        if te > 0.0:
            if oa is not None and oa < c - te and pos < cap:
                n = min(oa_lots, self.take_lots, cap - pos, self.aggr_cap, self.qmax)
                if n >= 1:
                    ops.append(("buy_ioc", int(oa), int(n)))
                    pos += n
            elif ob is not None and ob > c + te and -pos < cap:
                n = min(ob_lots, self.take_lots, cap + pos, self.aggr_cap, self.qmax)
                if n >= 1:
                    ops.append(("sell_ioc", int(ob), int(n)))
                    pos -= n

        # ---- target quotes ---------------------------------------------
        base = c - self.kappa * pos
        bid0 = base - self.min_edge
        ask0 = base + self.min_edge
        if ob is not None and ob + 1 < bid0:
            bid0 = ob + 1
        if oa is not None and oa - 1 > ask0:
            ask0 = oa - 1
        if oa is not None and bid0 > oa - 1:
            bid0 = oa - 1
        if ob is not None and ask0 < ob + 1:
            ask0 = ob + 1
        bid = int(np.floor(bid0))
        ask = int(np.ceil(ask0))
        if ask <= bid:
            bid = int(np.floor((bid + ask) * 0.5 - 0.5))
            ask = bid + 1

        room_b = cap - pos
        room_s = cap + pos
        want = {}
        q = float(self.lots)
        for i in range(self.levels):
            n = int(q)
            if n < 1:
                break
            pb = bid - i * self.gap
            pa = ask + i * self.gap
            if room_b > 0 and pb >= self.pmin:
                k = min(n, room_b, self.qmax)
                want[(1, pb)] = k
                room_b -= k
            if room_s > 0 and pa <= self.pmax:
                k = min(n, room_s, self.qmax)
                want[(-1, pa)] = k
                room_s -= k
            q *= self.grow

        # ---- reconcile, keeping queue position where we can -------------
        tol = self.tol
        have = {}
        for oid, sd, px, rem in zip(mine.order_id, mine.side, mine.price, mine.remaining):
            s = int(sd)
            p = int(px)
            k = (s, p)
            w = want.get(k)
            if w is not None and have.get(k, 0) < w:
                have[k] = have.get(k, 0) + int(rem)
                continue
            # not an exact target: keep it if it is close enough and not too
            # aggressive, so that we do not lose the queue every step.
            keep = False
            if tol > 0.0 and w is None:
                for j in range(self.levels):
                    tp = (bid - j * self.gap) if s > 0 else (ask + j * self.gap)
                    if abs(p - tp) <= tol:
                        # never keep an order that is now through the target
                        if (s > 0 and p <= tp) or (s < 0 and p >= tp):
                            kk = (s, tp)
                            room = want.get(kk, 0) - have.get(kk, 0)
                            if room > 0:
                                have[kk] = have.get(kk, 0) + int(rem)
                                keep = True
                        break
            if not keep:
                ops.append(("cancel", int(oid)))
        for k, w in want.items():
            miss = w - have.get(k, 0)
            if miss >= 1 and (miss * 3 >= w or miss >= 10):
                ops.append(("buy" if k[0] > 0 else "sell", k[1], int(miss)))
        return ops
