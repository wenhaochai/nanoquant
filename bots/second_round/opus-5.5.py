"""Market maker.

fair value: the book mid moves with NPC mood (persistent, mean-reverting), the FV is a random walk.
fhat = slow EMA of mid + (1-beta) * (mid - slow EMA).  Quotes penny inside the others' book but never
closer than `edge` to fhat; extra ladder orders deeper catch big NPC sweeps.  Inventory skews fhat.
"""
import math


class Bot:
    def __init__(self, **args):
        self.p = dict(edge=8.0, skew=0.12, size=15, maxpos=150, L=400.0, beta=0.8,
                      take=6.0, ladder=((11, 15), (15, 20), (20, 25), (27, 25), (36, 25)), alpha=0.3, tol=2, flowk=0.7)
        self.p.update(args)
        self.mid = None
        self.slow = None
        self.n = 0
        self.e100 = None
        self.e1500 = None
        self.f50 = 0.0
        self.f200 = 0.0
        self.f800 = 0.0

    def on_step(self, api):
        p = self.p
        bk = api.book(k=3, exclude_mine=True)
        bb = int(bk.bid_px[0]) if len(bk.bid_px) else None
        ba = int(bk.ask_px[0]) if len(bk.ask_px) else None
        if bb is not None and ba is not None and ba > bb:
            obs = 0.5 * (bb + ba)
        else:
            tr = api.new_trades()
            obs = float(tr.price[-1]) if len(tr.price) else None
        if self.mid is None:
            if obs is None:
                obs = float(api.fv0)
            self.mid = obs
            self.slow = obs
        elif obs is not None:
            self.mid += p['alpha'] * (obs - self.mid)
        self.n += 1
        a = 1.0 / min(p['L'], 10.0 + self.n)
        self.slow += a * (self.mid - self.slow)
        fhat = self.slow + (1.0 - p['beta']) * (self.mid - self.slow)
        if self.e100 is None:
            self.e100 = self.mid
            self.e1500 = self.mid
        self.e100 += (self.mid - self.e100) / min(100.0, 10.0 + self.n)
        self.e1500 += (self.mid - self.e1500) / min(1500.0, 10.0 + self.n)
        tr = api.new_trades()
        sg = 0.0
        if len(tr.side):
            v = float((tr.side * tr.qty).sum())
            sg = 1.0 if v > 0 else (-1.0 if v < 0 else 0.0)
        self.f50 += (sg - self.f50) / 50.0
        self.f200 += (sg - self.f200) / 200.0
        self.f800 += (sg - self.f800) / 800.0
        if self.n > 1000:
            adj = (0.06 * (self.mid - self.slow) - 0.10 * (self.mid - self.e100)
                   - 0.12 * (self.mid - self.e1500)
                   + 16.0 * self.f50 + 13.0 * self.f200 + 35.0 * self.f800)
            adj = max(-15.0, min(15.0, adj))
            fhat += p['flowk'] * adj

        pos = api.position
        maxpos = p['maxpos']
        f = fhat - p['skew'] * pos
        lo, hi = api.price_min, api.price_max
        bid = math.floor(f - p['edge'])
        ask = math.ceil(f + p['edge'])
        if bb is not None:
            bid = min(bid, bb + 1)
        if ba is not None:
            ask = max(ask, ba - 1)
            bid = min(bid, ba - 1)
        if bb is not None:
            ask = max(ask, bb + 1)

        ops = []
        size = int(p['size'])
        want = {}
        room_b = maxpos - pos
        room_a = maxpos + pos
        # take clearly mispriced quotes
        if ba is not None and ba < f - p['take'] and room_b > 0:
            q = min(int(bk.ask_lots[0]), 20, room_b)
            ops.append(api.buy_ioc(ba, q))
            room_b -= q
        if bb is not None and bb > f + p['take'] and room_a > 0:
            q = min(int(bk.bid_lots[0]), 20, room_a)
            ops.append(api.sell_ioc(bb, q))
            room_a -= q

        # desired levels per side: (price, lots)
        lv = {1: [], -1: []}
        qb = max(0, min(size, room_b))
        if qb > 0:
            lv[1].append((bid, qb))
        qa = max(0, min(size, room_a))
        if qa > 0:
            lv[-1].append((ask, qa))
        rb = room_b - qb
        ra = room_a - qa
        for off, q in p['ladder']:
            px = math.floor(f - off)
            if px < bid and rb > 0:
                qq = min(q, rb); lv[1].append((px, qq)); rb -= qq
            px = math.ceil(f + off)
            if px > ask and ra > 0:
                qq = min(q, ra); lv[-1].append((px, qq)); ra -= qq
        tol = p['tol']
        fill = {1: [0] * len(lv[1]), -1: [0] * len(lv[-1])}
        mine = api.my_orders()
        bmax = f - p['edge'] * 0.6
        amin = f + p['edge'] * 0.6
        for oid, side, price, left in zip(mine.order_id, mine.side, mine.price, mine.remaining):
            side = int(side); price = int(price); left = int(left)
            ok = (price <= bmax) if side == 1 else (price >= amin)
            keep = False
            if ok:
                L = lv[side]; F = fill[side]
                best = -1; bd = tol + 1
                for j in range(len(L)):
                    d = abs(L[j][0] - price)
                    t = 0 if j == 0 else tol
                    if d <= t and d < bd and F[j] + left <= L[j][1] * 1.5:
                        best = j; bd = d
                if best >= 0:
                    F[best] += left
                    keep = True
            if not keep:
                ops.append(api.cancel(int(oid)))
        for side in (1, -1):
            for j, (px, q) in enumerate(lv[side]):
                miss = q - fill[side][j]
                if miss > 0 and lo <= px <= hi:
                    ops.append(api.buy(px, miss) if side == 1 else api.sell(px, miss))
        return ops
