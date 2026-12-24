"""Track fundamental value and transient sentiment from order flow; quote with inventory risk limits."""
import math
class Bot:
    OFFSET = 5
    SKEW = 0.025
    MOMENTUM = 0.2
    CHASE = 2
    POS_LIMIT = 700
    LOTS = 100
    def __init__(self, **args):
        self.f = None
        self.m = 0.0
        self.pff = 0.0
        self.pfm = 0.0
        self.pmm = 300.0
        self.bid = None
        self.ask = None
        self.flow = 0.0
        self.aggressive_rate = 0.0
        self.cooldown = 0
        self.rival_rate = 0.0
        self.buy_pressure = 0.0
        self.sell_pressure = 0.0

    def on_step(self, api):
        if self.f is None:
            self.f = float(api.fv0)
        else:
            self.m *= 0.995
            self.pfm *= 0.995
            self.pmm = self.pmm * 0.990025 + 3.0
            self.pff += 0.52
            trades = api.new_trades()
            mytr = api.new_my_trades()
            own = []
            self.aggressive_rate *= 0.85
            for side, price, qty, aggressive in zip(mytr.side, mytr.price, mytr.qty, mytr.aggressive):
                if aggressive:
                    own.append((int(side), int(price), int(qty)))
                    self.aggressive_rate += int(qty)
            side = 0
            trprice = None
            for sd, px, q in zip(trades.side, trades.price, trades.qty):
                row = (int(sd), int(px), int(q))
                if row in own:
                    own.remove(row)
                else:
                    side = row[0]
                    trprice = row[1]
            # Transactions preceding the final directional block are from bots,
            # since the NPC acts last and can trade only one direction.
            prints = [(int(s), int(p), int(q)) for s,p,q in zip(trades.side,trades.price,trades.qty)]
            last = len(prints)
            if last:
                lastside = prints[-1][0]
                while last and prints[last-1][0] == lastside:
                    last -= 1
            earlier = prints[:last]
            taken = 0
            for s,p,q,aggr in zip(mytr.side,mytr.price,mytr.qty,mytr.aggressive):
                if not aggr:
                    row = (-int(s),int(p),int(q))
                    if row in earlier:
                        earlier.remove(row)
                        taken += int(q)
            self.rival_rate = 0.98*self.rival_rate + taken
            self.buy_pressure *= 0.995
            self.sell_pressure *= 0.995
            for sd, px, qty, aggr in zip(mytr.side,mytr.price,mytr.qty,mytr.aggressive):
                if not aggr:
                    if sd > 0:
                        self.buy_pressure += int(qty)
                    else:
                        self.sell_pressure += int(qty)
            self.flow += 0.02*(side - self.flow)
            bid = api.best_bid
            ask = api.best_ask
            if bid is None: bid = self.bid
            if ask is None: ask = self.ask
            if bid is not None and ask is not None:
                mu = self.f + self.m
                cf = self.pff + self.pfm
                cm = self.pfm + self.pmm
                v = self.pff + 2.0*self.pfm + self.pmm
                noise = 35.0**2 + min(900.0, self.m*self.m)
                sd = math.sqrt(v + noise)
                if side:
                    threshold = float(ask if side > 0 else bid)
                    if trprice is not None:
                        threshold = min(threshold, float(trprice)) if side > 0 else max(threshold, float(trprice))
                    u = max(-6.0, min(6.0, side*(mu-threshold)/sd))
                    prob = max(1.e-9, 0.5*math.erfc(-u/math.sqrt(2.0)))
                    lam = math.exp(-0.5*u*u) / math.sqrt(2.0*math.pi) / prob
                    gain = side*lam/sd
                    shrink = lam*(lam+u)/(sd*sd)
                else:
                    center = 0.5*(bid+ask)
                    r = noise + (ask-bid)**2/12.0
                    gain = (center-mu)/(v+r)
                    shrink = 1.0/(v+r)
                self.f += cf*gain
                self.m += cm*gain
                self.pff = max(0.01, self.pff - cf*cf*shrink)
                self.pfm -= cf*cm*shrink
                self.pmm = max(0.01, self.pmm - cm*cm*shrink)
        self.bid, self.ask = api.best_bid, api.best_ask
        pos = api.position
        if self.aggressive_rate > 150:
            self.cooldown = 100
            self.aggressive_rate = 0.0
        if self.cooldown > 0:
            self.cooldown -= 1
            return [api.cancel(int(oid)) for oid in api.my_orders().order_id]
        marked = api.cash + pos*self.f
        risk_scale = max(0.10, min(1.0, (marked - api.bust_level) / 75000.0))
        size_limit = int(self.POS_LIMIT * risk_scale)
        skew = self.SKEW * (1.0 + min(1.0, max(0.0, (api.initial_cash-marked)/20000.0)))
        f = self.f + self.MOMENTUM*self.m - skew*pos / max(0.5, risk_scale)
        extra = min(12.0, 0.06*self.rival_rate)
        book = api.book(1, exclude_mine=True)
        best_bid = int(book.bid_px[0]) if len(book.bid_px) else api.price_min-1
        best_ask = int(book.ask_px[0]) if len(book.ask_px) else api.price_max+1
        maxqty = max(4, int(25*risk_scale))
        want = {}
        for sd in (api.BUY, api.SELL):
            capacity = max(0, size_limit - sd*pos)
            pressure = self.buy_pressure if sd == api.BUY else self.sell_pressure
            opposite = self.sell_pressure if sd == api.BUY else self.buy_pressure
            side_extra = min(8.0, max(0.0, 0.015*(pressure-opposite)))
            for distance in (1, 3, 5, 7):
                if capacity <= 0:
                    break
                px = int(math.floor(f-distance-extra-side_extra)) if sd == api.BUY else int(math.ceil(f+distance+extra+side_extra))
                if sd == api.BUY:
                    px = min(px, best_ask-1)
                else:
                    px = max(px, best_bid+1)
                if px < api.price_min or px > api.price_max:
                    continue
                qty = min(maxqty, capacity, api.qty_max)
                key = (sd,px)
                want[key] = want.get(key, 0) + qty
                capacity -= qty
        have = {}
        ops = []
        orders = api.my_orders()
        for oid, sd, px, rem in zip(orders.order_id, orders.side, orders.price, orders.remaining):
            key = (int(sd),int(px))
            if key in want:
                allowed = max(0, want[key]-have.get(key, 0))
                keep = min(allowed, int(rem))
                if keep < int(rem):
                    ops.append(api.amend(int(oid),keep))
                have[key] = have.get(key,0)+keep
            else:
                ops.append(api.cancel(int(oid)))
        for (sd,px), qty in want.items():
            q = qty-have.get((sd,px),0)
            if q > 0:
                ops.append(api.buy(px,q) if sd == api.BUY else api.sell(px,q))
        return ops
