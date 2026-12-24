"""Market maker using a two-factor, censored-observation value filter."""
import math

ROOT2 = math.sqrt(2.0)
INVROOT2PI = 1.0 / math.sqrt(2.0 * math.pi)

def pdf(x):
    return INVROOT2PI * math.exp(-0.5*x*x) if abs(x) < 9 else 0.0

def cdf(x):
    return 0.5 * math.erfc(-x / ROOT2)

class Bot:
    def __init__(self, **kwargs):
        self.fv = None
        self.mood = 0.0
        self.p00 = 1.0
        self.p01 = 0.0
        self.p11 = 400.0
        self.last_bid = None
        self.last_ask = None

    def on_step(self, api):
        if self.fv is None:
            self.fv = float(api.fv0)
        # State: FV random walk and mean-reverting demand bias.
        rho = 0.998
        self.mood *= rho
        self.p00 += 0.42
        self.p01 *= rho
        self.p11 = rho*rho*self.p11 + 1.6
        trades = api.new_trades()
        bid, ask = api.best_bid, api.best_ask
        lower, upper = None, None
        if len(trades.side):
            side = int(trades.side[-1])
            price = int(trades.price[-1])
            if side > 0:
                lower = price
            else:
                upper = price
        elif bid is not None and ask is not None:
            lower, upper = bid, ask
        if lower is not None or upper is not None:
            mean = self.fv + self.mood
            v0 = self.p00 + self.p01
            v1 = self.p01 + self.p11
            var = max(1.0, v0 + v1 + 1300.0)
            sd = math.sqrt(var)
            a = (lower - mean)/sd if lower is not None else -20.0
            b = (upper - mean)/sd if upper is not None else 20.0
            if a < b:
                pa, pb = pdf(a), pdf(b)
                z = cdf(b) - cdf(a)
                if z > 1e-8:
                    ratio = (pa-pb)/z
                    rr = ratio*ratio - (a*pa-b*pb)/z
                    rr = max(0.0, min(1.0, rr))
                    delta = ratio/sd
                    self.fv += v0*delta
                    self.mood += v1*delta
                    self.p00 -= v0*v0/var*rr
                    self.p01 -= v0*v1/var*rr
                    self.p11 -= v1*v1/var*rr
        center = self.fv + 0.1 * self.mood - api.position * 0.08
        buy = max(api.price_min, min(api.price_max, math.floor(center - 3)))
        sell = max(api.price_min, min(api.price_max, math.ceil(center + 3)))
        pos = api.position
        want = {}
        if pos < 300:
            want[(1, buy)] = min(45, 300-pos, api.qty_max)
        if pos > -300:
            want[(-1, sell)] = min(45, 300+pos, api.qty_max)
        orders = api.my_orders()
        have = {}
        ops = []
        for oid, side, px, qty in zip(orders.order_id, orders.side, orders.price, orders.remaining):
            key = (int(side), int(px))
            if key not in want:
                ops.append(('cancel', int(oid)))
            else:
                have[key] = have.get(key, 0) + int(qty)
        for (side, px), n in want.items():
            n -= have.get((side, px), 0)
            if n > 0:
                ops.append(('buy' if side == 1 else 'sell', px, int(n)))
        return ops
