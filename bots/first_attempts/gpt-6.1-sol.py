"""Public-data liquidity provider.

A two-state censored-observation filter separates random-walk value from
mean-reverting sentiment. A once-per-step direction estimate provides a
second opinion. Inventory-skewed quotes retain queue priority when unchanged.
No files, engine state, random seeds, or nonpublic information are accessed.
"""
import math


class Bot:
    def __init__(self, **args):
        self.center = None
        self.direction = None
        self.blend = float(args.get('blend', 0.25))
        self.width = float(args.get('width', 2.0))
        self.size = int(args.get('size', 15))
        self.skew = float(args.get('skew', 0.10))
        self.noise = float(args.get('noise', 35.0))
        self.qf = float(args.get('qf', 0.55))
        self.qu = float(args.get('qu', 2.5))
        self.rho = float(args.get('rho', 0.996))
        self.mood = 0.0
        self.pf = 5.0
        self.pu = 200.0
        self.cov = 0.0
        self.limit = int(args.get('limit', 220))

    def on_step(self, api):
        if self.center is None:
            self.center = float(api.fv0)
            self.direction = self.center
        tr = api.new_trades()
        if len(tr.side):
            self.direction += 0.8 * int(tr.side[-1])
        # Predict permanent value and transitory sentiment.
        self.mood *= self.rho
        self.pf += self.qf
        self.pu = self.pu * self.rho ** 2 + self.qu
        self.cov *= self.rho
        v = self.pf + self.pu + 2 * self.cov
        sd = math.sqrt(v + self.noise ** 2)
        mu = self.center + self.mood
        delta = 0.0
        shrink = 0.0
        if len(tr.price):
            # Aggressive buy/sell reveals a valuation above/below this price.
            side = int(tr.side[-1])
            x = max(-6.0, min(6.0, side * (float(tr.price[-1]) - mu) / sd))
            mills = math.exp(-0.5 * x*x) * 0.3989422804014327 / max(1e-10, 0.5 * math.erfc(x * 0.7071067811865476))
            delta = side * mills / sd
            shrink = mills * (mills - x) / (sd * sd)
        elif api.best_bid is not None and api.best_ask is not None:
            # Narrow interval: a stable approximation to truncated-normal moments.
            mid = 0.5 * (api.best_bid + api.best_ask)
            spread = api.best_ask - api.best_bid
            denom = sd*sd + spread*spread / 12.0
            delta = max(-4.0, min(4.0, (mid-mu)/sd)) * sd / denom
            shrink = 1.0 / denom
        cf = self.pf + self.cov
        cu = self.pu + self.cov
        self.center += cf * delta
        self.mood += cu * delta
        self.pf = max(0.01, self.pf - cf*cf*shrink)
        self.pu = max(0.01, self.pu - cu*cu*shrink)
        self.cov -= cf*cu*shrink
        self.center = min(api.price_max - 3, max(api.price_min + 3, self.center))
        # Exclude estimated mood; blend with the robust direction signal.
        fair = self.center * (1-self.blend) + self.direction * self.blend
        pos = int(api.position)
        wealth = api.cash + pos * fair
        scale = max(0.5, min(2.0, wealth / api.initial_cash))
        reservation = fair - self.skew * pos / scale
        width = self.width
        bid = max(api.price_min, min(api.price_max, int(math.floor(reservation - width))))
        ask = max(api.price_min, min(api.price_max, int(math.ceil(reservation + width))))
        size = min(api.qty_max, self.size)
        want = {}
        limit = int(self.limit * scale)
        if pos < limit:
            want[(1, bid)] = min(size, limit - pos)
        if pos > -limit:
            want[(-1, ask)] = min(size, limit + pos)
        # Preserve queue position; remove stale quotes before adding risk.
        ops = []
        have = {}
        orders = api.my_orders()
        for oid, side, price, left in zip(orders.order_id, orders.side, orders.price, orders.remaining):
            key = (int(side), int(price))
            if key in want:
                have[key] = have.get(key, 0) + int(left)
            else:
                ops.append(('cancel', int(oid)))
        for (side, price), qty in want.items():
            missing = qty - have.get((side, price), 0)
            if missing > 0:
                ops.append(('buy' if side == 1 else 'sell', price, missing))
        return ops
