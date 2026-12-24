
class Bot:
    ALPHA = 0.004
    HALF = 4
    SKEW = 0.06
    LOTS = 10
    MAX_POS = 80
    def __init__(self, **a):
        self.est = None
    def on_step(self, api):
        if self.est is None: self.est = float(api.fv0)
        tr = api.new_trades()
        if len(tr.qty):
            q = tr.qty.astype("int64")
            self.est += self.ALPHA*(float((tr.price.astype("int64")*q).sum())/float(q.sum()) - self.est)
        lo, hi = api.price_min, api.price_max
        est = min(max(self.est, 15.0), hi-15.0)
        pos = api.position
        c = int(round(est - self.SKEW*pos))
        want = {}
        if pos < self.MAX_POS and lo <= c-self.HALF <= hi: want[(api.BUY, c-self.HALF)] = self.LOTS
        if pos > -self.MAX_POS and lo <= c+self.HALF <= hi: want[(api.SELL, c+self.HALF)] = self.LOTS
        ops, have = [], {}
        mine = api.my_orders()
        for oid, side, price, left in zip(mine.order_id, mine.side, mine.price, mine.remaining):
            key = (int(side), int(price))
            close = key in want or any(s == key[0] and abs(p - key[1]) <= 1 for (s, p) in want)
            if close and key not in have: have[key] = int(left)
            else: ops.append(api.cancel(int(oid)))
        for (side, price), need in want.items():
            m = need - have.get((side, price), 0)
            if m > 0: ops.append(api.buy(price, m) if side == api.BUY else api.sell(price, m))
        return ops
