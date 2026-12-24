"""Single-level market maker. Fair value = EMA of the mid; one bid and one
ask a fixed distance either side of an inventory-skewed reservation price."""


class Bot:
    OFF = 20
    LOTS = 4
    CAP = 80
    ALPHA = 0.02
    SKEW = 0.08

    def __init__(self, **args):
        self.fv = None

    def on_step(self, api):
        bb, ba = api.best_bid, api.best_ask
        if bb is not None and ba is not None:
            mid = (int(bb) + int(ba)) / 2.0
            self.fv = mid if self.fv is None else self.fv + self.ALPHA * (mid - self.fv)
        elif self.fv is None:
            self.fv = float(api.fv0)
        pos = api.position
        res = self.fv - self.SKEW * pos
        bid = max(api.price_min, int(round(res)) - self.OFF)
        ask = min(api.price_max, max(bid + 1, int(round(res)) + self.OFF))
        bq = self.LOTS if pos < self.CAP else 0
        aq = self.LOTS if pos > -self.CAP else 0
        mine = api.my_orders()
        ops, hb, ha = [], 0, 0
        for oid, side, price, left in zip(mine.order_id, mine.side, mine.price, mine.remaining):
            if int(side) == api.BUY and int(price) == bid and bq:
                hb += int(left)
            elif int(side) == api.SELL and int(price) == ask and aq:
                ha += int(left)
            else:
                ops.append(api.cancel(int(oid)))
        if bq and hb < bq:
            ops.append(api.buy(bid, min(api.qty_max, bq - hb)))
        if aq and ha < aq:
            ops.append(api.sell(ask, min(api.qty_max, aq - ha)))
        return ops
