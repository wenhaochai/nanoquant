"""Parameterised market maker (research). Args via Bot(**args)."""

class Bot:
    def __init__(self, offset=3, lots=10, max_pos=100, center="flow", skew=0.5, step=1, size_k=0, **kw):
        self.offset = int(offset); self.lots = int(lots); self.max_pos = int(max_pos)
        self.center_mode = center; self.skew = float(skew); self.step = int(step)
        self.size_k = int(size_k)
        self.c = None

    def on_step(self, api):
        if self.c is None:
            self.c = float(api.fv0)
        flow = int(api.new_trades().side.sum())
        bb, ba = api.best_bid, api.best_ask
        if self.center_mode == "flow":
            self.c += self.step * flow
        elif self.center_mode == "mid":
            book = api.book(k=1, exclude_mine=True)
            if len(book.bid_px) and len(book.ask_px):
                self.c = (int(book.bid_px[0]) + int(book.ask_px[0])) / 2.0
            else:
                self.c += self.step * flow
        lo, hi = api.price_min + self.offset, api.price_max - self.offset
        self.c = min(max(self.c, lo), hi)
        center = int(round(self.c))
        pos = api.position
        # skew quotes against inventory
        sk = int(round(self.skew * pos / max(1, self.lots)))
        bid_px = center - self.offset - sk
        ask_px = center + self.offset - sk
        lots = min(self.lots, api.qty_max)
        want = {}
        if pos < self.max_pos:
            want[(api.BUY, bid_px)] = lots
        if pos > -self.max_pos:
            want[(api.SELL, ask_px)] = lots
        ops = []; have = {}
        mine = api.my_orders()
        for oid, side, price, left in zip(mine.order_id, mine.side, mine.price, mine.remaining):
            key = (int(side), int(price))
            if key in want:
                have[key] = have.get(key, 0) + int(left)
            else:
                ops.append(api.cancel(int(oid)))
        for (side, price), n in want.items():
            missing = n - have.get((side, price), 0)
            if missing > 0 and 0 <= price <= api.price_max:
                ops.append(api.buy(price, missing) if side == api.BUY else api.sell(price, missing))
        return ops
