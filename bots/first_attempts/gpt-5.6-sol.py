"""Adaptive market maker for the simulated contest."""

class Bot:
    def __init__(self, **args):
        self.fair = None
        self.flow = 0.0

    def on_step(self, api):
        if self.fair is None:
            self.fair = float(api.fv0)

        tr = api.new_trades()
        # Each trade row is one maker fill. Direction is a noisy observation of value.
        signed = 0.0
        if len(tr.side):
            signed = float(tr.side.sum())
            self.flow = 0.94 * self.flow + signed
            self.fair += 0.85 * signed

        # The market consensus is useful, but only nudge toward it: best quotes can
        # contain our own stale orders and competitors' inventory skew.
        other = api.book(k=4, exclude_mine=True)
        if len(other.bid_px) and len(other.ask_px):
            mid = 0.5 * (float(other.bid_px[0]) + float(other.ask_px[0]))
            d = max(-3.0, min(3.0, mid - self.fair))
            self.fair += 0.04 * d

        self.fair = max(api.price_min + 20.0, min(api.price_max - 20.0, self.fair))
        pos = api.position
        # Inventory is marked to an uncertain random-walk terminal value, so skew
        # firmly while retaining both-sided liquidity at ordinary inventories.
        center = self.fair - 0.08 * pos
        # A ladder price-discriminates across the NPC valuation distribution.
        # Shift the entire ladder to turn inventory back toward zero.
        offsets = (4, 7, 11, 17, 25, 36)
        lots = min(8, api.qty_max)
        want = {}
        if pos < 220:
            for d in offsets:
                px = max(api.price_min, min(api.price_max, int(center - d)))
                want[(api.BUY, px)] = lots
        if pos > -220:
            for d in offsets:
                px = max(api.price_min, min(api.price_max, int(center + d + 0.999999)))
                want[(api.SELL, px)] = lots

        ops, have = [], {}
        mine = api.my_orders()
        for oid, side, px, left in zip(mine.order_id, mine.side, mine.price, mine.remaining):
            key = (int(side), int(px))
            if key in want:
                have[key] = have.get(key, 0) + int(left)
            else:
                ops.append(api.cancel(int(oid)))
        for key, target in want.items():
            missing = target - have.get(key, 0)
            if missing > 0:
                side, px = key
                ops.append(api.buy(px, missing) if side == api.BUY else api.sell(px, missing))
        return ops
