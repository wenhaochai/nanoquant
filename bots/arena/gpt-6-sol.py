"""Estimate fundamental value from persistent market prices, take favorable quotes, and provide liquidity with inventory-aware prices."""

class Bot:
    def __init__(self, **args):
        self.fair = None
        self.last_mid = None

    def on_step(self, api):
        t = api.step
        if self.fair is None:
            self.fair = float(api.fv0)
        mid = api.mid
        if mid is not None:
            # Smooth out transient order flow and sentiment, but track wandering fundamental.
            alpha = 0.0007 if t > 300 else 0.014
            self.fair += alpha * (mid - self.fair)
            self.last_mid = mid
        fair = self.fair
        pos = api.position
        # Inventory pressure guards against liquidation, especially near the end of a day.
        wealth = api.cash + pos * fair
        limit = max(35, min(300, int(max(0, wealth - 30000) / 290)))
        inv_adj = pos * 0.12
        bid = max(api.price_min, min(api.price_max, int(fair - 18 - inv_adj)))
        ask = max(api.price_min, min(api.price_max, int(fair + 18 - inv_adj)))
        ops = []
        mine = api.my_orders()
        have_bid = have_ask = 0
        for oid, side, price, rem in zip(mine.order_id, mine.side, mine.price, mine.remaining):
            if side == 1 and price == bid and pos < limit:
                have_bid += int(rem)
            elif side == -1 and price == ask and pos > -limit:
                have_ask += int(rem)
            else:
                ops.append(api.cancel(int(oid)))
        if api.best_ask is not None and api.best_ask < fair - 22 - 0.13 * pos and pos < limit:
            ops.append(api.buy_ioc(int(min(api.price_max, fair - 22 - 0.13 * pos)), min(100, limit-pos)))
        if api.best_bid is not None and api.best_bid > fair + 22 - 0.13 * pos and pos > -limit:
            ops.append(api.sell_ioc(int(max(api.price_min, fair + 22 - 0.13 * pos)), min(100, limit+pos)))
        if pos < limit and have_bid < 50 and (mid is None or bid <= mid-2):
            ops.append(api.buy(bid, min(50-have_bid, limit-pos)))
        if pos > -limit and have_ask < 50 and (mid is None or ask >= mid+2):
            ops.append(api.sell(ask, min(50-have_ask, limit+pos)))
        return ops
