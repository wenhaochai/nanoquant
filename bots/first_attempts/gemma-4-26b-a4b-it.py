import math

class Bot:
    def __init__(self, **args):
        self.ema_mid = None
        self.ema_var = 0.0
        self.alpha = 0.05
        self.base_offset = 3
        self.lots = 10
        self.inventory_limit = 150

    def on_step(self, api):
        if abs(api.position) > self.inventory_limit:
            return []

        mid = api.mid

        if mid is None:
            if self.ema_mid is None:
                return []
            mid = self.ema_mid

        if self.ema_mid is None:
            self.ema_mid = mid
        else:
            diff = mid - self.ema_mid
            self.ema_mid += self.alpha * diff
            self.ema_var = (1 - self.alpha) * (self.ema_var + self.alpha * diff**2)

        sigma = math.sqrt(self.ema_var) if self.ema_var > 0 else 1.0
        spread = self.base_offset + (sigma * 0.5)

        # Subtle position adjustment
        pos_adj = (api.position / self.inventory_limit) * (spread * 0.5)

        buy_price = int(math.floor(self.ema_mid - spread / 2 - pos_adj))
        sell_price = int(math.ceil(self.ema_mid + spread / 2 - pos_adj))

        buy_price = max(api.price_min + 1, min(api.price_max - 1, buy_price))
        sell_price = max(api.price_min + 1, min(api.price_max - 1, sell_price))

        if buy_price >= sell_price:
            if sell_price < api.price_max:
                sell_price += 1
            else:
                buy_price -= 1
                buy_price = max(api.price_min + 1, buy_price)

        want = {}
        want[(api.BUY, buy_price)] = self.lots
        want[(api.SELL, sell_price)] = self.lots

        ops = []
        mine = api.my_orders()

        have = {}
        for oid, side, price, left, ahead, step in zip(mine.order_id, mine.side, mine.price, mine.remaining, mine.lots_ahead, mine.placed_step):
            key = (int(side), int(price))
            if key in want:
                have[key] = have.get(key, 0) + int(left)
            else:
                ops.append(api.cancel(int(oid)))

        for (side, price), n in want.items():
            missing = n - have.get((side, price), 0)
            if missing > 0:
                if side == api.BUY:
                    ops.append(api.buy(price, missing))
                else:
                    ops.append(api.sell(price, missing))

        return ops
