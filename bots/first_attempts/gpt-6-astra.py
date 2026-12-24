"""Public-flow market maker for the simulated single-contract contest.

The bot uses only the documented API. It maintains a robust estimate of the
current flow's valuation, then chooses quotes by expected edge, fill probability,
and observable queue depth. Inventory shifts the reservation price. No files,
process state, external data, seed inference, or inter-seat communication are used.
"""

import math


class Bot:
    def __init__(self, **args):
        self.center = None
        # Strategy parameters, not assumptions about exchange limits.
        self.gain = float(args.get("gain", 0.08))
        self.noise = float(args.get("noise", 50.0))
        self.width = float(args.get("width", 0.0))
        self.skew = float(args.get("skew", 0.06))
        self.size = int(args.get("size", 30))
        self.limit = int(args.get("limit", 240))
        self.qbar = float(args.get("qbar", 12.0))

    def on_step(self, api):
        if self.center is None:
            self.center = float(api.fv0)

        trades = api.new_trades()
        if len(trades.price):
            # The last execution gives a censored valuation observation. It is
            # not an exact valuation. Using one observation avoids counting a
            # single sweep many times merely because makers split their orders.
            side = int(trades.side[-1])
            price = int(trades.price[-1])
            z = max(-5.0, min(5.0, side * (price - self.center) / self.noise))
            tail = 0.5 * math.erfc(z * 0.7071067811865475)
            innovation = (
                side * self.noise * 0.3989422804014327
                * math.exp(-0.5 * z * z) / max(tail, 1e-8)
            )
            self.center += self.gain * innovation
        else:
            # Quiet steps weakly locate value inside the spread. Keep this
            # deliberately weak because other traders may have stale quotes.
            bid, ask = api.best_bid, api.best_ask
            if bid is not None and ask is not None:
                residual = (bid + ask) * 0.5 - self.center
                self.center += 0.015 * max(-40.0, min(40.0, residual))

        position = int(api.position)
        reserve = self.center - self.skew * position
        book = api.book(exclude_mine=True)
        mine = api.my_orders()
        want = {}

        for side, prices, lots in (
            (1, book.bid_px, book.bid_lots),
            (-1, book.ask_px, book.ask_lots),
        ):
            quantity = min(self.size, api.qty_max, self.limit - side * position)
            if quantity < api.qty_min:
                continue

            # Signed coordinates unify the two sides: lower signed prices
            # execute first. r is the inventory-adjusted marginal cost.
            r = -side * reserve
            c = -side * self.center
            low = math.ceil(r + self.width)
            high = math.ceil(r + max(50.0, self.noise * 1.5))
            candidates = {low}
            depth = []
            cumulative = 0
            for price, volume in zip(prices, lots):
                p, volume = -side * int(price), int(volume)
                if p > high:
                    break
                depth.append((p, cumulative, volume))
                if low <= p - 1 <= high:
                    candidates.add(p - 1)
                cumulative += volume

            # Interior candidates allow profitable wider markets when there is
            # little competing liquidity, rather than always joining the touch.
            for offset in (10, 15, 20, 25, 30, 40, 50):
                p = math.ceil(r + offset)
                if low <= p <= high:
                    candidates.add(p)

            own_ahead = {}
            for s, p, ahead in zip(mine.side, mine.price, mine.lots_ahead):
                if int(s) == side:
                    signed_price = -side * int(p)
                    if low <= signed_price <= high:
                        candidates.add(signed_price)
                        own_ahead[signed_price] = min(
                            own_ahead.get(signed_price, 1000000), int(ahead)
                        )

            best, best_score = low, -1.0
            for p in candidates:
                ahead = 0
                for level, before, volume in depth:
                    if level < p:
                        ahead = before + volume
                    elif level == p:
                        ahead = before + min(volume, own_ahead.get(p, volume))
                        break
                    else:
                        break
                tail = 0.5 * math.erfc((p - c) / self.noise * 0.7071067811865475)
                score = (p - r) * tail * math.exp(-ahead / self.qbar)
                if score > best_score:
                    best, best_score = p, score

            price = max(api.price_min, min(api.price_max, -side * best))
            want[(side, price)] = int(quantity)

        # Preserve time priority at unchanged prices. Cancel stale quotes before
        # replenishing; trim excess resting size to respect the inventory budget.
        ops, have = [], {}
        for oid, side, price, remaining in zip(
            mine.order_id, mine.side, mine.price, mine.remaining
        ):
            key = (int(side), int(price))
            left = int(remaining)
            room = max(0, want.get(key, 0) - have.get(key, 0))
            if room == 0:
                ops.append(("cancel", int(oid)))
            else:
                kept = min(room, left)
                if kept < left:
                    ops.append(("amend", int(oid), kept))
                have[key] = have.get(key, 0) + kept

        for (side, price), quantity in want.items():
            missing = quantity - have.get((side, price), 0)
            if missing >= api.qty_min:
                ops.append(("buy" if side == 1 else "sell", price, int(missing)))
        return ops[:api.max_ops]
