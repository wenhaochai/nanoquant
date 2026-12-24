import numpy as np
from collections import deque

class Bot:
    def __init__(self, **args):
        # Store recent mid prices to gauge volatility and trend
        self.recent_mids = deque(maxlen=30)
        # Target inventory (neutral)
        self.target_position = 0
        # Base order size (will be scaled)
        self.base_qty = 5
        # Minimum price offset from best bid/ask
        self.min_offset = 1

    def on_step(self, api):
        ops = []
        # Update recent mids (api.mid is from previous step)
        if api.mid is not None:
            self.recent_mids.append(float(api.mid))

        # Cancel orders that are far behind the book to free slots
        my_orders = api.my_orders()
        for oid, ahead in zip(my_orders.order_id, my_orders.lots_ahead):
            if ahead > 200:
                ops.append(api.cancel(int(oid)))

        # Current market reference prices
        best_bid = api.best_bid
        best_ask = api.best_ask
        mid = api.mid

        # If the book is empty (first step) place a modest spread around 1000
        if best_bid is None or best_ask is None:
            bid_price = max(api.price_min, 995)
            ask_price = min(api.price_max, 1005)
        else:
            # Determine volatility‑adjusted offset
            if len(self.recent_mids) >= 5:
                diffs = np.diff(np.array(self.recent_mids))
                vol = np.std(diffs)
                # Scale offset: higher vol -> tighter spread, lower vol -> wider
                vol_adj = int(vol * 0.5)
                vol_adj = min(max(vol_adj, 0), 4)
            else:
                vol_adj = 0

            # Inventory‑aware price adjustment
            inv = api.position  # can be negative
            # If we are long, we want to sell at a higher price and buy cheaper
            # If short, buy higher and sell cheaper
            inv_factor = int(inv / 50)  # each 50 contracts shifts price by 1 tick

            # Compute raw bid/ask around the current best prices
            bid_price = int(best_bid) - self.min_offset - vol_adj - inv_factor
            ask_price = int(best_ask) + self.min_offset + vol_adj + inv_factor

            # Clip to allowed range
            bid_price = max(api.price_min, min(bid_price, api.price_max))
            ask_price = max(api.price_min, min(ask_price, api.price_max))

        # Determine how many new orders we can place (respect max_resting)
        resting = len(my_orders.order_id)
        slots_free = api.max_resting - resting
        if slots_free <= 0:
            return ops  # no room for new orders

        # Scale order size based on distance from target inventory
        position_error = self.target_position - api.position
        # Larger error => larger order, capped by qty_max and free slots
        scaled_qty = self.base_qty + int(abs(position_error) / 20)
        qty = min(scaled_qty, api.qty_max, slots_free)

        # Place buy and sell orders (avoid None)
        if bid_price is not None:
            ops.append(api.buy(bid_price, qty))
        if ask_price is not None:
            ops.append(api.sell(ask_price, qty))

        return ops
