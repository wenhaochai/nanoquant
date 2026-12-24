
import math

_INV_SQRT2 = 0.7071067811865475
_INV_SQRT2PI = 0.3989422804014327


def _ndtr(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z * _INV_SQRT2))


def _mills_pos(z: float) -> float:
    if z > 5.0:
        return z + 1.0 / z
    if z < -5.0:
        return 0.0
    phi = math.exp(-0.5 * z * z) * _INV_SQRT2PI
    surv = 0.5 * math.erfc(z * _INV_SQRT2)
    return phi / max(surv, 1e-12)


def _mills_interval(z_lo: float, z_hi: float) -> float:
    if z_lo < -6.0 and z_hi > 6.0:
        return 0.0
    if z_lo < -6.0:
        return -_mills_pos(-z_hi)
    if z_hi > 6.0:
        return _mills_pos(z_lo)
    if z_hi <= z_lo + 1e-6:
        return 0.5 * (z_lo + z_hi)
    phi_lo = math.exp(-0.5 * z_lo * z_lo) * _INV_SQRT2PI
    phi_hi = math.exp(-0.5 * z_hi * z_hi) * _INV_SQRT2PI
    prob = _ndtr(z_hi) - _ndtr(z_lo)
    if prob < 1e-9:
        return 0.5 * (z_lo + z_hi)
    return (phi_lo - phi_hi) / prob


class Bot:
    SIG_QTY = 7
    DEEP_QTY = 13
    TAIL_QTY = 19

    def __init__(self, **args):
        self.est = None
        self.f_hat = None
        self.m_hat = 0.0
        self.sigma_v = 34.0
        self.last_bid = -1
        self.last_ask = -1

    def _is_clone_level(self, lots_i: int, cnt_i: int, dist: float) -> bool:
        if dist < 1.5 or cnt_i <= 0:
            return False
        rem = lots_i - cnt_i * self.SIG_QTY
        if rem < 0:
            return False
        return (rem % 6 == 0) and (rem // 6 <= 2 * cnt_i)

    def on_step(self, api):
        if self.est is None:
            self.est = float(api.fv0)
            self.f_hat = float(api.fv0)

        if api.step > 1:
            tr = api.new_trades()
            b = self.last_bid
            a = self.last_ask
            sv = self.sigma_v
            has_tr = len(tr.side) > 0
            if b > 0 and a > 0 and (a - b) >= 12:
                p_notrade = max(0.01, min(0.99, _ndtr((a - self.est) / sv) - _ndtr((b - self.est) / sv)))
                p_trade = 1.0 - p_notrade
                traded = 1.0 if has_tr else 0.0
                sv += 0.025 * (traded - p_trade) * sv
                self.sigma_v = max(20.0, min(58.0, sv))
                sv = self.sigma_v

            self.m_hat *= 0.9965
            if has_tr:
                net_side = int(tr.side.sum())
                if net_side > 0:
                    hi = max(int(tr.price.max()), a if a > 0 else 0)
                    score = _mills_pos((hi - self.est) / sv)
                elif net_side < 0:
                    lo = min(int(tr.price.min()), b if b > 0 else 2000)
                    score = -_mills_pos((self.est - lo) / sv)
                else:
                    score = 0.0
                self.est += 2.2 * score
                self.f_hat += 1.05 * score
                self.m_hat += 1.15 * score
            else:
                z_lo = (b - self.est) / sv if b > 0 else -10.0
                z_hi = (a - self.est) / sv if a > 0 else 10.0
                score = _mills_interval(z_lo, z_hi)
                self.est += 1.8 * score
                self.f_hat += 0.95 * score
                self.m_hat += 0.85 * score
            self.f_hat += 0.002 * (self.est - self.f_hat)

        pos = api.position
        # Blend fast V-mean (self.est) and fundamental FV (self.f_hat) for inventory reservation price:
        # Also scale risk aversion up near end of day or if equity is low
        eq_est = api.cash + pos * self.f_hat
        risk_mult = 1.0
        if eq_est < 55000.0:
            risk_mult = 2.5
        elif eq_est < 75000.0:
            risk_mult = 1.5
        if api.T - api.step < 2500:
            risk_mult *= 1.4

        r = (0.75 * self.est + 0.25 * self.f_hat) - (0.08 * risk_mult) * pos
        other = api.book(exclude_mine=True)

        ext_bid = None
        for px, lots, cnt in zip(other.bid_px, other.bid_lots, other.bid_orders):
            px_i, lots_i, cnt_i = int(px), int(lots), int(cnt)
            if self._is_clone_level(lots_i, cnt_i, self.est - px_i):
                continue
            ext_bid = px_i
            break

        ext_ask = None
        for px, lots, cnt in zip(other.ask_px, other.ask_lots, other.ask_orders):
            px_i, lots_i, cnt_i = int(px), int(lots), int(cnt)
            if self._is_clone_level(lots_i, cnt_i, px_i - self.est):
                continue
            ext_ask = px_i
            break

        # Scale monopoly spread with online sigma_v (around 0.68 * sigma_v, ~22 when sigma_v=32.5)
        mono_edge = max(16.0, min(32.0, 0.68 * self.sigma_v))
        bid_p = int(round(r - mono_edge))
        ask_p = int(round(r + mono_edge))

        if ext_bid is not None and ext_bid >= bid_p:
            if ext_bid + 1 <= r - 2.0 and pos < 60:
                bid_p = ext_bid + 1
            elif ext_bid <= r - 2.0:
                bid_p = ext_bid

        if ext_ask is not None and ext_ask <= ask_p:
            if ext_ask - 1 >= r + 2.0 and pos > -60:
                ask_p = ext_ask - 1
            elif ext_ask >= r + 2.0:
                ask_p = ext_ask

        if ask_p <= bid_p:
            mid_p = int(round(r))
            bid_p = mid_p - 1
            ask_p = mid_p + 1

        bid_p = max(api.price_min, min(api.price_max - 1, bid_p))
        ask_p = max(bid_p + 1, min(api.price_max, ask_p))

        lots1 = min(self.SIG_QTY, api.qty_max)
        lots2 = min(self.DEEP_QTY, api.qty_max)
        lots3 = min(self.TAIL_QTY, api.qty_max)
        max_pos = 160 if eq_est > 60000.0 else 80
        want = {}
        if pos < max_pos:
            want[(api.BUY, bid_p)] = lots1
            if ext_bid is not None and bid_p >= ext_bid and pos < max_pos // 2:
                bid_p2 = max(api.price_min, bid_p - 1)
                if bid_p2 < bid_p:
                    want[(api.BUY, bid_p2)] = lots2
            else:
                bid_p2 = max(api.price_min, min(bid_p - 8, int(round(r - 1.45 * mono_edge))))
                if bid_p2 < bid_p and pos < max_pos - 30:
                    want[(api.BUY, bid_p2)] = lots2
            bid_p3 = max(api.price_min, min(bid_p2 - 12, int(round(r - 2.15 * mono_edge))))
            if bid_p3 < bid_p2 and pos < max_pos - 60:
                want[(api.BUY, bid_p3)] = lots3
        if pos > -max_pos:
            want[(api.SELL, ask_p)] = lots1
            if ext_ask is not None and ask_p <= ext_ask and pos > -(max_pos // 2):
                ask_p2 = min(api.price_max, ask_p + 1)
                if ask_p2 > ask_p:
                    want[(api.SELL, ask_p2)] = lots2
            else:
                ask_p2 = min(api.price_max, max(ask_p + 8, int(round(r + 1.45 * mono_edge))))
                if ask_p2 > ask_p and pos > -(max_pos - 30):
                    want[(api.SELL, ask_p2)] = lots2
            ask_p3 = min(api.price_max, max(ask_p2 + 12, int(round(r + 2.15 * mono_edge))))
            if ask_p3 > ask_p2 and pos > -(max_pos - 60):
                want[(api.SELL, ask_p3)] = lots3

        ops = []
        have = {}
        mine = api.my_orders()
        for oid, side, price, left in zip(mine.order_id, mine.side, mine.price, mine.remaining):
            key = (int(side), int(price))
            if key in want and int(left) == want[key]:
                have[key] = have.get(key, 0) + int(left)
            else:
                ops.append(api.cancel(int(oid)))
        for (side, price), n in want.items():
            missing = n - have.get((side, price), 0)
            if missing > 0:
                ops.append(api.buy(price, missing) if side == api.BUY else api.sell(price, missing))

        all_bids = [p for (s, p) in want if s == api.BUY]
        if len(other.bid_px) > 0:
            all_bids.append(int(other.bid_px[0]))
        all_asks = [p for (s, p) in want if s == api.SELL]
        if len(other.ask_px) > 0:
            all_asks.append(int(other.ask_px[0]))
        self.last_bid = max(all_bids) if all_bids else -1
        self.last_ask = min(all_asks) if all_asks else -1
        return ops
