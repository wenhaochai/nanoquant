"""3085-style: sizes 30/65/85 at 0/4/9, wider inventory, IOC only near bust.

Keep v580 micro/slow; invert size ladder; loosen k; no routine shed.
"""

import math


class Bot:
    def __init__(self, **args):
        self.micro = None
        self.slow = None
        self.last_mid = None
        self.var = 0.40
        self.q_bid = None
        self.q_ask = None
        self.noise = 8.0
        self.hit = 0

    def on_step(self, api):
        t = int(api.step)
        T = int(api.T)
        pos = int(api.position)
        pmin = int(api.price_min)
        pmax = int(api.price_max)
        qmax = int(api.qty_max)
        cash = int(api.cash)

        if self.micro is None:
            self.micro = float(api.fv0)
            self.slow = float(api.fv0)

        my = api.new_my_trades()
        if my.qty.size:
            sq = float((my.side.astype("int64") * my.qty.astype("int64")).sum())
            self.hit = 1 if sq > 0 else (-1 if sq < 0 else 0)
        else:
            self.hit = 0

        tr = api.new_trades()
        if tr.qty.size:
            qty = tr.qty.astype("int64")
            vol = float(qty.sum())
            if vol > 0.0:
                vwap = float((tr.price.astype("int64") * qty).sum()) / vol
                self.noise = 0.97 * self.noise + 0.03 * abs(vwap - self.micro)
                self.micro = 0.85 * self.micro + 0.15 * vwap

        others = api.book(k=12, exclude_mine=True)
        obb = int(others.bid_px[0]) if others.bid_px.size else None
        oba = int(others.ask_px[0]) if others.ask_px.size else None
        mid = None
        if obb is not None and oba is not None and oba > obb:
            bl = float(others.bid_lots[0])
            al = float(others.ask_lots[0])
            tot = bl + al
            mid = (oba * bl + obb * al) / tot if tot > 0.0 else 0.5 * (obb + oba)
        elif api.mid is not None:
            mid = float(api.mid)

        if mid is not None:
            if self.last_mid is not None:
                d = mid - self.last_mid
                self.var = 0.996 * self.var + 0.004 * d * d
            self.last_mid = mid
            self.micro = 0.55 * self.micro + 0.45 * mid
            self.slow = 0.9994 * self.slow + 0.0006 * mid

        self.micro = max(pmin + 6.0, min(pmax - 6.0, self.micro))
        self.slow = max(pmin + 6.0, min(pmax - 6.0, self.slow))

        remaining = max(1, T - t + 1)
        sig = max(0.45, min(1.15, math.sqrt(max(self.var, 0.14))))
        sig_fv = max(0.58, min(1.00, sig))
        rem_std = sig_fv * math.sqrt(max(remaining, 3500))
        mood_gap = abs(self.micro - self.slow)

        mark_long = min(self.micro, self.slow)
        mark_short = max(self.micro, self.slow)
        mark = mark_long if pos > 0 else (mark_short if pos < 0 else self.slow)
        equity = cash + pos * mark - abs(pos) * 0.30 * mood_gap
        buffer = max(3_000.0, equity - 40_000.0)
        hard = int(buffer / max(2.2 * rem_std + 0.4 * mood_gap + 50.0, 80.0))
        hard = max(24, min(680, hard))
        ramp = 40 + int(640 * min(1.0, t / 1400.0))
        max_pos = min(hard, ramp)

        inv_frac = min(1.0, abs(pos) / max(max_pos, 1))
        near_bust = equity < 52_000.0
        target = max(16, int(0.96 * max_pos))
        if equity < 62_000.0:
            target = min(target, 80)
        if near_bust:
            target = min(target, 12)

        fade = 0.08 * (self.micro - self.slow)
        fade = max(-2.5, min(2.5, fade))
        skew = 0.026 * pos
        if inv_frac > 0.50:
            skew += 0.020 * pos
        skew = max(-18.0, min(18.0, skew))
        center = self.micro - fade - skew

        half = 2.2 + 0.9 * max(0.0, sig - 0.55)
        if inv_frac > 0.60:
            half += 0.8 * (inv_frac - 0.60) / 0.40
        if near_bust:
            half += 1.8
        if t < 8:
            half = max(half, 28.0)
        half = max(2.0, min(8.0 if t >= 8 else 32.0, half))

        sm = max(0.75, min(1.25, self.noise / 8.0))
        raw_sz = (int(30 * sm), int(65 * sm), int(85 * sm))
        if t < 8:
            raw_sz = (80, 80, 40)
        if remaining < 250:
            raw_sz = (24, 28, 20)
        if near_bust:
            raw_sz = (10, 12, 8)

        bid_mult = 1.0
        ask_mult = 1.0
        if pos > 8:
            f = pos / max(max_pos, 1)
            bid_mult = max(0.12, 1.0 - 0.90 * f)
            ask_mult = 1.0 + min(0.45, 0.35 * f)
        elif pos < -8:
            f = (-pos) / max(max_pos, 1)
            ask_mult = max(0.12, 1.0 - 0.90 * f)
            bid_mult = 1.0 + min(0.45, 0.35 * f)
        tot = float(raw_sz[0] + raw_sz[1] + raw_sz[2])
        if tot > 0.0:
            room_bid = max(1.0, float(target - pos))
            room_ask = max(1.0, float(target + pos))
            if tot * bid_mult > room_bid:
                bid_mult = room_bid / tot
            if tot * ask_mult > room_ask:
                ask_mult = room_ask / tot

        allow_bid = pos < target and not (near_bust and pos > 4)
        allow_ask = pos > -target and not (near_bust and pos < -4)

        tgt_bid = int(math.floor(center - half))
        tgt_ask = int(math.ceil(center + half))
        if self.hit > 0:
            tgt_bid -= 1
        elif self.hit < 0:
            tgt_ask += 1

        if self.q_bid is None:
            self.q_bid, self.q_ask = tgt_bid, tgt_ask
        else:
            if tgt_bid <= self.q_bid - 1 or tgt_bid >= self.q_bid + 2:
                self.q_bid = tgt_bid
            if tgt_ask >= self.q_ask + 1 or tgt_ask <= self.q_ask - 2:
                self.q_ask = tgt_ask

        qb = max(pmin, min(pmax, self.q_bid))
        qa = max(pmin, min(pmax, self.q_ask))
        if qb >= qa:
            qb = min(qb, qa - 1)
            qa = max(qa, qb + 1)

        want = {}
        levels = (
            (qb, qa, raw_sz[0]),
            (qb - 4, qa + 4, raw_sz[1]),
            (qb - 9, qa + 9, raw_sz[2]),
        )
        for bp, ap, sz in levels:
            bp = max(pmin, min(pmax, int(bp)))
            ap = max(pmin, min(pmax, int(ap)))
            if allow_bid and bp < ap:
                q = int(max(1, min(qmax, round(sz * bid_mult))))
                want[(1, bp)] = want.get((1, bp), 0) + q
            if allow_ask and ap > bp:
                q = int(max(1, min(qmax, round(sz * ask_mult))))
                want[(-1, ap)] = want.get((-1, ap), 0) + q

        if want:
            bids = [p for (s, p) in want if s == 1]
            asks = [p for (s, p) in want if s == -1]
            if bids and asks:
                hb, la = max(bids), min(asks)
                if hb >= la:
                    for p in list(bids):
                        if p >= la:
                            want.pop((1, p), None)
                    for p in list(asks):
                        if p <= hb:
                            want.pop((-1, p), None)

        ops = []
        mine = api.my_orders()
        have = {}
        keep_id = {}
        for oid, side, price, left in zip(
            mine.order_id, mine.side, mine.price, mine.remaining
        ):
            key = (int(side), int(price))
            oid = int(oid)
            left = int(left)
            if key in want:
                have[key] = have.get(key, 0) + left
                keep_id.setdefault(key, []).append((oid, left))
            else:
                ops.append(("cancel", oid))

        for key, q_want in want.items():
            q_have = have.get(key, 0)
            if q_have > q_want + 8:
                extra = q_have - q_want
                for oid, left in keep_id.get(key, []):
                    if extra <= 0:
                        break
                    cut = min(left, extra)
                    new_q = left - cut
                    ops.append(("amend", oid, new_q) if new_q > 0 else ("cancel", oid))
                    extra -= cut
                    have[key] = have.get(key, 0) - cut

        agg = int(api.max_aggressive_lots)
        extra_tick = 6
        # IOC only when over hard cap or near bust, not routine target.
        shed = near_bust or abs(pos) > max_pos
        if shed and pos > target and others.bid_px.size and agg > 0:
            over = pos - target
            need = min(agg, qmax, max(8, over))
            px = int(others.bid_px[-1]) - extra_tick
            cum = 0
            for p, q in zip(others.bid_px, others.bid_lots):
                cum += int(q)
                px = int(p) - extra_tick
                if cum >= need:
                    break
            ops.append(("sell_ioc", max(pmin, px), int(need)))
        elif shed and pos < -target and others.ask_px.size and agg > 0:
            over = -target - pos
            need = min(agg, qmax, max(8, over))
            px = int(others.ask_px[-1]) + extra_tick
            cum = 0
            for p, q in zip(others.ask_px, others.ask_lots):
                cum += int(q)
                px = int(p) + extra_tick
                if cum >= need:
                    break
            ops.append(("buy_ioc", min(pmax, px), int(need)))

        best_ask = oba if oba is not None else pmax
        best_bid = obb if obb is not None else pmin
        for (side, price), n_want in want.items():
            missing = n_want - have.get((side, price), 0)
            if missing <= 0:
                continue
            missing = min(missing, qmax)
            if side == 1:
                if price >= best_ask:
                    continue
                ops.append(("buy", int(price), int(missing)))
            else:
                if price <= best_bid:
                    continue
                ops.append(("sell", int(price), int(missing)))

        return ops
