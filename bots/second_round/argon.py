import math


class Bot:
    def __init__(self, **args):
        self.m_hat = 1000.0
        self.m_slow = 1000.0
        self.f_hat = 1000.0
        self.flow_ema = 0.0
        self.trend_vol = 1.10
        self.q_ema = 10.0
        self.initialized = False
        self.last_buy_px = -1000
        self.last_buy_step = -100
        self.last_sell_px = 10000
        self.last_sell_step = -100

    def on_step(self, api):
        b = api.book()
        my = api.my_orders()
        tr = api.new_trades()
        mt = api.new_my_trades()
        pos = api.position
        step = api.step

        for i in range(len(mt.price)):
            p = int(mt.price[i])
            if mt.side[i] == 1:
                if step > self.last_buy_step or p > self.last_buy_px:
                    self.last_buy_px = p
                self.last_buy_step = step
            else:
                if step > self.last_sell_step or p < self.last_sell_px:
                    self.last_sell_px = p
                self.last_sell_step = step

        my_bids = {}
        my_asks = {}
        my_bid_lots = {}
        my_ask_lots = {}
        for i in range(len(my.order_id)):
            oid = int(my.order_id[i])
            px = int(my.price[i])
            rem = int(my.remaining[i])
            if my.side[i] == 1:
                my_bids[oid] = (px, rem)
                my_bid_lots[px] = my_bid_lots.get(px, 0) + rem
            else:
                my_asks[oid] = (px, rem)
                my_ask_lots[px] = my_ask_lots.get(px, 0) + rem

        ob_bid = None
        sb_px = 0.0
        sb_wt = 0.0
        nb = 0
        for i in range(len(b.bid_px)):
            px = int(b.bid_px[i])
            lots = int(b.bid_lots[i]) - my_bid_lots.get(px, 0)
            if lots > 0:
                if ob_bid is None:
                    ob_bid = px
                if nb < 6:
                    w = float(min(lots, 35))
                    sb_px += px * w
                    sb_wt += w
                    nb += 1
            if nb >= 6 and ob_bid is not None:
                break

        ob_ask = None
        sa_px = 0.0
        sa_wt = 0.0
        na = 0
        for i in range(len(b.ask_px)):
            px = int(b.ask_px[i])
            lots = int(b.ask_lots[i]) - my_ask_lots.get(px, 0)
            if lots > 0:
                if ob_ask is None:
                    ob_ask = px
                if na < 6:
                    w = float(min(lots, 35))
                    sa_px += px * w
                    sa_wt += w
                    na += 1
            if na >= 6 and ob_ask is not None:
                break

        if ob_bid is None:
            ob_bid = int(round(self.m_hat)) - 2
        if ob_ask is None:
            ob_ask = int(round(self.m_hat)) + 2
        if ob_ask <= ob_bid:
            ob_ask = ob_bid + 2

        ntr = len(tr.price)
        npc_sign = 0
        npc_qty = 0
        first_px = None
        last_px = None
        if ntr > 0:
            npc_sign = int(tr.side[ntr - 1])
            last_px = float(tr.price[ntr - 1])
            idx = ntr - 1
            npc_qty = int(tr.qty[idx])
            while idx > 0 and tr.side[idx - 1] == npc_sign:
                idx -= 1
                npc_qty += int(tr.qty[idx])
            first_px = int(tr.price[idx])
            self.q_ema = 0.995 * self.q_ema + 0.005 * min(100, npc_qty)

        pre_bid = ob_bid
        pre_ask = ob_ask
        if npc_sign == 1 and first_px is not None:
            if ob_bid < first_px < pre_ask:
                pre_ask = first_px
        elif npc_sign == -1 and first_px is not None:
            if pre_bid < first_px < ob_ask:
                pre_bid = first_px

        pre_mid = 0.5 * (pre_bid + pre_ask)
        if sb_wt > 0.0 and sa_wt > 0.0:
            deep_mid = 0.5 * (sb_px / sb_wt + sa_px / sa_wt)
        else:
            deep_mid = pre_mid
        book_mid = 0.6 * pre_mid + 0.4 * deep_mid

        if not self.initialized:
            self.m_hat = book_mid
            self.m_slow = book_mid
            self.f_hat = book_mid
            self.initialized = True
        else:
            self.flow_ema = 0.90 * self.flow_ema + 0.10 * npc_sign
            if ntr > 0:
                inno_m = npc_sign - math.tanh((self.m_hat - last_px) / 22.0)
                step_k = 0.58 + 0.30 * abs(self.flow_ema)
                self.m_hat += step_k * inno_m
                diff = book_mid - self.m_hat
                if diff * npc_sign > 0:
                    c_diff = max(-4.0, min(4.0, diff))
                    self.m_hat += 0.14 * c_diff
                else:
                    c_diff = max(-2.5, min(2.5, diff))
                    self.m_hat += 0.04 * c_diff
            else:
                c_diff = max(-3.0, min(3.0, book_mid - self.m_hat))
                self.m_hat += 0.12 * c_diff

            self.m_slow = 0.96 * self.m_slow + 0.04 * self.m_hat
            self.trend_vol = 0.992 * self.trend_vol + 0.008 * abs(self.m_hat - self.m_slow)
            self.f_hat = 0.998 * self.f_hat + 0.002 * self.m_hat

        rev_pull = max(-0.6, min(0.6, 0.06 * (self.f_hat - self.m_hat)))
        fair = self.m_hat + 0.55 * self.flow_ema + rev_pull

        inv_skew = pos * 0.045 + pos * abs(pos) * 0.00035
        res = fair - inv_skew

        base_sp = 1.42 + 0.50 * max(0.0, self.trend_vol - 1.15)
        bid_sp = base_sp + 1.00 * max(0.0, -self.flow_ema - 0.22)
        ask_sp = base_sp + 1.00 * max(0.0, self.flow_ema - 0.22)

        bid0 = int(math.floor(res - bid_sp))
        ask0 = int(math.ceil(res + ask_sp))
        if ask0 < bid0 + 2:
            mid_i = int(round(res))
            bid0 = mid_i - 1
            ask0 = mid_i + 1

        # Round-trip profit guard: don't immediately reverse at a loss within 2 steps
        if step - self.last_sell_step <= 2 and pos >= -35:
            if bid0 >= self.last_sell_px:
                bid0 = self.last_sell_px - 1
        if step - self.last_buy_step <= 2 and pos <= 35:
            if ask0 <= self.last_buy_px:
                ask0 = self.last_buy_px + 1

        if bid0 >= ob_ask:
            bid0 = ob_ask - 1
        if ask0 <= ob_bid:
            ask0 = ob_bid + 1
        if ask0 <= bid0:
            ask0 = bid0 + 1

        q_scale = max(0.80, min(1.40, self.q_ema / 10.0))
        base_q0 = int(round(14 * q_scale))
        base_q1 = int(round(16 * q_scale))
        base_q2 = int(round(20 * q_scale))
        base_q3 = int(round(16 * q_scale))

        max_pos = 100
        bid_targets = {}
        ask_targets = {}

        if pos < max_pos:
            scale_b = max(0.0, 1.0 - max(0, pos) / 75.0)
            q0 = int(round(base_q0 * scale_b)) if pos < 35 else 0
            q1 = int(round(base_q1 * max(0.25, scale_b)))
            q2 = int(round(base_q2 * max(0.35, scale_b)))
            q3 = base_q3 if (pos <= 15 and self.q_ema > 11.0) else 0
            if pos < 0:
                q0 = min(36, base_q0 + (-pos) // 2)
            if q0 >= 2 and bid0 >= 0:
                bid_targets[bid0] = q0
            if q1 >= 2 and bid0 - 1 >= 0:
                bid_targets[bid0 - 1] = q1
            if q2 >= 2 and bid0 - 3 >= 0:
                bid_targets[bid0 - 3] = q2
            if q3 >= 2 and bid0 - 5 >= 0:
                bid_targets[bid0 - 5] = q3

        if pos > -max_pos:
            scale_a = max(0.0, 1.0 - max(0, -pos) / 75.0)
            q0 = int(round(base_q0 * scale_a)) if pos > -35 else 0
            q1 = int(round(base_q1 * max(0.25, scale_a)))
            q2 = int(round(base_q2 * max(0.35, scale_a)))
            q3 = base_q3 if (pos >= -15 and self.q_ema > 11.0) else 0
            if pos > 0:
                q0 = min(36, base_q0 + pos // 2)
            if q0 >= 2 and ask0 <= 2000:
                ask_targets[ask0] = q0
            if q1 >= 2 and ask0 + 1 <= 2000:
                ask_targets[ask0 + 1] = q1
            if q2 >= 2 and ask0 + 3 <= 2000:
                ask_targets[ask0 + 3] = q2
            if q3 >= 2 and ask0 + 5 <= 2000:
                ask_targets[ask0 + 5] = q3

        ops = []
        kept_bid_px = set()
        for oid, (px, rem) in my_bids.items():
            if px in bid_targets and px not in kept_bid_px:
                tgt = bid_targets[px]
                if rem < 4 and tgt >= 8:
                    ops.append(api.cancel(oid))
                elif rem > tgt + 6:
                    ops.append(api.amend(oid, tgt))
                    kept_bid_px.add(px)
                else:
                    kept_bid_px.add(px)
            else:
                ops.append(api.cancel(oid))

        for px, tgt in bid_targets.items():
            if px not in kept_bid_px:
                ops.append(api.buy(px, tgt))

        kept_ask_px = set()
        for oid, (px, rem) in my_asks.items():
            if px in ask_targets and px not in kept_ask_px:
                tgt = ask_targets[px]
                if rem < 4 and tgt >= 8:
                    ops.append(api.cancel(oid))
                elif rem > tgt + 6:
                    ops.append(api.amend(oid, tgt))
                    kept_ask_px.add(px)
                else:
                    kept_ask_px.add(px)
            else:
                ops.append(api.cancel(oid))

        for px, tgt in ask_targets.items():
            if px not in kept_ask_px:
                ops.append(api.sell(px, tgt))

        return ops
