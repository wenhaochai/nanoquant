"""Market maker: two-state (F, mood) filter, ladder around NPC value, fade inventory.

NPCs value the contract at FV + s·z + b·h·m. Settlement is FV. We estimate F
(the martingale) and V ≈ F+b m (what the book/trades are quoting), rest a
ladder around V with more size on the FV-profitable side, and IOC anything
that crosses F by a few ticks (mood-chasers).
"""

from __future__ import annotations

import math


class Bot:
    SIG = 0.75
    B0 = 18.0
    RHO = 0.9955
    Q_M = 1.0 - RHO * RHO
    R_TRADE = 70.0
    R_MID = 110.0
    DF_CLIP = 1.6

    OFF = (2, 5, 10, 18, 28, 42)
    LOT = (22, 16, 12, 10, 8, 6)
    MAX_POS = 100
    HARD_POS = 150

    def __init__(self, **args):
        self.F = None
        self.M = 0.0
        self.B = self.B0
        self.P00 = 20.0
        self.P01 = 0.0
        self.P11 = 1.0
        self.v = None
        self.ok = False
        self.pmin = 0
        self.pmax = 2000
        self.qmax = 100
        self.T = 30000
        self.bust = 25000
        self.buy = 1
        self.sell = -1
        self.agg = 100
        self.cash0 = 100000.0
        self.sig_hat = 0.75
        self.n_obs = 0
        self.dF_ema = 0.0

    def _setup(self, api):
        self.pmin = int(api.price_min)
        self.pmax = int(api.price_max)
        self.qmax = int(api.qty_max)
        self.T = int(api.T)
        self.bust = int(api.bust_level)
        self.buy = int(api.BUY)
        self.sell = int(api.SELL)
        self.agg = int(api.max_aggressive_lots)
        self.cash0 = float(api.initial_cash)
        if self.F is None:
            self.F = float(api.fv0)
            self.v = float(api.fv0)
        self.ok = True

    def _px(self, x):
        if x < self.pmin:
            return self.pmin
        if x > self.pmax:
            return self.pmax
        return int(x)

    def _predict(self):
        self.M *= self.RHO
        self.P00 += self.sig_hat * self.sig_hat
        self.P01 *= self.RHO
        self.P11 = self.RHO * self.RHO * self.P11 + self.Q_M
        if self.P00 < 1.0:
            self.P00 = 1.0
        if self.P11 < 0.1:
            self.P11 = 0.1
        if self.P00 * self.P11 - self.P01 * self.P01 < 0.05:
            self.P01 *= 0.5

    def _update(self, y, R):
        B = self.B
        S = self.P00 + 2.0 * B * self.P01 + B * B * self.P11 + R
        if S < 1e-6:
            return
        K0 = (self.P00 + B * self.P01) / S
        K1 = (self.P01 + B * self.P11) / S
        inn = y - (self.F + B * self.M)
        if inn > 60.0:
            inn = 60.0
        elif inn < -60.0:
            inn = -60.0
        dF_raw = K0 * inn
        clip = self.DF_CLIP
        if abs(self.M) > 3.0 and inn * self.M > 0.0:
            clip = 2.4
        dF = dF_raw
        if dF > clip:
            dF = clip
        elif dF < -clip:
            dF = -clip
        scale = 1.0
        if abs(dF_raw) > 1e-9:
            scale = dF / dF_raw
            if scale < 0.0:
                scale = 0.0
            elif scale > 1.0:
                scale = 1.0
        K0s = K0 * scale
        K1s = K1
        self.F += dF
        self.M += K1s * inn
        HP0 = self.P00 + B * self.P01
        HP1 = self.P01 + B * self.P11
        self.P00 -= K0s * HP0
        self.P01 -= K0s * HP1
        self.P11 -= K1s * HP1
        if self.P00 < 5.0:
            self.P00 = 5.0
        if self.M > 2.2 and inn > 4.0:
            bump = 0.16 if abs(self.M) > 3.0 else 0.05
            self.B = min(30.0, self.B + bump)
        elif self.M < -2.2 and inn < -4.0:
            bump = 0.16 if abs(self.M) > 3.0 else 0.05
            self.B = min(30.0, self.B + bump)
        elif abs(self.M) < 0.25:
            self.B = max(12.0, self.B - 0.002)
        if self.M > 4.0:
            self.M = 4.0
        elif self.M < -4.0:
            self.M = -4.0
        if self.F < self.pmin + 10:
            self.F = float(self.pmin + 10)
        elif self.F > self.pmax - 10:
            self.F = float(self.pmax - 10)
        self.sig_hat = 0.997 * self.sig_hat + 0.003 * min(1.3, abs(dF_raw))
        self.sig_hat = min(1.05, max(0.55, self.sig_hat))
        self.dF_ema = 0.994 * self.dF_ema + 0.006 * dF

    def _observe(self, api):
        tr = api.new_trades()
        n = len(tr.qty)
        implied = None
        tot = 0
        net = 0
        if n:
            vw = 0
            for p, q, s in zip(tr.price, tr.qty, tr.side):
                p = int(p)
                q = int(q)
                s = int(s)
                net += s * q
                tot += q
                vw += p * q
            if tot:
                implied = vw / float(tot)
            self.v += 0.35 * math.tanh(net / 16.0)
            if implied is not None:
                a = 0.32 if tot >= 6 else 0.16
                self.v = (1.0 - a) * self.v + a * implied

        ob = api.book(k=6, exclude_mine=True)
        micro = None
        if len(ob.bid_px) and len(ob.ask_px):
            bb = int(ob.bid_px[0])
            ba = int(ob.ask_px[0])
            bq = max(int(ob.bid_lots[0]), 1)
            aq = max(int(ob.ask_lots[0]), 1)
            if ba >= bb:
                micro = (ba * bq + bb * aq) / float(bq + aq)
                spr = ba - bb
                if spr <= 20:
                    a = 0.20 if spr <= 6 else 0.10
                    self.v = (1.0 - a) * self.v + a * micro
        elif api.mid is not None:
            micro = float(api.mid)
            self.v = 0.93 * self.v + 0.07 * micro

        self.v = min(max(self.v, self.pmin + 10.0), self.pmax - 10.0)
        raw = implied if implied is not None else micro
        if raw is None:
            raw = self.v
        self._predict()
        if implied is not None:
            self._update(raw, self.R_TRADE)
        elif micro is not None:
            self._update(raw, self.R_MID)
        else:
            self._update(raw, 180.0)

        slow = self.F + self.B * self.M
        self.v = 0.62 * self.v + 0.38 * slow
        self.n_obs += 1
        return ob

    def _cap(self, api, rem, pos):
        eq = float(api.cash) + float(pos) * self.F
        buffer = 12000.0
        room = eq - (self.bust + buffer)
        if room < 4000.0:
            return 8
        rem_std = self.sig_hat * math.sqrt(max(float(rem), 25.0))
        k = 3.6
        cap = room / (k * rem_std)
        if eq > 1.4 * self.cash0:
            cap *= 1.15
        if eq < 0.7 * self.cash0:
            cap *= 0.65
        cap = min(self.MAX_POS, cap, self.HARD_POS)
        if rem < 600:
            cap = min(cap, 40)
        if rem < 180:
            cap = min(cap, 18)
        return max(8, int(cap))

    def _skew(self, pos, rem, cap):
        tau = 50.0 + 0.006 * min(rem, 12000)
        ara = 3.0 / max(self.cash0, 1.0)
        s = pos * ara * (self.sig_hat ** 2) * tau * 2.4
        s += 0.16 * pos
        if cap > 0 and abs(pos) > 0.5 * cap:
            s += math.copysign(6.0 * (abs(pos) / cap - 0.5), pos)
        if rem < 280:
            s += 0.22 * pos
        return s

    def _ladder(self, pos, cap, rem, skew):
        F = self.F
        V = self.v
        prem = V - F
        tilt = 0.55 * prem
        if tilt > 12.0:
            tilt = 12.0
        elif tilt < -12.0:
            tilt = -12.0
        res = V - tilt - skew
        mom = 10.0 * math.tanh(self.dF_ema / 0.35)
        res += mom

        sd = math.sqrt(max(self.P00, 1.0))
        widen = 0
        if sd > 14:
            widen = 1
        if rem < 350:
            widen += 1

        long_f = min(1.0, max(0.0, pos / float(max(cap, 1))))
        short_f = min(1.0, max(0.0, -pos / float(max(cap, 1))))

        sell_boost = 1.0
        buy_boost = 1.0
        if prem > 3.0:
            sell_boost = 1.0 + min(0.55, 0.04 * prem)
            buy_boost = 1.0 - min(0.45, 0.03 * prem)
        elif prem < -3.0:
            buy_boost = 1.0 + min(0.55, 0.04 * (-prem))
            sell_boost = 1.0 - min(0.45, 0.03 * (-prem))

        want = {}

        def add(side, px, qty):
            if qty <= 0:
                return
            if px < self.pmin or px > self.pmax:
                return
            key = (side, int(px))
            n = want.get(key, 0) + int(qty)
            if n > self.qmax:
                n = self.qmax
            want[key] = n

        allow_buy = pos < cap - 1
        allow_sell = pos > -cap + 1
        if rem < 160:
            if pos > 4:
                allow_buy = False
            elif pos < -4:
                allow_sell = False

        for off, lot in zip(self.OFF, self.LOT):
            offw = off + widen
            bpx = int(math.floor(res - offw))
            apx = int(math.ceil(res + offw))
            if bpx >= apx:
                apx = bpx + 1
            if bpx > int(math.floor(F)) + 1:
                bpx = int(math.floor(F)) + 1
            if apx < int(math.ceil(F)) - 1:
                apx = int(math.ceil(F)) - 1
            qb = int(lot * buy_boost * (1.0 - 0.9 * long_f))
            qa = int(lot * sell_boost * (1.0 - 0.9 * short_f))
            if rem < 220:
                qb = int(0.6 * qb)
                qa = int(0.6 * qa)
            if allow_buy:
                add(self.buy, bpx, qb)
            if allow_sell:
                add(self.sell, apx, qa)

        max_buy = max(0, cap - pos)
        max_sell = max(0, cap + pos)
        buys = sorted((k for k in want if k[0] == self.buy), key=lambda k: -k[1])
        sells = sorted((k for k in want if k[0] == self.sell), key=lambda k: k[1])
        acc = 0
        for k in buys:
            if acc >= max_buy:
                want[k] = 0
                continue
            w = want[k]
            if acc + w > max_buy:
                w = max_buy - acc
                want[k] = w
            acc += w
        acc = 0
        for k in sells:
            if acc >= max_sell:
                want[k] = 0
                continue
            w = want[k]
            if acc + w > max_sell:
                w = max_sell - acc
                want[k] = w
            acc += w
        return {k: v for k, v in want.items() if v > 0}

    def _take(self, api, ob, pos, cap, rem):
        ops = []
        if rem < 50 or ob is None:
            return ops
        sd = math.sqrt(max(self.P00, 1.0))
        edge = 4.5 + 0.55 * max(0.0, sd - 4.0)
        if rem < 400:
            edge += 2.0
        if self.n_obs < 40:
            edge += 3.0
        fv = self.F
        room_b = cap - pos
        room_s = cap + pos
        used = 0
        if room_b > 2 and len(ob.ask_px):
            for p, q in zip(ob.ask_px, ob.ask_lots):
                p = int(p)
                if p > fv - edge:
                    break
                want = int(q)
                if want > room_b:
                    want = room_b
                if want > self.qmax:
                    want = self.qmax
                if want > self.agg - used:
                    want = self.agg - used
                if want > 80:
                    want = 80
                if want <= 0:
                    break
                ops.append(api.buy_ioc(p, want))
                used += want
                room_b -= want
        if room_s > 2 and len(ob.bid_px):
            for p, q in zip(ob.bid_px, ob.bid_lots):
                p = int(p)
                if p < fv + edge:
                    break
                want = int(q)
                if want > room_s:
                    want = room_s
                if want > self.qmax:
                    want = self.qmax
                if want > self.agg - used:
                    want = self.agg - used
                if want > 80:
                    want = 80
                if want <= 0:
                    break
                ops.append(api.sell_ioc(p, want))
                used += want
                room_s -= want
        return ops

    def _reconcile(self, api, want):
        ops = []
        have = {}
        mine = api.my_orders()
        leftover = []
        for oid, side, price, left, ahead in zip(
            mine.order_id, mine.side, mine.price, mine.remaining, mine.lots_ahead
        ):
            key = (int(side), int(price))
            oid = int(oid)
            left = int(left)
            ahead = int(ahead)
            if key in want:
                need = want[key]
                got = have.get(key, 0)
                if got >= need:
                    leftover.append((oid, key[0], key[1], left, ahead))
                    continue
                if got + left > need:
                    keep = need - got
                    if keep <= 0:
                        ops.append(api.cancel(oid))
                    else:
                        ops.append(api.amend(oid, keep))
                        have[key] = got + keep
                else:
                    have[key] = got + left
            else:
                leftover.append((oid, key[0], key[1], left, ahead))

        claimed = set(have)
        for oid, side, price, left, ahead in leftover:
            kept = False
            for d in (-1, 1):
                key = (side, price + d)
                if key in want and key not in claimed:
                    need = want[key]
                    got = have.get(key, 0)
                    if got < need and ahead <= 8:
                        keep = need - got
                        if keep > left:
                            keep = left
                        if keep <= 0:
                            break
                        if keep < left:
                            ops.append(api.amend(oid, keep))
                        have[key] = got + keep
                        claimed.add(key)
                        kept = True
                        break
            if not kept:
                ops.append(api.cancel(oid))

        for key, n in want.items():
            missing = n - have.get(key, 0)
            if missing > 0:
                if missing > self.qmax:
                    missing = self.qmax
                side, price = key
                price = self._px(price)
                if side == self.buy:
                    ops.append(api.buy(price, missing))
                else:
                    ops.append(api.sell(price, missing))
        if len(ops) > 170:
            ops = ops[:170]
        return ops

    def on_step(self, api):
        if not self.ok:
            self._setup(api)
        rem = self.T - int(api.step) + 1
        if rem < 1:
            rem = 1
        ob = self._observe(api)
        pos = int(api.position)
        cap = self._cap(api, rem, pos)
        skew = self._skew(pos, rem, cap)
        want = self._ladder(pos, cap, rem, skew)
        ops = self._take(api, ob, pos, cap, rem)
        ops.extend(self._reconcile(api, want))
        return ops
