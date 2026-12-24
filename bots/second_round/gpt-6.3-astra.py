"""Online market making and short horizon trading."""
from collections import deque
from math import ceil, floor, sqrt
import numpy as np


def clip(x, bound):
    return max(-bound, min(bound, x))


def depth(px, qt):
    # Relative price to reach each depth.
    total = i = 0
    out = []
    for p,q in zip(px,qt):
        total += q
        while i < 4 and total >= (10,36,90,180)[i]:
            out.append(clip(p-px[0],7))
            i += 1
        if i==4: return out
    return out + [clip(px[-1]-px[0],7)]*(4-i)


class Bot:
    scales = (3,12,50,200,800)
    def __init__(self, **kwargs):
        self.hist = deque()
        self.signs = [0.]*5
        self.mid = None
        self.oldpos = 0
        self.last = self.dmid = self.imb = 0.
        self.impact = 1.65
        self.speed = 1.5
        self.still = 0.
        self.jumps = 0.
        self.danger = 0.

    def on_step(self, api):
        if self.mid is None:
            self.mid = api.fv0
            self.mids = [self.mid]*5
        b = api.book()
        mine = api.my_orders()
        tr = api.new_trades()
        sides = tr.side.tolist()
        qty = tr.qty.tolist()
        s = sides[-1] if sides else 0
        vol = sum(q*d for q,d in zip(qty,sides))
        if len(b.bid_px) and len(b.ask_px):
            bp, bq, ap, aq = b.bid_px.tolist(), b.bid_lots.tolist(), b.ask_px.tolist(), b.ask_lots.tolist()
            for d,p,r in zip(mine.side.tolist(),mine.price.tolist(),mine.remaining.tolist()):
                px,qt = (bp,bq) if d==1 else (ap,aq)
                i = px.index(p)
                qt[i] -= r
                if qt[i]==0:
                    px.pop(i)
                    qt.pop(i)
            if not bp: bp,bq = [round(self.mid-2)],[10]
            if not ap: ap,aq = [round(self.mid+2)],[10]
        else:
            bp,ap = [round(self.mid-2)],[round(self.mid+2)]
            bq = aq = [10]
        bid,ask = bp[0], ap[0]
        mid = self.mid + clip((bid+ask)*.5-self.mid,5)
        imb = [(u+v)*.5 for u,v in zip(depth(bp,bq),depth(ap,aq))]
        diff = mid-self.mid
        lastprice = int(tr.price[-1]) if sides else mid
        spr = clip(ask-bid-3,3)
        x = [s,clip(vol/20,2),clip(diff,3),*imb,
             (bq[0]-aq[0])/(bq[0]+aq[0]+10),
             clip(lastprice-mid,4),s*spr*.5,s*min(2,qty[-1]/12) if s else 0,
             s*(len(sides)>1),s*(vol*s<0),self.last,self.dmid,self.imb]
        # Likely NPC trades occur last and end inside a quote.
        if s:
            at_touch = lastprice==(ask if s>0 else bid)
            multi = len(sides)>1
            x.extend((s*at_touch, s*(qty[-1]>=32), s*(qty[-1]<=3),
                      s*(multi and sides[-2]!=s),s*(multi and sides[-2]==s and at_touch),
                      clip((lastprice-mid)-s*(ask-bid)*.5,3),clip(s*abs(diff),3),
                      s*min(2,abs(imb[1])),s*min(2,abs(imb[3]))))
        else:
            x.extend([0.]*9)
        x.extend((clip((bq[0]-aq[0])/70,2),clip((sum(bq)-sum(aq))/150,2),
                  (int(bq[0]<10)-int(aq[0]<10)), 
                  clip((api.position-self.oldpos)/40,2)))
        self.oldpos = api.position
        self.last,self.dmid,self.imb = s,diff,imb[1]
        for i,h in enumerate(self.scales):
            x.extend((clip(self.signs[i]/sqrt(h),3),clip((mid-self.mids[i])/sqrt(h),3)))
            self.signs[i] += s-self.signs[i]/h
            self.mids[i] += (mid-self.mids[i])/h
        self.mid = mid
        x = np.array(x)
        if not self.hist:
            prior = np.zeros(len(x))
            prior[:7] = [1.15,.12,-.24,.25,.15,.15,.05]
            self.a = np.eye(len(x))*500
            self.c = self.a@prior
            self.w = prior
        self.hist.append((mid,x))
        if len(self.hist)>22:
            future = .25*self.hist[4][0]+.35*self.hist[10][0]+.2*self.hist[16][0]+.20*mid
            m,u = self.hist.popleft()
            if u[0]:
                self.impact += (clip((future-m)*float(u[0]),14)-self.impact)/min(3000,350+api.step)
            self.a += np.outer(u,u)
            self.c += u*(future-m)
            if api.step%64==0:
                self.w = np.linalg.solve(self.a,self.c)
        self.speed += (min(5,abs(mid-self.mids[2])*.25)-self.speed)/500
        self.still += ((diff==0)-self.still)/100
        self.jumps += (max(0,abs(diff)-2)**2-self.jumps)/150
        self.danger = max(self.danger*.997, min(1,max(0,(abs(mid-self.mids[1])-19)/14)),
                          min(1,max(0,(self.still-.81)*8)),min(1,max(0,(self.jumps-.42)*2)))
        pred = mid+clip(float(x@self.w),6)
        pos = api.position
        equity = api.cash+pos*mid
        scale = min(1.25,max(.22,(equity-47000)/61000))
        scale *= 1-.8*self.danger
        limit = int(600*scale)
        fv = pred - pos*.00165/scale
        width = 2.22+clip((self.speed-1.15)*.38+(self.impact-1.5)*.75,.78)+self.danger
        bid,ask = round(fv-width),round(fv+width)
        edge = .18+.42*self.danger
        take_bid,take_ask = floor(fv-edge),ceil(fv+edge)
        ops = []
        lot = min(api.qty_max,int(60-44*self.danger))
        buy = min(lot,limit-pos)
        sell = min(lot,limit+pos)
        for oid,d,p,q in zip(mine.order_id,mine.side,mine.price,mine.remaining):
            if d==1 and p==bid and buy>=q: buy-=int(q)
            elif d==-1 and p==ask and sell>=q: sell-=int(q)
            else: ops.append(api.cancel(oid))
        if pos<limit-lot and ap[0]<=take_bid:
            ops.append(api.buy_ioc(take_bid,min(api.qty_max,limit-pos-lot)))
        if pos>lot-limit and bp[0]>=take_ask:
            ops.append(api.sell_ioc(take_ask,min(api.qty_max,limit+pos-lot)))
        if buy>0: ops.append(api.buy(bid,buy))
        if sell>0: ops.append(api.sell(ask,sell))
        return ops
