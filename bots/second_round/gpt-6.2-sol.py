"""Online book and trade forecasting with risk-limited liquidity provision."""
from collections import deque
from math import sqrt, floor, ceil, exp, erf, log1p
import numpy as np

class Regression:
    def __init__(self, horizon, n):
        self.h=horizon
        self.queue=deque()
        self.cov=np.eye(n)*180.
        self.rhs=np.zeros(n)
        self.beta=np.zeros(n)
        self.relax=.99945 if horizon<50 else .99973

    def predict(self, step, feature, raw, future):
        self.queue.append((step,feature,raw))
        if self.queue[0][0]+self.h<=step:
            _,x,y=self.queue.popleft()
            self.cov*=self.relax
            self.rhs*=self.relax
            self.cov+=np.outer(x,x)
            self.rhs+=x*max(-52.,min(52.,future-y))
            if step%20==0:
                self.cov.flat[::len(x)+1]+=(1.-self.relax)*20.*60.
                self.beta=np.linalg.solve(self.cov,self.rhs)
        return float(feature @ self.beta)

class Bot:
    def __init__(self):
        self.raw=None
        self.spread=10.
        self.vol=3.
        self.q=10.
        self.prev_flow=self.fastflow=self.slowflow=0.
        self.imbalance=0.
        self.peak=0.
        self.fastm=Regression(25,16)
        self.slowm=Regression(125,16)
        self.gate=deque()
        self.edges=[0.,0.]
        self.evidence=[0.,0.]


    def on_step(self,api):
        t=api.step
        pos=api.position
        if self.raw is None:
            self.raw=self.fast=self.slow=self.ref=self.very=float(api.fv0)
            self.prev_bid=self.prev_ask=self.raw
        mine=api.my_orders()
        own={int(d):(int(i),int(p),int(q),int(a)) for i,d,p,q,a in
              zip(mine.order_id,mine.side,mine.price,mine.remaining,mine.lots_ahead)}
        book=api.book(k=10)
        bids,asks=[],[]
        for d,ps,zs,out in ((1,book.bid_px,book.bid_lots,bids),(-1,book.ask_px,book.ask_lots,asks)):
            o=own.get(d)
            for p,z in zip(ps,zs):
                p,z=int(p),int(z)
                if o and p==o[1]: z-=o[2]
                if z: out.append((p,z))
        b = bids[0][0] if bids else None
        a = asks[0][0] if asks else None
        if b is None or a is None:
            return [('cancel',int(i)) for i in mine.order_id]
        raw = .5*(a+b)
        width = a-b
        width0=self.spread
        self.spread += .01*(min(44.,width)-self.spread)
        self.vol += .025*(min(25.,abs(raw-self.fast))-self.vol)
        flow=impact=0.
        tr=api.new_trades()
        if len(tr.price):
            p,d=int(tr.price[-1]),int(tr.side[-1])
            other=api.best_ask if d>0 else api.best_bid
            if other is None or d*(other-p)>=0:
                flow=d
                q=min(45,int(tr.qty[-1]))
                impact=d*log1p(q/5.)
                self.q+=.01*(1.4*q-self.q)
        self.fastflow+=.15*(flow-self.fastflow)
        self.slowflow+=.022*(flow-self.slowflow)
        bz,az=bids[0][1],asks[0][1]
        deepbid=sum(q*exp((p-b)/4.5) for p,q in bids[:4])
        deepask=sum(q*exp((a-p)/4.5) for p,q in asks[:4])
        imb=(deepbid-deepask)/(deepbid+deepask+10.)
        self.imbalance+=.15*(imb-self.imbalance)
        down = min(b-self.prev_bid,0)
        up = max(a-self.prev_ask,0)
        scale=max(4.,self.vol+2.)
        x=np.array([1., flow, impact, self.fastflow, self.slowflow, self.prev_flow,
                    max(-3.,min(3.,(raw-self.raw)/scale)), max(-2.,min(2.,(raw-self.fast)/scale)),
                    max(-2.5,min(2.5,(raw-self.slow)/(2.*scale))),
                    max(-3.,min(3.,(self.slow-self.very)/(3.*scale))),
                    imb, self.imbalance, max(-6,min(6,up+down))/4.,
                    log1p(bz/10.)-log1p(az/10.),
                    max(-1.5,min(2.,(width-width0)/(2.5*scale))),
                    imb*min(2.,width/10.)])
        self.ref+=.14*max(-20.,min(20.,raw-self.ref))
        self.fast+=.10*max(-32.,min(32.,raw-self.fast))
        self.slow+=.017*max(-54.,min(54.,raw-self.slow))
        self.very+=.004*(self.slow-self.very)
        self.prev_bid,self.prev_ask,self.prev_flow,self.raw=b,a,flow,raw
        p1=self.fastm.predict(t,x,raw,self.ref)
        p2=self.slowm.predict(t,x,raw,self.ref)
        # The regressions learn local quote response. The conservative filter
        # below controls how far the execution price may stray from consensus.
        anchor = raw + max(-34.,min(34.,.32*p1+.81*p2))
        anchor += .16*(self.slow-self.fast)
        anchor += .075*(self.very-self.slow)
        w0=(1.+t/140.)**-1.9
        anchor += w0*(api.fv0-anchor)
        while self.gate and self.gate[0][0]+125<=t:
            _,d,p,q=self.gate.popleft()
            k=int(d<0)
            v=max(-25.,min(25.,d*(self.ref-p)))
            rate=min(.028,.00105*q)
            self.edges[k]+=rate*(v-self.edges[k])
            self.evidence[k]+=rate*(1.-self.evidence[k])
        fill=api.new_my_trades()
        for d,p,q in zip(fill.side,fill.price,fill.qty):
            self.gate.append((t,int(d),int(p),int(q)))
        e = api.cash+pos*(.66*anchor+.34*self.slow)
        self.peak = max(self.peak*.999985,e)
        safety=max(0.,min(1.,(e-max(.951*api.initial_cash,.895*self.peak))/(.050*api.initial_cash)))
        cap=int((405+min(330,max(0.,(e-api.initial_cash)*.011)))*safety)
        fair=anchor-pos*(.038+.038*(1.-safety))
        ops=[]
        orders=[]
        for d,levels,opp in ((1,bids,a),(-1,asks,b)):
            o=own.get(d)
            reducing=d*pos<0
            edge = (6.2 + .27*scale + .12*max(0.,width-width0))
            if t<300: edge*=.60+.40*t/300.
            edge+=.20*max(0.,d*(anchor-self.slow)-7.)
            k=int(d<0)
            edge+=self.evidence[k]*max(0.,1.4-self.edges[k])*.70
            if reducing:
                edge*=.79
                if abs(pos)>cap+30:
                    edge-=2.
            elif t>430 and p1*d < -1.2 and p2*d<1.8:
                edge+=2.3
            qty=min(api.qty_max,max(0,cap-d*pos), 48 if not reducing else 71)
            limit=fair-d*edge
            if d*(limit-opp)>1. and qty:
                return [('cancel',it[0]) for it in own.values()]+[('buy_ioc' if d>0 else 'sell_ioc',opp,min(qty,api.max_aggressive_lots))]
            if d*(limit-opp)>=0:
                limit=opp-d*api.tick
            p0=floor(limit) if d>0 else ceil(limit)
            it=depth=0
            best,pick=.16,None
            for j in range(17 if qty else 0):
                p=p0-d*j*api.tick
                if not api.price_min<=p<=api.price_max: break
                while it<len(levels) and d*(levels[it][0]-p)>0:
                    depth+=levels[it][1]; it+=1
                if depth>5*self.q:break
                if o and p==o[1]:a0=o[3]
                elif it<len(levels) and p==levels[it][0]:a0=levels[it][1]
                else:a0=0
                g=(d*(fair-p)-edge+.6)*exp(-(depth+a0)/self.q)*(.5+.5*erf(d*(p-self.fast-14.*self.slowflow)/46.))
                if g>best:best,pick=g,p
            if o and o[1]!=pick:ops.append(('cancel',o[0]))
            if pick is not None:
                if not o or o[1]!=pick:orders.append(('buy' if d>0 else 'sell',pick,qty))
                elif o[2]>qty:ops.append(('amend',o[0],qty))
        return ops+orders
