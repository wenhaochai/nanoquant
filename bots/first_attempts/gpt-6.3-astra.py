import numpy as np
"""Trading contest bot."""
from math import exp, sqrt, erf


def clip(x, lo, hi):
    return min(hi, max(lo, x))


class Bot:
    def __init__(self, **kwargs):
        self.c = None
        self.n = 1
        self.base = 0
        self.inv = 0
        self.scale = 35.
        self.quiet = 0
        self.var = 150.
        self.prev = None

    def on_step(self, api):
        t = api.step
        if t == 1:
            self.c = int(api.fv0)
            self.slow = self.value = api.fv0
            self.active=0
            self.remaining=100 if t==1 else 0
            self.q=11.
            self.pvar=250.
            return [api.buy(self.c-211, 17),api.sell(self.c+211,17)]
        b = api.book()
        tr = api.new_trades()
        mine = api.my_orders()
        ops = [api.cancel(i) for i in mine.order_id.tolist()]
        if t == 2:
            bids = dict(zip(b.bid_px.tolist(),b.bid_lots.tolist()))
            asks = dict(zip(b.ask_px.tolist(),b.ask_lots.tolist()))
            self.n = max(1,bids.get(self.c-211,0)//17,asks.get(self.c+211,0)//17)
            self.base = min(api.n_seats-self.n,max(bids.get(self.c-3,0),asks.get(self.c+3,0))//10)
            self.group = self.n + self.base == api.n_seats
        old = self.c
        self.c = clip(old+sum(tr.side.tolist()),api.price_min+3,api.price_max-3)
        if self.group and self.base:
            # Identify remaining baseline liquidity at the previous center
            bids = dict(zip(b.bid_px.tolist(),b.bid_lots.tolist()))
            asks = dict(zip(b.ask_px.tolist(),b.ask_lots.tolist()))
            depth = max(bids.get(old-3,0),asks.get(old+3,0))
            if t==2: self.liquidity = self.base*10
            self.liquidity = max(.95*self.liquidity,depth)
            self.quiet = self.quiet+1 if depth==0 else 0
            if self.quiet<8:
                # Alternate one lot sweeps above/below the reference price.
                # For depleted books skip to the NPC pricing phase.
                if len(tr.side) and int(tr.qty[-1])>1:
                    side=int(tr.side[-1])
                    price=int(tr.price[-1])
                    self.value += 1.3*side*clip(1+side*(price-self.value)/40,.06,2.2)
                fair=round(self.value)
                d = 1 if self.c < fair else -1
                px = self.c+d*3
                q = min(api.max_aggressive_lots,10*self.base,10*round(self.liquidity/10+0.5))
                if d*api.position<450:
                    ops.extend([( 'buy_ioc' if d>0 else 'sell_ioc',px,1)]*q)
                elif d*api.position>=450:
                    ops.append(('sell_ioc' if d>0 else 'buy_ioc',self.c-d*3,q))
                if self.liquidity>23 and t<1350:
                    return ops
                if self.liquidity>12 and t<2000 and self.n>1:
                    return ops
            self.base=0
            self.inv=api.position if self.n==1 else 0
        if self.group:
            self.active+=1
            # Recognize continued baseline activity.
            if self.remaining and self.n<api.n_seats:
                if old-3 in b.bid_px or old+3 in b.ask_px:
                    self.remaining=60
                    d = 1 if self.c < self.value else -1
                    px = self.c+d*3
                    if d*api.position<500 and abs(self.value-self.c)<100:
                        ops.extend([('buy_ioc' if d>0 else 'sell_ioc',px,1)]*20)
                else:
                    self.remaining-=1
            else: self.remaining=0
            if self.prev:
                bid,ask = self.prev
                z = self.scale
                side = int(tr.side[-1]) if len(tr.side) else 0
                if side and int(tr.price[-1]) not in (bid,ask):
                    side=0
                a=(ask-self.value)/z
                g=(self.value-bid)/z
                pa=.5*(1-erf(a*.707107)); pb=.5*(1-erf(g*.707107))
                da=.39894*exp(-.5*a*a); db=.39894*exp(-.5*g*g)
                if side:
                    q=sum(tr.qty.tolist())
                    self.inv -= side*q
                    self.q+=min(.035,4/self.active)*(q-self.q)
                    score = da/max(.004,pa) if side>0 else -db/max(.004,pb)
                else:
                    score=(db-da)/max(.004,1-pa-pb)
                self.value+=2.1*score
                self.scale=clip(z+(.4 if self.active<900 else .125)*(abs(side)-pa-pb),20.,60.)
                self.slow+=.0027*(self.value-self.slow)
            if self.n==1:self.inv=api.position
            diff=clip(self.value-self.slow,-75,75)
            ref=self.value-.405*diff
            center=ref-clip(.0021*self.inv*10/self.q,-17,17)
            width=.78*self.scale
            bid=round(center-width); ask=round(center+width)
            self.prev=(bid,ask)
            size=min(api.qty_max,max(10,api.npc_max_lots//self.n))
            # Within-team equalization by varying size on each side
            pos=api.position-self.inv/self.n
            equity=api.cash+api.position*ref
            limit=clip((equity-api.bust_level)/100,450,4200)
            for d,p in ((1,bid),(-1,ask)):
                if d*api.position>limit or not api.price_min<=p<=api.price_max:continue
                qty=size
                if self.n>1:
                    qty=round(clip(size*(1-d*pos/260),2,api.qty_max))
                ops.append(api.buy(p,qty) if d==1 else api.sell(p,qty))
            return ops
        if t==2:
            self.mid=self.fast=self.slow=self.sm=api.fv0
            self.hist=[]
            self.xx=np.zeros((5,5))
            self.xy=np.zeros(5)
            self.coeffs=[.5,.16,.0,.65,.0]
            self.prior=np.diag([22000,48000,26000,3500,29000])
            self.prhs=self.prior@self.coeffs
            self.sp=5.
            self.med=api.fv0
        side=int(tr.side[-1]) if len(tr.side) else 0
        old=self.mid
        mid=api.mid or self.mid
        # Limit the influence of abrupt gaps and runaway quotes.
        mid=clip(mid,self.slow-88,self.slow+88)
        self.mid+=clip(mid-self.mid,-6,6)
        if api.mid is not None:self.sp+=.025*(clip(api.best_ask-api.best_bid,1,20)-self.sp)
        self.fast+=1.75*side+.037*clip(self.mid-self.fast,-30,30)
        self.slow+=.003*(self.fast-self.slow)
        self.sm+=.045*(self.mid-self.sm)
        self.med+=.012*(self.fast-self.med)
        x=self.fast-self.mid
        y=self.slow-self.mid
        u=self.mid-self.sm
        z=(x,y,u,side,self.med-self.mid)
        self.hist.append((self.mid,z))
        if t%20==0 and t>120:
            batch=self.hist[-100:-80]
            X=np.array([v for m,v in batch])
            Y=np.array([self.hist[-20+i][0]-m for i,(m,v) in enumerate(batch)])
            Y=Y.clip(-35,35)
            self.hist=self.hist[-100:]
            self.xx=.993*self.xx+X.T@X
            self.xy=.993*self.xy+X.T@Y
            self.coeffs=np.linalg.solve(self.xx+self.prior,self.xy+self.prhs).tolist()
        pred=sum(i*j for i,j in zip(z,self.coeffs))
        # Mix the learned drift with a structural forecast. Disregard
        # extrapolations when order flow disagrees with the book.
        anchor=.59*self.fast+.41*self.slow
        ref=self.mid+.58*clip(pred,-14,14)+.42*(anchor-self.mid+.65*side)
        ref=clip(ref,anchor-10,anchor+10)
        pos=api.position
        equity=api.cash+pos*anchor
        lim=clip((equity-api.bust_level)/115,75,750)
        center=ref-.0055*pos*max(1,500/lim)
        off=clip(self.sp*.55,2.35,6)
        qty=min(api.qty_max,round(clip(lim/10,6,40)))
        bid=round(center-off); ask=round(center+off)
        if pos<lim and api.price_min<=bid<=api.price_max:ops.append(api.buy(bid,qty))
        if pos>-lim and api.price_min<=ask<=api.price_max:ops.append(api.sell(ask,qty))
        return ops
