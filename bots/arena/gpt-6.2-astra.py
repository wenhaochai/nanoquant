"""Filter censored valuations from trades and standing quotes, separating persistent value from sentiment.
Learn price responses at several horizons from past order flow and price levels.
Quote competing and deeper liquidity, with position limits and inventory-dependent reservation prices.
"""
import math
import numpy as np
from scipy.special import ndtr


class Bot:
    drift_gain = 0.2
    slip = 1.1
    join_edge = .9
    passive = 2.4
    maker_lean=.8
    anticipation=1.
    soft=1.
    qsize = 32
    spread = 0.9
    lean = 0.0044
    pred_weight = 0.94
    max_inv = 1400
    def __init__(self, **args):
        self.f = None
        self.horizons = (8, 40, 160)
        self.qbar = 12.
        self.spread_avg = 5.

    def init_day(self,api):
        self.f = self.ref = self.prev_mid = self.midavg = self.priceavg = self.medavg = self.longavg = float(api.fv0)
        self.m = 0.
        self.ff, self.fm, self.mm = 0., 0., 360.
        self.flow8 = self.flow40 = self.imb4 = 0.
        self.numfeat = k = 20
        self.horizons=(2,12,48,180)
        self.features=np.zeros((256,k)); self.mids=np.zeros(256)
        self.prior=np.zeros((4,k));self.prior[:,0]=(.1,.4,.72,.8); self.prior[:,1]=(.005,.025,.09,.30)
        self.prior[:,6]=(.12,.15,.15,.06)
        self.gram=np.repeat((np.eye(k)*500)[None,:,:],4,axis=0)
        self.cross=self.prior*500; self.coef=self.prior.copy()
        self.fore_err=np.ones(4)*4.; self.lastpred=np.zeros((256,4))
        self.lastqty=10.; self.lastsize=0; self.bshift=self.ashift=0.; self.upmove=1.; self.dnmove=1.
        self.bcount=self.acount=0.; self.prevbid=self.prevask=None
        # A small bank of approximate Bayesian filters spans the daily unknown
        # noise, persistence and volatility parameters. Predictive likelihood
        # weights are tempered because consecutive censored prints are correlated.
        # Condition on exponential herding strength by Gauss-Laguerre quadrature.
        # Within each node, both the state and its observation are Gaussian.
        self.h=np.array([.32254769,1.7457611,4.5366203,9.3950709])
        self.hw=np.array([.60315410,.35741869,.03888791,.00053929])
        params=[(sn,b,d,sig) for sn in (22.,32.,45.) for b in (12.,24.)
                for d,sig in ((280.,.62),(750.,.62),(280.,.9),(750.,.9))]
        sn,b,d,sig=np.array(params).T
        self.sn=sn; self.rho=1.-2./d;self.qf=sig**2;self.qm=b*b*(1.-self.rho**2)
        self.loc=np.full(len(b),float(api.fv0)); self.sent=np.zeros(len(b))
        self.vf=np.zeros(len(b));self.cov=np.zeros(len(b));self.vm=b*b
        self.lw=np.zeros(len(b));self.param_w=np.ones(len(b))/len(b)
        self.sqrtq=np.sqrt(self.qf);self.tau=1./(1.-self.rho)
        self.rho2=self.rho*self.rho;self.sn2=self.sn[:,None]**2;self.reg=np.eye(k)*160.
        self.nodes=np.arange(-20,21)*.19;self.grid_center=int(api.fv0)
        self.f_offsets=2*np.arange(-37,38);self.diffs=np.arange(-200,201)
        self.grid=np.zeros((75,41));self.grid[37]=np.exp(-.5*self.nodes**2);self.grid/=self.grid.sum()
        self.grid_cdf=None
        self.scale_b=b;self.beta_avg=17.;self.sigma=.75;self.persistence=260.; self.size_obs=0.; self.size_cnt=0.
        self.scale_vol=1.;self.flowerror=0.;self.flowbias=0.; self.noise=33.
        self.return_mean=0.;self.return_square=500.;self.last_mark=float(api.initial_cash)
        self.pace=0.;self.peak=api.initial_cash; self.budget=1.; self.position_avg=0.; self.peakslow=api.initial_cash
        self.poslast=0;self.variance=400.;self.tickpnl=2.;self.fast_alpha=0.
        self.front_gap=0.;self.front_turn=3.;self.prev_inventory=0
        self.avgcap=1.; self.jitter=0.; self.flow_ret=0.

    def grid_value(self,t,sg,px,size,bid,ask,beta):
        # Propagate the joint posterior, not just the first two conditional
        # moments. Both independent innovations are diffused on a regular
        # grid. Translate the value grid to follow the contract, keeping
        # sentiment coordinates fixed in standardized OU units.
        prob=self.grid; center=2*round(self.f/2.)
        delta=max(-35,min(35,(center-self.grid_center)//2))
        if delta:
            prob=np.roll(prob,-delta,axis=0)
            if delta>0:prob[-delta:]=1e-17
            else:prob[:-delta]=1e-17
            self.grid_center+=2*delta
        v=self.sigma**2/8.;post=prob*(1.-2*v);post[:-1]+=v*prob[1:];post[1:]+=v*prob[:-1]
        if t%32==1 or self.grid_cdf is None:
            rho=1.-1./self.persistence;dx=.19;shift=(rho-1.)*self.nodes/dx
            var=(1.-rho*rho)/dx**2
            up=np.clip((var+shift*shift+shift)*.5,0.,.48);dn=np.clip((var+shift*shift-shift)*.5,0.,.48)
            up[-1]=0.;dn[0]=0.;self.up=up;self.dn=dn;self.stay=1.-up-dn
            # Precompute P(V < quote) for each integer quote-minus-FV
            # difference and sentiment node. Integrate over exponential
            # herding with positive quadrature weights. Cache for 32 steps
            # since estimates of the daily parameters move slowly.
            u=(self.diffs[:,None,None]-self.nodes[None,:,None]*beta*self.h[None,None,:])/self.noise
            self.grid_cdf=ndtr(u)@self.hw
        prior=post*self.stay;prior[:,1:]+=post[:,:-1]*self.up[:-1];prior[:,:-1]+=post[:,1:]*self.dn[1:]
        values=self.grid_center+self.f_offsets
        def cdf(price):return self.grid_cdf[np.clip(int(price)+200-values,0,400)]
        if sg:
            at=cdf(px);survive=math.exp(-1./max(4.,self.qbar));out=.08 if (sg==1 and px<=bid or sg==-1 and px>=ask) else .003
            if sg>0:
                like=1.-at
                if size<100 and ask>px:like-=survive*(1.-cdf(ask))
            else:
                like=at
                if size<100 and bid<px:like=like-survive*cdf(bid)
        else:like=cdf(ask)-cdf(bid);out=.0003
        prob=prior*(like+out);prob/=max(1e-90,float(prob.sum()));self.grid=prob
        F=float(prob.sum(1)@values);sent=beta*self.nodes
        M=float(prob.sum(0)@(sent/(1.+.23*(sent/self.noise)**2)**.42))
        self.f+=0.86*max(-18.,min(18.,F-self.f));self.m+=0.86*max(-18.,min(18.,M-self.m))

    def update_value(self,api,tr,book):
        bid=float(book.bid_px[0]) if len(book.bid_px) else -1e5
        ask=float(book.ask_px[0]) if len(book.ask_px) else 1e5
        n=len(tr.side);sg=int(tr.side[-1]) if n else 0
        if sg:
            px=int(tr.price[-1]);size=int(tr.qty[-1]);last=px
            for i in range(n-2,max(-1,n-9),-1):
                v=int(tr.price[i]);q=int(tr.qty[i]);
                if int(tr.side[i])!=sg or (v-last)*sg>0 or size+q>100:break
                size+=q;last=v
            self.qbar+=.002*(min(65,size)-self.qbar)
        # Predicted joint distribution of the permanent and transient values.
        f=self.loc;m=self.sent*self.rho
        ff=self.vf+self.qf;fm=self.cov*self.rho;mm=self.vm*self.rho2+self.qm
        h=self.h;x=f[:,None]+m[:,None]*h
        df=ff[:,None]+fm[:,None]*h;dm=fm[:,None]+mm[:,None]*h
        sd=np.sqrt(np.maximum(200.,self.sn2+df+dm*h));df/=sd;dm/=sd
        if sg:
            # If the final level is exhausted, the valuation may have fallen
            # before the next level. The alternative, an exhausted market order,
            # has geometric hazard determined by typical incoming order size.
            a=(x-px)*sg/sd;np.clip(a,-8.,8.,out=a);pa=.39894228*np.exp(-.5*a*a)
            z=ndtr(a);one=sg*pa;two=-a*pa
            nextpx=ask if sg==1 else bid
            if size<100 and sg*(nextpx-px)>0:
                b=((x-nextpx)*sg/sd).clip(-10,10);pb=.39894228*np.exp(-.5*b*b)
                survival=math.exp(-1./max(4.,self.qbar))
                z-=survival*ndtr(b);one-=survival*sg*pb;two+=survival*b*pb
        else:
            a=((bid-x)/sd).clip(-10,10);b=((ask-x)/sd).clip(-10,10)
            pa=.39894228*np.exp(-.5*a*a);pb=.39894228*np.exp(-.5*b*b)
            z=ndtr(b)-ndtr(a);one=pa-pb;two=a*pa-b*pb
        mass=np.maximum(z@self.hw,1e-12)
        # Posterior moments averaged over the latent herding coefficient. A
        # small outlier component avoids overreaction to misassigned bot prints.
        outlier=.0003 if not sg else (.09 if sg==1 and px<=bid or sg==-1 and px>=ask else .006)
        mass+=outlier;weights=self.hw/mass[:,None];gain=one*weights
        dF=np.sum(gain*df,axis=1);dM=np.sum(gain*dm,axis=1)
        self.loc=f+dF;self.sent=m+dM
        curv=two*weights
        self.vf=np.maximum(.01,ff+np.sum(curv*df*df,axis=1)-dF*dF)
        self.vm=np.maximum(.01,mm+np.sum(curv*dm*dm,axis=1)-dM*dM)
        bound=.999*np.sqrt(self.vf*self.vm)
        self.cov=np.clip(fm+np.sum(curv*df*dm,axis=1)-dF*dM,-bound,bound)
        self.lw=.99992*self.lw+np.log(mass);self.lw-=np.max(self.lw)
        w=np.exp(.65*self.lw)+.0002;w/=w.sum();self.param_w=w
        self.f=float(w@self.loc)
        self.m=float(w@(self.sent/(1.+.23*(self.sent/self.sn)**2)**.42))
        self.sigma=float(w@self.sqrtq);self.noise=float(w@self.sn);self.persistence=float(w@self.tau)
        # After the opening, track the states supported by observations. Keep
        # a broad mixture during calibration; thereafter the daily parameters
        # stay fixed and extremely unlikely states contribute little.
        if api.step==5000:
            # Preserve the best hypothesis for each distinct observation-noise
            # scale as a guard against early concentration on the wrong scale.
            idx=set(np.argsort(self.lw)[-12:].tolist())
            for sdaily in (22.,32.,45.):
                subset=np.flatnonzero(self.sn==sdaily)
                if len(subset):idx.add(int(subset[np.argmax(self.lw[subset])]))
            keep=sorted(idx)
            self.scale_b=self.scale_b[keep]
            self.sn=self.sn[keep];self.rho=self.rho[keep];self.qf=self.qf[keep];self.qm=self.qm[keep]
            self.sqrtq=self.sqrtq[keep];self.tau=self.tau[keep];self.rho2=self.rho2[keep];self.sn2=self.sn2[keep]
            self.loc=self.loc[keep];self.sent=self.sent[keep];self.vf=self.vf[keep];self.vm=self.vm[keep]
            self.cov=self.cov[keep];self.lw=self.lw[keep];self.param_w=self.param_w[keep]
        self.beta_avg+=.002*(float(self.param_w@self.scale_b)-self.beta_avg)
        self.grid_value(api.step,sg,px if sg else 0,size if sg else 0,bid,ask,self.beta_avg)
        return sg

    def predict(self,api,tr,ext,sign):
        x=self.f+self.m
        bid=int(ext.bid_px[0]) if len(ext.bid_px) else None
        ask=int(ext.ask_px[0]) if len(ext.ask_px) else None
        if ask is not None and bid is not None:
            mid=(ask+bid)*.5
            # A lonely faraway level is not an informative quote.
            weight=min(1.,20./max(1,ask-bid))
            mid=weight*mid+(1-weight)*x
            spread=ask-bid
            imb=(int(ext.bid_lots[0])-int(ext.ask_lots[0]))/max(1,int(ext.bid_lots[0])+int(ext.ask_lots[0]))
        elif ask is not None: mid=min(x,ask-2); imb=-.6;spread=30
        elif bid is not None: mid=max(x,bid+2); imb=.6;spread=30
        else: mid=x; imb=0;spread=60
        mid=max(x-65,min(x+65,mid))
        # Estimate which parts of the visible touch survive until the next arrival.
        oldbid,oldask=self.prevbid,self.prevask
        db=0 if bid is None or oldbid is None else max(-15,min(15,bid-oldbid))
        da=0 if ask is None or oldask is None else max(-15,min(15,ask-oldask))
        self.prevbid,self.prevask=bid,ask
        self.bshift+=.018*(db-self.bshift); self.ashift+=.018*(da-self.ashift)
        self.bcount+=.014*((db!=0)-self.bcount); self.acount+=.014*((da!=0)-self.acount)
        self.upmove+=.015*(abs(db)-self.upmove);self.dnmove+=.015*(abs(da)-self.dnmove)
        # Depth-weighted centers distinguish a shallow stale touch from several
        # independently backed price levels.
        def depth(pxs,qs,default):
            if not len(pxs):return default
            remaining=100;total=0
            for px,q in zip(pxs[:5],qs[:5]):
                take=min(remaining,int(q));total+=int(px)*take;remaining-=take
                if not remaining:break
            return total/(100-remaining)
        bd=depth(ext.bid_px,ext.bid_lots,mid-3); ad=depth(ext.ask_px,ext.ask_lots,mid+3)
        dep=(bd+ad)*.5
        self.jitter+=.012*(min(15.,abs(mid-self.prev_mid))-self.jitter)
        if sign:
            qty=int(tr.qty[-1]); self.lastsize=qty
        else:self.lastsize=0
        self.spread_avg+=.02*(min(100,spread)-self.spread_avg)
        self.midavg+=.18*(mid-self.midavg); self.medavg+=.023*(mid-self.medavg)
        self.longavg+=.003*(mid-self.longavg)
        self.flow8+=.16*(sign-self.flow8); self.flow40+=.032*(sign-self.flow40)
        self.imb4+=.35*(imb-self.imb4)
        if sign:self.priceavg+=.18*(int(tr.price[-1])-self.priceavg)
        t=api.step;j=t%256
        feat=np.array([x-mid,self.f-x,self.midavg-mid,self.medavg-mid,self.longavg-mid,self.priceavg-mid,sign*3.,self.flow8*8.,self.flow40*12.,imb*3.,self.imb4*4.,mid-self.prev_mid,dep-mid,(0. if not sign else int(tr.price[-1])-mid),db,da, self.bshift*6,self.ashift*6,sign*min(4.,self.lastsize/8.),(imb*(min(16.,spread)-2.))]).clip(-70,70)
        self.prev_mid=mid
        for i,h in enumerate(self.horizons):
            if t<=h:continue
            prev=(t-h)%256
            delta=mid-self.mids[prev]
            self.fore_err[i]+=.001*(min(80.,abs(mid-self.lastpred[prev,i]))-self.fore_err[i])
            if t%8==0:
                x0=self.features[prev]
                self.gram[i]*=0.99880036; self.cross[i]*=0.99880036
                self.gram[i]+=np.outer(x0,x0)*2; self.cross[i]+=x0*2*max(-100.,min(100.,delta))
                if t%64==0: self.coef[i]=np.linalg.solve(self.gram[i]+self.reg,self.cross[i]+160*self.prior[i])
        self.features[j]=feat;self.mids[j]=mid
        preds=self.coef@feat + mid;self.lastpred[j]=preds
        instant,short,medium,long=preds.tolist()
        w=self.pred_weight*min(1.,18./max(1.,self.spread_avg))
        # Prevent the learned quote-to-quote dynamics feeding back on themselves
        # in sparse or unstable books. Trust the observed flow in this regime.
        anchor=.84*x+.16*self.f
        hpred=.05*instant+.25*short+.6*medium+.1*long
        lim=9.+.35*abs(self.m)
        hpred=max(anchor-lim,min(anchor+lim,hpred))
        fair=w*hpred+(1-w)*anchor
        # Upcoming touch estimate: a partial move toward the shortest forecast.
        self.forecast=(instant,short,medium,long)
        self.nextmove=max(-4.,min(4.,instant-mid))
        return fair,bid,ask,mid

    def reservation(self, api, mid, fair, lean, pos, cap, late):
        # A directional block can be acquired immediately, but liquidation
        # takes time. Discount alpha already captured by a short-horizon move.
        # Inventory parked for a sustained dislocation is charged a separate,
        # slower holding cost than transient order-flow inventory.
        drift=self.nextmove
        return fair-lean*(pos+.35*self.position_avg)+self.drift_gain*drift

    def on_step(self,api):
        if self.f is None: self.init_day(api)
        tr=api.new_trades(); book=api.book(); ext=api.book(exclude_mine=True)
        sign=self.update_value(api,tr,book)
        fair,bid,ask,mid=self.predict(api,tr,ext,sign)
        pos=api.position
        wealth=api.cash+pos*self.f
        # Scale exposure with capital. Protect the start of day and trim risk
        # when the mid is extraordinarily far from order-flow valuations.
        # Size risk from conservative marked capital, not from cash. The
        # drawdown cushion is smaller after a loss, before calibration, or
        # when the market is far from the independently filtered valuation.
        mark=.6*self.f+.4*mid
        wealth=api.cash+pos*mark
        pnl=max(-7000.,min(7000.,wealth-self.last_mark));self.last_mark=wealth
        self.return_mean+=.00075*(pnl-self.return_mean)
        self.return_square+=.00075*(pnl*pnl-self.return_square)
        # Risk-adjusted realized profitability determines how hard to compete
        # for directional inventory. In poor regimes, continue competing for
        # NPC fills and let inventory turn over, rather than stopping trading.
        # Estimate income excluding the movement of previously acquired
        # inventory. It is less noisy than raw changes in marked wealth.
        previous=getattr(self,'oldmark',mark)
        edge=pnl-self.poslast*(mark-previous);self.poslast=pos;self.oldmark=mark
        self.tickpnl+=.0006*(max(-900.,min(900.,edge))-self.tickpnl)
        t=api.step
        local_edge=self.return_mean/(.6+math.sqrt(self.return_square/1600.))
        long_edge=(wealth-api.initial_cash)/max(4000.,t)/4.
        self.pace=max(0.,min(1.,.22+.31*local_edge+.34*long_edge))
        self.peakslow=max(wealth,self.peakslow*.99996)
        self.peak=max(wealth,self.peak)
        reserve=max(.80*api.initial_cash,.54*self.peak,.68*self.peakslow)
        cushion=max(0.,wealth-reserve)
        warm=.40+.60*min(1.,api.step/1200)
        scale=min(3.4,max(.06,cushion/(.30*api.initial_cash)))*warm
        cap=min(int(self.max_inv*max(.06,scale)**.65), max(40,int(cushion/(30.+.9*abs(self.m)))))
        strength=self.pace
        lean=(.0058+.0055*(1.-strength))/scale**.4
        cap=min(cap,round((650+750*strength)*min(2.,scale**.5)))
        self.position_avg+=.017*(pos-self.position_avg)
        # Favor fundamental value rather than a future quote into settlement.
        late=max(0.,1.-(api.T-api.step)/240.)
        fair+=late*(self.f-fair)
        inst,short,med,long=self.forecast
        fast=.69*inst+.31*short
        base=self.f+.84*self.m;fast=max(base-13.,min(base+13.,fast))
        fair+=(1.-late)*(.43*(fast-fair)+.33*(self.f-fair))
        # Use the post-arrival midpoint to price a round trip. Carry inventory
        # toward fundamental value, but don't charge long-term holding risk
        # on a small block likely to turn over before sentiment changes.
        near=.89*inst+.11*short
        bound=max(9.,min(29.,4.+2.2*self.spread_avg))
        near=max(base-bound,min(base+bound,near))
        conviction=(self.f-near)/max(.7,self.sigma)
        target=max(-.66*cap,min(.66*cap,conviction*0.8*min(78.,44.*scale**.35)))
        window=150*min(1.65,scale**.38)*(1.-.83*late)
        displacement=pos-target
        excess=math.copysign(max(0.,abs(displacement)-window),displacement)
        invcost=0.0018*displacement+.014*excess/max(.5,scale**.4)
        center=near+(0.08+.88*late)*(self.f-near)
        band=center-invcost
        slow=self.reservation(api,mid,fair,lean,pos,cap,late)
        # Both short-term mark accuracy and long-run inventory risk matter.
        # Use short-term trading more heavily on liquid, well-tracked books.
        quality=max(0.,min(1.,1.25-.27*self.fore_err[0]-.04*max(0.,self.spread_avg-4.)))
        # When turnover has not earned enough to support more risk, bring
        # the short-horizon target back toward the longer-horizon valuation.
        caution=max(0.,min(1.,(1.-strength)*1.3+.30*(1.-min(1.,cushion/25000.))))
        quality*=1.-.80*caution
        res=band+(.28+.42*(1.-quality))*(slow-band)
        takeres=band+(.12+.30*(1.-quality))*(slow-band)
        # Only risk much capital on a fill when both resale at the near
        # price and slower inventory valuation support it. A small leading
        # clip competes, the rest receives a price concession.
        spread_rate=max(-1.,min(1.,self.tickpnl/6.))
        confidence=max(0.,min(1.,.50+.32*spread_rate+.22*strength))
        caution=max(caution,1.-confidence)
        quick=(.86*inst+.14*short);quick=max(base-bound,min(base+bound,quick))
        # If the counterparty can observe our quote before submitting their
        # order, charge an additional concession on the tail of a large lot.
        adverse=.32+.41*self.jitter+.65*caution
        # Quoting both sides behind a dense book is seldom worthwhile. Use an
        # expected incremental spread capture, accounting for rival depth,
        # uncertainty over touch movement, and inventory cost of fills.
        want={}; mine=api.my_orders()
        priority={}
        for side,price,qty,ahead in zip(mine.side,mine.price,mine.remaining,mine.lots_ahead):
            key=(int(side),int(price));priority[key]=min(priority.get(key,100000),int(ahead))
        # Send IOC for stale opposite quotes separately, so an aggressive limit
        # does not rest at a bad price when the target quote is cancelled.
        tape_px=int(tr.price[-1]) if sign else 0
        # A bid/ask response anchored to the last sweep does not jump
        # twice because a thin opposite quote disappears. Discount large
        # prints where the terminal execution is far from the initial fill.
        anchor_px=tape_px
        if sign:
            used=0;first=tape_px
            for si,z,q in zip(tr.side[::-1],tr.price[::-1],tr.qty[::-1]):
                z=int(z);q=int(q)
                if int(si)!=sign or used+q>api.npc_max_lots or sign*(z-first)>0:break
                first=z;used+=q
            anchor_px=.25*tape_px+.75*first
        # Smooth inventory demand, before integer tick rounding. Do not
        # force repeated flips of side when forecasts differ by a small tick.
        pressure=.53*(res-quick)+.47*(takeres-quick)
        self.front_gap+=.12*(max(-9.,min(9.,pressure))-self.front_gap)
        self.front_turn+=.0017*(min(120,abs(pos-self.prev_inventory))-self.front_turn)
        self.prev_inventory=pos
        # Estimate the likelihood our present front would actually receive
        # the next marketable lot. Track separate sides to distinguish a
        # growing inventory from a genuine loss of competitiveness.
        active_ops=[]
        for s,pxs,lots,chg,mv in ((1,ext.bid_px,ext.bid_lots,self.bcount,self.upmove),(-1,ext.ask_px,ext.ask_lots,self.acount,self.dnmove)):
            capacity=round(1.2*cap)-s*pos
            if capacity<=0:continue
            risk_fraction=min(1.,max(.015,cushion/15000.))
            # Position limits alone cannot stop repeated small losses at high
            # turnover. Bound new risk per order as the cash cushion shrinks.
            throttle=int(max(1.,api.qty_max*risk_fraction))
            if s*pos<0:throttle=max(throttle,min(api.qty_max,-s*pos))
            avail=min(api.qty_max,capacity,throttle)
            top=int(pxs[0]) if len(pxs) else None
            opp=ask if s==1 else bid
            r=s*res
            lo=api.price_min if s==1 else -api.price_max; hi=api.price_max if s==1 else -api.price_min
            immediate_shift=s*self.nextmove
            # Split the valuation-based IOC price from the forecast of the
            # immediately executable touch. Query both stale and refreshed depth.
            # Reserve a block at the next tradable price; taper exposure on
            # the inventory-increasing side, even when the book is crossed.
            use=min(avail, max(0,int(1.35*(window+85.-s*displacement))))
            take=min(hi,math.floor(s*takeres-(.23+.45*(1.-quality))-.30*(1.-strength)))
            if use and take>=lo:
                # Price each IOC tranche by the inventory level *after* the
                # fill, with a minimum round-trip return on the largest block.
                # Paying the spread is expensive compared with waiting for
                # the next liquidity arrival. Charge for that option on the
                # marginal block, less when we need to exit current inventory.
                need=max(0.,min(1.,-s*displacement/max(65.,window)))
                touchcost=max(.5,min(2.5,self.spread_avg*.40))
                waiting=0.42*touchcost*(1.-.82*need)*(.60+.40*caution)
                # Avoid crossing on a transitory signal unless the position
                # target or the longer reservation supports the trade.
                center=(1.-0.37)*takeres+0.37*slow
                first=max(1,min(use,round((0.58+.20*need)*use)))
                px1=min(hi,math.floor(s*center-.16-.24*caution-.38*waiting))
                px2=min(hi,math.floor(s*center-.64-0.5*waiting-.88*lean*(use-first*.5)))
                if px1>=lo:active_ops.append(api.buy_ioc(px1,first) if s==1 else api.sell_ioc(-px1,first))
                if use>first and px2>=lo:active_ops.append(api.buy_ioc(px2,use-first) if s==1 else api.sell_ioc(-px2,use-first))
                capacity-=use
            if capacity<=0:continue
            if opp is not None and take>=s*opp:r-=lean*use*.50*caution
            # A maker cannot cancel after other bots act. Charge adverse
            # selection when the short-term forecast is going against the order.
            r+=self.maker_lean*min(0.,immediate_shift)
            # Limit orders compete for the arrival after all quotes have been
            # updated. A fast predictable next-price move is reflected in the
            # expected competing touch, rather than quoting at a stale level.
            edge=.73
            limit=math.floor(r-edge)
            if opp is not None:limit=min(limit,s*opp-1)
            if limit<lo:continue
            limit=min(hi,limit)
            f=s*(self.f+self.m);sd=self.noise+.18*abs(self.m)
            # Gaussian monopoly optimum is ~.75 sigma away near the center.
            back=math.floor(min(r-1.,.59*r+.41*f-.75*sd))
            back=max(lo,min(limit,back))
            if top is None: p=back
            else:
                to=s*top
                best=-1.;p=back
                cands={back,limit,min(limit,to+1),min(limit,to+2),min(limit,to),min(limit,to+round(s*self.nextmove)+1)}
                levels=[(s*int(px),int(q)) for px,q in zip(pxs[:5],lots[:5])]
                for lp,lq in levels[1:]:cands.add(min(limit,lp+1))
                for px in cands:
                    if px<lo or px<back:continue
                    ahead=0
                    for lp,lq in levels:
                        if lp>px:ahead+=lq
                        elif lp==px:ahead+=min(lq,priority.get((s,s*px),lq))
                        else:break
                    adj=px-to-s*self.nextmove*.70
                    move=1./(1.+math.exp(max(-25.,min(25.,(.35-adj)/(.36+.45*min(5.,mv))))))
                    mix=min(.90,.18+.71*chg)
                    fill=(1.-mix)*math.exp(-min(15.,ahead/max(5.,self.qbar)))+mix*move
                    prob=.5*math.erfc((f-px)/(1.4142*sd))
                    score=(r-px)*fill*prob
                    if score>best:best=score;p=px
            if sign and abs(anchor_px-quick)<8 and self.spread_avg<8.5:
                # The swept side and the side opposite the sweep face
                # different queue renewal. Locate a reference rung in
                # trade-price coordinates before rounding to tradable ticks.
                concession=1.1 if s==-sign else 2.25
                gap=s*(res-quick);ref=s*anchor_px-concession+0.32*max(-3.,min(3.,gap))
                prior=round(ref);existing=priority.get((s,s*prior),10000)
                if existing<self.qbar*.6 and abs(ref-prior)<.47:ref+=.15*(prior-ref)
                ref=min(hi,ref,r+1.1-.60)
                if opp is not None:ref=min(ref,s*opp-1)
                if top is not None:ref=min(ref,s*top+2)
                oldp=p;w=0.73*max(.25,1.-.13*max(0.,self.spread_avg-4.))*(1.-late)
                p=max(lo,min(hi,p+max(-2,min(2,round(w*(ref-p))))))
            else:oldp=p
            # Allocate the scarce inside tick to the side with profitable
            # unmet inventory demand. Improving on both sides compresses the
            # whole market; require sufficient edge at the improved price.
            drive=s*(.67*self.front_gap+.33*pressure)
            if top is not None and opp is not None and self.spread_avg<10 and not late:
                # The likely refreshed queue is inferred in sweep coordinates.
                # Hitting a stale opposite touch is left to the separate IOC.
                anchor=(s*anchor_px-(1 if s==-sign else 2)) if sign else s*quick-1.45
                allowed=min(hi,s*opp-1,math.floor(r-0.45),math.floor(anchor+1.20))
                interest=max(0.,drive-.28)*0.85
                if s*displacement>window:interest*=.50
                ticks=min(1,math.floor(interest+.46))
                if ticks and p<allowed:p=min(allowed,p+ticks)
                # A cheap fill near the expected market center is more
                # valuable than simply reducing the unfavored side's spread.
                if drive< -1.65 and p>s*quick-2. and p>lo:p-=1
            # Limit passive size strictly when it could be picked off by
            # informed rivals, but cover large arrivals in a profitable spread.
            safeqty=int(min(100.,max(5.,2.2*self.qbar+2.2*max(0.,r-p))))
            if cushion<10000: safeqty=min(safeqty,max(1,int(cushion/450)))
            safeqty=min(100,max(1,int(safeqty*self.passive)))
            if top is not None and s*top-p>4 and opp is not None and s*opp-p<9:
                safeqty=max(1,int(safeqty*self.soft))
            safeqty=min(safeqty,max(1,int(1.2*(window+82.-s*displacement))))
            qty=min(safeqty,api.qty_max,capacity,throttle)
            total=min(capacity,throttle,api.qty_max,max(1,round(qty/8)*8))
            # Exponential NPC size makes its marginal fill probability fall
            # quickly. Price the tail for selection by other active traders.
            unattractive=max(0.,p-s*quick+.48*self.jitter+.6*caution)
            front=min(total,max(2,round(0.85*self.qbar/(.48+.7*unattractive))+round(0.05*total)))
            if s*pos<0 and s*(self.f-s*p)>2.:front=min(total,front+12)
            if p<=lo:front=total
            if p>oldp:front=min(front,max(2,round(0.8*self.qbar*(1.+min(1.,max(0.,r-p))))))
            # If the queue at the current rung is too thick to reach,
            # establish a small probe one tick in front. The original rung
            # remains in the ladder: improving a few lots shouldn't also
            # reprice our whole book or sacrifice all of its queue priority.
            scout=0
            if top is not None and opp is not None and self.spread_avg<11. and cushion>10000.:
                # Compare the queue share bought by each inside tick with the
                # spread it costs. Depth stays put on quiet tables; on moving
                # tables the expected share also depends on the next touch.
                def reach(level):
                    depth=0
                    for price,q in levels:
                        if price<level:break
                        depth+=q if price>level else min(q,priority.get((s,s*level),q))
                    queued=math.exp(-min(14.,depth/max(4.,self.qbar)))
                    z=level-to-.4-.63*s*self.nextmove
                    moving=.5+.5*z/(.67+.50*mv+abs(z))
                    return queued*(1.-.65*chg)+.65*chg*moving
                r0=reach(p);bestgain=0.;candidate=p
                hi_probe=min(p+2,s*opp-1,math.floor(r-0.24))
                if sign:hi_probe=min(hi_probe,round(s*anchor_px-(0 if s==-sign else 1)+.22*drive))
                for v in range(p+1,hi_probe+1):
                    # A queued lot at the old price can still capture the
                    # wider spread; only the incremental share pays for the tick.
                    g=(r-v)*reach(v)-(r-p)*r0*0.76
                    if g>bestgain:bestgain=g;candidate=v
                if candidate>p and s*displacement<window:
                    charge=0.25+.13*max(0.,candidate-s*quick)+.14*caution
                    amount=self.qbar*math.log1p(bestgain/charge)*0.55
                    scout=min(front,max(0,round(amount)))
                    if scout:want[s,s*candidate]=scout
            want[s,s*p]=max(0,front-scout)
            if front<total:
                step=min(8,max(1,round(2.0+.63*unattractive+lean*total*.5)))
                rear=max(lo,p-step);middle=max(lo,p-max(1,step//2))
                if rear<middle and total-front>15:
                    half=round(.40*(total-front));want[s,s*middle]=half
                    want[s,s*rear]=total-front-half
                else:want[s,s*rear]=total-front
            # Reserve liquidity is replenished at stable lot sizes. A
            # changing q estimate should not continually modify the same
            # queue by one lot. A thick rung can remain at its price while
            # the front changes from bid to offer pressure and back again.
            load=max(0.,s*displacement)/max(window+100.,cap*.58)
            backing=max(.12,min(1.,1.28-load))*min(1.,max(.05,cushion/15000.))
            block=min(api.qty_max,max(4,4*round(self.qbar*4.4/4)))
            chunk=max(1,round(block*backing));span=14
            reserve_room=min(capacity-total,round(span*chunk*1.15),round(max(0.,cushion-2800.)/35))
            if reserve_room>0:
                for level in range(p,max(lo-1,p-span),-1):
                    key=s,s*level;planned=want.get(key,0)
                    # Require greater protection for a block that worsens
                    # a position. Discount the first rung at a rich price.
                    value_gap=s*quick-level
                    protection=min(1.,max(.15,.56+.25*value_gap+.14*(p-level)))
                    amount=round(chunk*protection*(1. if p-level>=0 else 0.85))
                    if 0 and p-level<=1:
                        amount=min(amount,round(self.qbar*(1.2+max(0.,r-level)*.55)))
                    if level>oldp:amount=min(round(amount*0.8),round(self.qbar*max(.8,min(3.,.95+.44*(r-level)))))
                    more=min(reserve_room,max(0,amount-planned));reserve_room-=more
                    if more:want[key]=planned+more
                    if not reserve_room:break
        ops=[]
        for oid,s,px,q in zip(mine.order_id,mine.side,mine.price,mine.remaining):
            key=int(s),int(px)
            if key in want:
                keep=min(int(q),want[key]);want[key]-=keep
                if not keep:ops.append(api.cancel(int(oid)))
                elif keep<q:ops.append(api.amend(int(oid),keep))
            else:ops.append(api.cancel(int(oid)))
        ops.extend(active_ops)
        for (s,px),q in want.items():
            if q:ops.append(api.buy(px,q) if s==1 else api.sell(px,q))
        return ops
