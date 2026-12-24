"""Censored trade observations with a robust adaptive two-state filter."""
from math import exp, erf, erfc, sqrt, floor, tanh


def valuation_cdf(x, m, s, family):
    # For updating the state use the probit approximation when family=0.
    # Otherwise blend it with the exact Normal + signed exponential law.
    ss = sqrt(s*s + .48*m*m)
    z = (x-m)/ss
    d = exp(-.5*z*z)*.3989422804014327/ss
    F = .5*erfc(-z*.707106781186548)
    dm = -d*(1.+z*.48*m/ss)
    ds = -d*z*s/ss
    if not family or abs(m)<1.5:
        return F, d, dm, ds
    sg = 1 if m>0 else -1
    a = abs(m)
    z = x*sg/s
    k=s/a
    h=z-k
    ph=exp(-.5*z*z)*.3989422804014327
    if h < -8.:
        u=-1./h
        t=u*u
        G=ph*u*(1.-t+3.*t*t-15.*t**3+105.*t**4)
    else:
        G=exp(k*(.5*k-z))*.5*erfc(-h*.707106781186548)
    C=.5*erfc(-z*.707106781186548)-G
    D=G/a
    M=-(k/a)*(h*G+ph)
    S=sg*(ph-k*G)/a
    return F+family*((C if sg==1 else 1.-C)-F), d+family*(D-d), dm+family*(M-dm), ds+family*(S-ds)


class Filter:
    def __init__(self, fv0, ss, sigma, b, D, q, family=.55, adapt=.16):
        self.f, self.m = float(fv0), 0.
        self.ff, self.fm, self.mm = 0., 0., b*b
        self.q = q
        self.s2 = sigma*sigma
        self.b2, self.rho = b*b, 1. - 2./D
        self.sd = self.s0 = ss
        self.family, self.adapt = family, adapt
        self.sdr = 0.

    def step(self,bid,ask,side,price,vol,confidence,npc_cap):
        rho=self.rho
        m=self.m*rho
        f=self.f
        ff,fm,mm=self.ff+self.s2,self.fm*rho,self.mm*rho*rho+self.b2*(1.-rho*rho)
        s=self.sd
        family=self.family
        if side:
            memo_px = ask if side==1 else bid
            pp,der,dm,ds=valuation_cdf(side*(price-f),side*m,s,family)
            p=1.-pp
            g=side*der
            h=-side*dm
            z=-ds
            if memo_px==price:
                q_obs=max(.5,vol-.5)
                self.q += .005*confidence*(q_obs-self.q)
            elif memo_px is None or vol>=npc_cap:
                self.q += .005*confidence*max(0.,vol-1)
            elif side*(memo_px-price)>0 and vol<npc_cap:
                pp,der,dm,ds=valuation_cdf(side*(memo_px-f),side*m,s,family)
                survival=exp(-1./self.q)
                p-=survival*(1.-pp)
                g-=side*survival*der
                h+=side*survival*dm
                z+=survival*ds
                self.q += .005*confidence*(vol-1.-.5*(1.-pp)/max(.008,p))
            self.q=max(4.5,min(22.,self.q))
        else:
            pa,da,ma,sa=(1.,0.,0.,0.) if ask is None else valuation_cdf(ask-f,m,s,family)
            pb,db,mb,sb=(0.,0.,0.,0.) if bid is None else valuation_cdf(bid-f,m,s,family)
            p,g,h,z=pa-pb,db-da,ma-mb,sa-sb
        den=max(.006,p)
        z=max(-2.5,min(2.5,z*s/den))
        g,h=g/den,h/den
        lim=max(1.,abs(g)*s/2.7,abs(h)*s/3.2)
        g,h=g/lim,h/lim
        uf,um=ff+fm, fm+mm
        iw=.68/(s*s+.45*m*m)
        wt=(.91 if side else .83)*confidence
        factor=wt/(1.+iw*(uf+um))
        self.f=f+factor*(ff*g+fm*h)
        self.m=m+factor*(fm*g+mm*h)
        k=iw*factor
        self.ff,self.fm,self.mm=ff-k*uf*uf,fm-k*uf*um,mm-k*um*um
        if self.adapt:
            self.sdr += .013*(z*confidence-self.sdr)
            self.sd = max(21., min(49.,s+self.adapt*self.sdr+.00022*(self.s0-s)))
        return p


class Bot:
    def __init__(self, **args):
        self.f = None
        self.m = 0.
        self.ff, self.fm, self.mm = 0., 0., 360.
        self.bid = self.ask = None
        self.qbar = 11.
        self.tailq = 11.
        self.prevpos = 0
        self.crowd = 0.
        self.cfg = args
        self.filter = None
        self.bcenter = None
        self.baseline = 0.
        self.baseline_presence = 0.
        self.mode = 0.
        self.f2 = None
        self.m2 = 0.
        self.a2,self.c2,self.b2 = 0.,0.,324.
        self.qfit = self.cfg.get('qfit',.65)
        # Empirical ratio of realized to naive depth discount, conditioned
        # on price relative to the inside and visible volume. Separate buy
        # and sell records are unnecessary after orienting prices by side.
        self.qlearn = [[1.,1.,1.,1.] for _ in range(15)]
        self.qlearn_n = [[0.]*4 for _ in range(15)]
        self.last_feat = [[],[]]

    def on_step(self, api):
        b, a = api.best_bid, api.best_ask
        if self.f is None:
            self.f = float(api.fv0)
            self.bcenter = int(api.fv0)
            self.f2 = self.f
            self.filter = Filter(api.fv0, 34., .73, 19., 445., 11., family=.22, adapt=.16)
        f, m = self.f, self.m * .9955
        ff, fm, mm = self.ff + .53, self.fm * .9955, self.mm * .99102 + 3.23
        tr = api.new_trades()
        # Track a simple flow-following benchmark as one public liquidity
        # model. We verify it against quotes--it is not a data source.
        benchmark_px=self.bcenter
        self.bcenter=min(api.price_max-3, max(api.price_min+3,self.bcenter+int(tr.side.sum())))
        side = 0
        px = 0
        size = 0
        good = 1.
        if len(tr.side):
            good = 1.
            side, px = int(tr.side[-1]), int(tr.price[-1])
            for j in range(len(tr.side)-1, -1, -1):
                if tr.side[j] != side or side*(int(tr.price[j])-px)>0:
                    break
                size += int(tr.qty[j])
            if api.position != self.prevpos:
                for ag, sd, pr in zip(*self._own_trade_fields(api)):
                    if ag and sd == side and pr == px:
                        side = 0
                        good = .55
                        size = 0
                        break
        crossed = (side > 0 and b is not None and b >= px) or (side < 0 and a is not None and a <= px)
        if crossed:
            side = 0
            good = .45
        if side and size > 4:
            self.tailq += .003*(min(38,size-4)-self.tailq)
            self.qbar = min(api.qbar_range[1],max(api.qbar_range[0],self.tailq*1.19))
        ab = a if a is not None else self.ask
        bb = b if b is not None else self.bid
        if side > 0:
            ab = px if ab is None else min(ab, px)
        elif side < 0:
            bb = px if bb is None else max(bb, px)
        mu = f + m
        if bb is not None or ab is not None:
            # Ordinal observation: buy, sell, or valuation between the quotes.
            za = 7. if ab is None else (ab-mu)/35.
            zb = -7. if bb is None else (bb-mu)/35.
            zb = min(zb, za)
            ca = .5 * (1. + erf(za * .70710678))
            cb = .5 * (1. + erf(zb * .70710678))
            da = .01139835 * exp(-.5*za*za)
            db = .01139835 * exp(-.5*zb*zb)
            if side > 0:
                g = da / max(.006, 1.-ca)
            elif side < 0:
                g = -db / max(.006, cb)
            else:
                g = (db-da) / max(.018, ca-cb)
            info = (da*da/max(.015,1-ca) + db*db/max(.015,cb)
                    + (db-da)**2/max(.025,ca-cb))
            u, w = ff+fm, fm+mm
            div = 1. + info*(u+w)
            g *= .86 / div
            f += u*g
            m += w*g
            k = .86*info/div
            ff, fm, mm = ff-k*u*u, fm-k*u*w, mm-k*w*w
        self.f, self.m = f, m
        speed = self.cfg.get('speed',.83)
        if speed:
            f2,m2=self.f2,self.m2*.9928
            aa,cc,bb2=self.a2+.99,self.c2*.9928,self.b2*.985652+4.649
            if ab is not None or bb is not None:
                scale=sqrt(40.0*40.0+.31*m2*m2)
                za=7. if ab is None else (ab-f2-m2)/scale
                zb=-7. if bb is None else min(za,(bb-f2-m2)/scale)
                pa=.5*erfc(-za*.70710678)
                pb=.5*erfc(-zb*.70710678)
                da=.3989422804/scale*exp(-.5*za*za)
                db=.3989422804/scale*exp(-.5*zb*zb)
                g=da/max(.008,1.-pa) if side>0 else -db/max(.008,pb) if side<0 else (db-da)/max(.018,pa-pb)
                g=max(-.061,min(.061,g))
                J=.61/(scale*scale)
                u,w=aa+cc,cc+bb2
                factor=.91*good/(1.+J*(u+w))
                f2+=u*factor*g
                m2+=w*factor*g*(1.+.16*m2*g)
                aa,cc,bb2=aa-J*factor*u*u,cc-J*factor*u*w,bb2-J*factor*w*w
            self.f2,self.m2=f2,m2
            self.a2,self.c2,self.b2=aa,cc,bb2
            f+=speed*max(-12.,min(12.,f2-f))
            m+=speed*max(-14.,min(14.,m2-m))
        if api.step>1:
            self.filter.step(b,a,side,px,size,good,api.npc_max_lots)
        mix=self.cfg.get('mix',.0)
        fs=self.filter
        if mix:
            f += mix*max(-24.,min(24.,fs.f-f))
            m += mix*max(-28.,min(28.,fs.m-m))
        cfg_q=self.cfg.get('size_noise',.83)
        self.qbar=cfg_q*self.qbar+(1.-cfg_q)*fs.q
        self.ff, self.fm, self.mm = ff, fm, mm
        self.bid, self.ask = b, a
        pos = self.prevpos = api.position
        left = api.T-api.step
        wealth = api.cash + f*pos
        cfg = self.cfg
        risk = cfg.get('risk',.063) * min(1.6,max(.68,(api.initial_cash/max(30000.,wealth))**.26))
        if left < 220:
            risk *= .12 + .88*left/220.
        cap = max(16,min(cfg.get('cap',270), int((wealth-api.bust_level-12500)/170)))
        r = f - risk*pos
        book = api.book(k=14)
        mine = api.my_orders()
        own = {1:{}, -1:{}}
        for sd,p,v,aq in zip(mine.side,mine.price,mine.remaining,mine.lots_ahead):
            d = own[int(sd)]
            key = int(p)
            if key not in d:
                d[key] = [int(v),int(aq)]
            else:
                d[key][0] += int(v)
        lo, hi, qmax = api.price_min, api.price_max, api.qty_max
        cap_npc = api.npc_max_lots
        qbar = self.qbar
        center = f + .96*m
        dist = sqrt((.52*32.+.48*fs.sd)**2 + .65*m*m) * 1.41421356237
        eps = cfg.get('edge',.08)
        depth_exp = -cfg.get('depth',1.1)/qbar
        max_quote = cfg.get('qty',38)
        om = cfg.get('om',.016)
        pref = cfg.get('pref',8.5)
        ladder = cfg.get('ladder',1)
        bps, bl = book.bid_px.tolist(),book.bid_lots.tolist()
        aps, al = book.ask_px.tolist(),book.ask_lots.tolist()
        want = {}
        iocs = []
        if self.qfit:
            self._learn_depth(bps,bl,aps,al,own,tr,side,px,fs.q)
        adapt=cfg.get('adapt',0)
        cb, ca = benchmark_px-3, benchmark_px+3
        bn=0.
        for pxs, lots, ns, p0, sd in ((bps, bl, book.bid_orders, cb, 1),(aps, al, book.ask_orders, ca,-1)):
            for p,q,n in zip(pxs,lots,ns):
                if p==p0:
                    ext=q-own[sd].get(p,(0,))[0]
                    if ext>0:
                        bn+=min(float(n),.15+.105*ext)
                    break
        self.baseline += .016*(bn-self.baseline)
        self.baseline_presence += .007*(float(bn>=.9)-self.baseline_presence)
        base_copies=self.baseline*.62/max(.80,self.baseline_presence)
        base_weight=min(1.,base_copies*.215) * cfg.get('detect',1.)
        high_base=max(0.,min(1.,(base_copies-5.5)*.5)) * cfg.get('detect',1.)
        # In a flow-follower-heavy field wider NPC spreads remain available.
        # Use softer thresholds for entering than for persisting in a mode.
        base_gate=cfg.get('gate',2.7)
        if cfg.get('detect',1.) and self.baseline_presence>.80 and base_copies>base_gate:
            self.mode += .014*(1.-self.mode)
        else:
            self.mode *= .995
        if self.mode>.60 and base_copies<cfg.get('solo_gate',6.15):
            if cfg.get('wide',1):
                return self._wide(api, mine, bps,bl,aps,al,own, self.f, self.m)
        skew_adjust=cfg.get('mood_skew',.14)*m
        r+=skew_adjust
        take_bias=cfg.get('take_bias',0.)
        concavity=cfg.get('curv',0.)
        if adapt:
            kb=next((p for p,q in zip(bps,bl) if q>own[1].get(p,(0,))[0]),None)
            ka=next((p for p,q in zip(aps,al) if q>own[-1].get(p,(0,))[0]),None)
            # Distinguish genuine price competition from books with a
            # great deal of liquidity far away from our valuation.
            ncomp = int(kb is not None and kb > f-16) + int(ka is not None and ka < f+16)
            nwide = int(kb is not None and kb > f-39) + int(ka is not None and ka < f+39)
            c0 = (.63*ncomp+.37*nwide)*.5
            self.crowd += .012*(c0-self.crowd)
            c = max(c0*.55, self.crowd)
            if adapt==2:
                c = min(1.,c+.22)
            risk *= .93 + .13*c
            risk += .029*base_weight*(1.-.68*high_base)
            if left<100:
                risk *= .4+.6*left/100.
            r = f+skew_adjust - risk*pos
            eps += .11*(1.-c)+.50*base_weight*(1.-high_base)
            pref *= (.8 + .2*c)*(1.-.55*base_weight*(1.-.5*high_base))
            depth_exp *= .92 + .08*c - .13*base_weight
            if kb is None and ka is None and api.step>15:
                cap=min(580,max(cap,int((wealth-api.bust_level-9000)/125)))
            if c<.7:
                cap=min(450,max(cap,int(min((wealth-api.bust_level-9000)/155, cap+120*(1.-c)))))
            max_quote = int(max_quote+9*(1.-c)+12*base_weight+5*high_base)
            take_boost = (.78+.5*c-.23*base_weight+.18*high_base)
            if high_base>.25:
                cap=min(370,max(cap,int((wealth-api.bust_level-13000)/175)))
        else:
            take_boost=1.
            if high_base>.62:
                risk=cfg.get('solo_base_risk',.036)*1.07*min(1.6,max(.68,(api.initial_cash/max(30000.,wealth))**.26))
                if left < 220:
                    risk *= .12 + .88*left/220.
                eps=.03
                pref=4.8
                if cfg.get('solo_risk',0.):
                    risk+=cfg['solo_risk']
                f=self.f
                r=f-risk*pos
                max_quote=max(cfg.get('solo_qty',16),int(qbar*2.2)+8)
                cap=min(435,max(cap,int((wealth-api.bust_level-9500)/157.)))

        trained=self.qfit if high_base<=.62 else 0.
        for sd, prices, vols, pxopp, volopp in ((1,bps,bl,aps,al),(-1,aps,al,bps,bl)):
            idx=0 if sd==1 else 1
            feats=[]
            self.last_feat[idx]=feats
            room = cap-sd*pos
            if room<=0: continue
            x = sd*r - sd*concavity*risk*pos*(abs(pos)/max(120.,cap))**2
            opp = None
            best_opp = None
            take = cfg.get('take',8.0) if high_base<=.62 else 6.0
            take = take*take_boost+take_bias
            if sd*pos > 10:
                take += cfg.get('add_edge',1.8)
            elif sd*pos < -55:
                take -= .9
            if left<50:
                take*=.75
            limit = floor(x-take)
            qty_ioc=0
            for p,v in zip(pxopp,volopp):
                ext=v-own[-sd].get(p,(0,))[0]
                if not ext: continue
                pp=sd*p
                if opp is None: opp=pp
                if pp > limit: break
                best_opp=pp
                qty_ioc += ext
            if qty_ioc:
                qty=min(room,qmax,api.max_aggressive_lots,qty_ioc, max(1,int((x-take-opp)/(risk+.072))))
                iocs.append(('buy_ioc' if sd==1 else 'sell_ioc',sd*best_opp,qty))
                room -= qty
                x -= risk*qty*.6
            if room<api.qty_min: continue
            qty=min(qmax,room,max_quote)
            spread_guard=cfg.get('guard',0.)
            if spread_guard and sd*pos>50 and sd*self.m>8 and abs(f-self.f)>1:
                # More conservative when the faster and slower value
                # estimates disagree in the direction of our inventory.
                x-=spread_guard*min(5.,abs(f-self.f))
            if adapt and (not prices or sd*(f-prices[0])>28):
                qty=min(qmax,room,max(qty,int(qbar*2.5+6)))
            h=eps+risk*min(qty,.74*qbar)*.63
            upper=min(floor(x-h+cfg.get('leeway',.40)),sd*(hi if sd==1 else lo))
            if opp is not None: upper=min(upper,opp-api.tick)
            bottom=sd*(lo if sd==1 else hi)
            depth=0
            o=own[sd]
            levels={}
            opts={upper,upper-3,upper-7,upper-12,upper-20,upper-30,upper-43}
            for p,v in zip(prices,vols):
                old,ahead=o.get(p,(0,0))
                px=sd*p
                levels[px]=(max(0,v-old),old,ahead)
                if v>old or old:
                    if px<=upper:
                        opts.add(px)
                        if px+api.tick<=upper:
                            opts.add(px+api.tick)
            best=0.
            opt=None
            ranked=[]
            best_ext=sd*prices[0] if prices else upper-18
            if trained:
                for pp,vv in zip(prices,vols):
                    if vv>o.get(pp,(0,0))[0]:
                        best_ext=sd*pp
                        break
                else:
                    best_ext=upper-18
            j=0
            lev=sorted(levels,reverse=True)
            for p in sorted(opts,reverse=True):
                if p<bottom: break
                while j<len(lev) and lev[j]>p:
                    depth+=levels[lev[j]][0]
                    j+=1
                if depth>=cap_npc: break
                ext,old,queue=levels.get(p,(0,0,0))
                ahead=depth+(queue if old else ext)
                if ahead>=cap_npc: continue
                prob=.5*(1.+erf((p-sd*center)/dist))
                edge=x-p-h
                # A price improvement matters more in a crowded book because
                # otherwise new quotes can join ahead of us before the NPC.
                lead = p-best_ext
                # Prefer clearing the inside queue by a tick; beyond that,
                # prefer margin unless the outer quote has little fill chance.
                if trained:
                    k=max(0,min(14,lead+8))
                    jbin=min(3,int(ahead/(max(3.5,qbar)*.87)))
                    ratio=self.qlearn[k][jbin]
                    # Still respect price priority; protect against a thin
                    # empirical sample and against transient regimes.
                    w=min(.76,trained*self.qlearn_n[k][jbin]*.011)
                    change=1.+w*(max(.45,min(1.95,ratio))-1.)
                    if old: change=1.+.45*(change-1.)
                    feats.append((p,lead,ahead,ext,old))
                else:
                    change=1.
                if cfg.get('flex',.52) and lead>0:
                    scale=1.+pref*.30*tanh(lead*.38)
                    val = (edge+cfg.get('flex',.52))*prob*exp(depth_exp*ahead)*scale
                else:
                    val = edge*prob*exp(depth_exp*ahead) * (1. + pref*.30*tanh(lead*.38))
                val *= change
                val += om * (old>0)*min(1.,val)
                if ladder:
                    ranked.append((p,edge*prob,ahead))
                if val>best:
                    best,opt=val,p
            if opt is not None and best>.018:
                want[sd,sd*opt]=qty
                if ladder and room>qty and qty<cap_npc:
                    v2,p2=0.,None
                    for p,e,aq in ranked:
                        if p>=opt or aq+qty>=cap_npc: continue
                        delta=risk*min(qty,qbar)*.9
                        score=e*exp(depth_exp*(aq+qty)) * (1.-delta/max(.01,x-p-h))
                        if score>v2: v2,p2=score,p
                    if p2 is not None and v2>max(.020,best*.035):
                        want[sd,sd*p2]=min(qmax,room-qty,(64 if high_base>.62 else cfg.get('qty2',55)))
        return self._orders(mine,want,iocs)

    @staticmethod
    def _orders(mine,want,iocs):
        cancel, add = [], []
        for oid, side, pr, rem in zip(mine.order_id, mine.side, mine.price, mine.remaining):
            key = (int(side),int(pr))
            n = want.get(key, 0)
            if not n:
                cancel.append(('cancel',int(oid)))
            elif rem > n:
                cancel.append(('amend',int(oid),n))
                want[key] = 0
            else:
                want[key] = n-int(rem)
        for (sd,p),qty in want.items():
            if qty:
                add.append(('buy' if sd==1 else 'sell', p, qty))
        return cancel + iocs + add

    @staticmethod
    def _own_trade_fields(api):
        ts = api.new_my_trades()
        return ts.aggressive, ts.side, ts.price

    def _learn_depth(self,bp,bq,ap,aq,own,tr,ns,px,qbar):
        # Undo the last plausible customer sweep in the public book. This
        # gives a sample of competing depth when the customer actually came.
        # Our own volume is excluded. This training is optional and bounded.
        if not self.last_feat[0] and not self.last_feat[1]:
            return
        swept={}
        if ns and len(tr.side):
            last=px
            for k in range(len(tr.side)-1,-1,-1):
                s,p=int(tr.side[k]),int(tr.price[k])
                if s!=ns or ns*(p-last)>0: break
                swept[p]=swept.get(p,0)+int(tr.qty[k]);last=p
        li=[(1,bp,bq),(-1,ap,aq)]
        for i,(sd,pz,qz) in enumerate(li):
            used=self.last_feat[i]
            if not used: continue
            ext={sd*p:max(0,q-own[sd].get(p,(0,))[0]) for p,q in zip(pz,qz)}
            if ns==-sd:
                for p,v in swept.items(): ext[sd*p]=ext.get(sd*p,0)+v
            levels=sorted(ext,reverse=True)
            j=0
            pre=0.
            for p,lead,visible,vol,old in used:
                while j<len(levels) and levels[j]>p:
                    pre+=ext[levels[j]];j+=1
                if old:
                    continue
                # Existing quantity and newly arriving same-price quantity
                # have different expected priority relative to our order.
                now=ext.get(p,0)
                actual=pre+min(now,vol)+.50*max(0,now-vol)
                k=max(0,min(14,lead+8))
                h=min(3,int(visible/(max(3.5,qbar)*.87)))
                rat=exp(max(-.90,min(.90,(visible-actual)/(qbar*1.17))))
                val=self.qlearn[k][h]
                self.qlearn[k][h]=val+.018*(rat-val)
                self.qlearn_n[k][h]=min(130.,self.qlearn_n[k][h]+1.)
            used.clear()

    def _wide(self,api,mine,bps,bl,aps,al,own,f,m):
        """Higher margin regime with deep and predominantly distant queues."""
        pos=api.position
        left=api.T-api.step
        wealth=api.cash+f*pos
        cap=min(200,max(24,int((wealth-api.bust_level-17000)/145)))
        risk=.105 if left>250 else .008+.097*left/250.
        if wealth<api.initial_cash*.72: risk+=.12
        r=f-risk*pos
        qmax=api.qty_max
        lo,hi=api.price_min,api.price_max
        want={}
        iocs=[]
        ext={1:[(p,v-own[1].get(p,(0,))[0]) for p,v in zip(bps,bl) if v>own[1].get(p,(0,))[0]],-1:[(p,v-own[-1].get(p,(0,))[0]) for p,v in zip(aps,al) if v>own[-1].get(p,(0,))[0]]}
        for sd in (1,-1):
            room=cap-sd*pos
            if room<1: continue
            x=sd*r
            opp=ext[-sd]
            best_opp=sd*opp[0][0] if opp else None
            if best_opp is not None:
                edge=x-best_opp
                if edge>5.0:
                    qty=min(room,qmax,api.max_aggressive_lots,int((edge-3.8)/.17))
                    if qty:
                        limit=sd*floor(x-4.8)
                        iocs.append(('buy_ioc' if sd==1 else 'sell_ioc',min(hi,max(lo,limit)),qty))
                        room -= qty
            if room<1: continue
            qty=min(qmax,room,28)
            h=1.45+.047*qty
            upper=min(floor(x-h),sd*(hi if sd==1 else lo))
            if best_opp is not None: upper=min(upper,best_opp-api.tick)
            bottom=sd*(lo if sd==1 else hi)
            candidates={upper,upper-4,upper-10,upper-19,upper-31}
            levels=[(sd*p,v) for p,v in ext[sd]]
            for p,_ in levels[:7]:
                if p<=upper:
                    candidates.add(p)
                    if p+api.tick<=upper: candidates.add(p+api.tick)
            best,opt=0.,None
            j=0
            q=0
            sm=sd*(f+m)
            for p in sorted(candidates,reverse=True):
                if p<bottom: break
                while j<len(levels) and levels[j][0]>=p:
                    q+=levels[j][1];j+=1
                if q>=api.npc_max_lots: break
                ev=(x-p-h)*.5*(1.+erf((p-sm)*.02020305))*exp(-.075*q)
                if ev>best: best,opt=ev,p
            if opt is not None and best>.045:
                want[sd,sd*opt]=qty
        return self._orders(mine,want,iocs)
