"""Public-book market maker with intrastep IOC price improvement.
Retains passive queues, limits total exposure, and stops on marked losses.
"""
import math

class Bot:
    def __init__(self, **args):
        self.flow_slow = 0.
        self.fair = None
        self.slow = None
        self.stopped = False
        self.stop_step = 0
        self.restarts = 0
        self.inclusive = True
        self.skew = .005
        self.limit = 700
        self.take_spread = .5
        self.layers = [(1.5+i, 30) for i in range(15)]

    def on_step(self, api):
        if self.fair is None:
            self.fair = self.slow = float(api.fv0)
        book = api.book(k=1, exclude_mine=not self.inclusive)
        bid = int(book.bid_px[0]) if len(book.bid_px) else None
        ask = int(book.ask_px[0]) if len(book.ask_px) else None
        if bid is not None and ask is not None:
            mid = .5*(bid+ask)+.5*(int(book.bid_lots[0])-int(book.ask_lots[0]))/max(1,int(book.bid_lots[0])+int(book.ask_lots[0]))
            self.fair += .5*max(-30.,min(30.,mid-self.fair))
            self.slow += .02*max(-30.,min(30.,mid-self.slow))
        tr=api.new_trades()
        if len(tr.side):
            side=int(tr.side[-1]);px=int(tr.price[-1])
            z=side*(self.fair-px)/35.
            self.fair += .25*(px-self.fair)+.75*side
            z=side*(self.slow-px)/35.
            self.slow += side*math.exp(-.5*z*z)/2.50662827463/max(.0001,.5*math.erfc(-z/1.41421356237))
        observed_side = int(tr.side[-1]) if len(tr.side) else 0
        self.flow_slow += .03*(observed_side-self.flow_slow)
        pos=int(api.position)
        mark = min(self.fair,self.slow,bid) if pos>0 and bid is not None else max(self.fair,self.slow,ask) if pos<0 and ask is not None else self.slow
        eq=api.cash+pos*mark-abs(pos)*30
        if self.stopped and pos == 0 and api.step-self.stop_step > 1000 and api.cash > .90*api.initial_cash and self.restarts < 2:
            self.stopped=False
            self.restarts += 1
        if not self.stopped and eq < .90*api.initial_cash:
            self.stopped=True
            self.stop_step=api.step
        mine=api.my_orders()
        if self.stopped:
            ops=[api.cancel(int(o)) for o in mine.order_id]
            if pos>0 and bid is not None:
                ops.append(api.sell_ioc(max(api.price_min,min(api.price_max,math.floor(self.fair-20))),min(pos,api.qty_max)))
            if pos<0 and ask is not None:
                ops.append(api.buy_ioc(max(api.price_min,min(api.price_max,math.ceil(self.fair+20))),min(-pos,api.qty_max)))
            return ops
        center=self.fair-self.skew*pos-1*self.flow_slow
        buy_left=max(0,self.limit-pos);sell_left=max(0,self.limit+pos)
        bq=min(api.qty_max,buy_left);sq=min(api.qty_max,sell_left)
        buy_left-=bq;sell_left-=sq
        want={}
        scale = max(1.,min(2.,(api.cash+pos*self.fair)/api.initial_cash))
        for spread,size in self.layers:
            size = int(size*scale)
            bp=math.floor(center-spread);ap=math.ceil(center+spread)
            bp=max(api.price_min,min(api.price_max,bp));ap=max(api.price_min,min(api.price_max,ap))
            q=min(size,buy_left,api.qty_max)
            if q>0:want[(1,bp)]=want.get((1,bp),0)+q;buy_left-=q
            q=min(size,sell_left,api.qty_max)
            if q>0:want[(-1,ap)]=want.get((-1,ap),0)+q;sell_left-=q
        ops=[];have={}
        for oid,s,p,q in zip(mine.order_id,mine.side,mine.price,mine.remaining):
            key=(int(s),int(p));held=have.get(key,0);target=want.get(key,0)
            if held>=target:ops.append(api.cancel(int(oid)))
            elif held+int(q)>target:
                ops.append(api.amend(int(oid),target-held));have[key]=target
            else:have[key]=held+int(q)
        bp=math.floor(center-self.take_spread);ap=math.ceil(center+self.take_spread)
        if bq and api.price_min<=bp<=api.price_max:ops.append(api.buy_ioc(bp,bq))
        if sq and api.price_min<=ap<=api.price_max:ops.append(api.sell_ioc(ap,sq))
        for (s,p),q in want.items():
            need=min(api.qty_max,q-have.get((s,p),0))
            if need>0:ops.append(api.buy(p,need) if s==1 else api.sell(p,need))
        return ops
