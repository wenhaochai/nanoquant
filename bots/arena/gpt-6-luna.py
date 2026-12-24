"""Market-makes around smoothed external midpoint with inventory-skewed bounded quotes."""
class Bot:
    def __init__(self, **args): self.fair=None; self.last_trade=1000.0
    def on_step(self,api):
        tr=api.new_trades()
        if len(tr.price):
            q=int(tr.qty.sum())
            if q: self.last_trade=float((tr.price*tr.qty).sum()/q)
        b=api.book(1,exclude_mine=True)
        if len(b.bid_px) and len(b.ask_px):
            
            bp=int(b.bid_px[0]); ap=int(b.ask_px[0])
            bl=max(1,int(b.bid_lots[0])); al=max(1,int(b.ask_lots[0]))
            obs=(ap*bl+bp*al)/(bl+al)
            self.fair=obs if self.fair is None else self.fair+0.001*max(-20.0,min(20.0,obs-self.fair))
        elif self.fair is None: self.fair=self.last_trade
        else: self.fair+=0.015*max(-10.0,min(10.0,self.last_trade-self.fair))
        pos=int(api.position); fair=max(api.price_min+6,min(api.price_max-6,self.fair-0.4*pos))
        bid=max(api.price_min,int(fair-6)); ask=min(api.price_max,int(fair+6)); target={}
        if pos<50: target[(api.BUY,bid)]=7
        if pos>-50: target[(api.SELL,ask)]=7
        ops=[]; have={}; mine=api.my_orders()
        for oid,side,price,left in zip(mine.order_id,mine.side,mine.price,mine.remaining):
            key=(int(side),int(price))
            if key in target: have[key]=have.get(key,0)+int(left)
            else: ops.append(api.cancel(int(oid)))
        for (side,price),qty in target.items():
            missing=qty-have.get((side,price),0)
            if missing>0: ops.append(api.buy(price,missing) if side==api.BUY else api.sell(price,missing))
        return ops
