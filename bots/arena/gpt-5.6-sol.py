"""Market maker combining slow transaction-price and signed-flow signals.
It controls inventory while retaining queue priority at its two quotes.
"""
class Bot:
 def __init__(self,**args):self.c=None
 def on_step(self,api):
  if self.c is None:self.c=float(api.fv0)
  tr=api.new_trades();n=len(tr.price)
  if n:self.c+=.001*(float((tr.price*tr.qty).sum()/tr.qty.sum())-self.c)+.2*max(-1,min(1,int(tr.side.sum())))
  p=int(api.position);fair=self.c-max(-20,min(20,p*.2));off=3.5
  bid=max(api.price_min,min(api.price_max,int(fair-off)));ask=max(api.price_min,min(api.price_max,int(fair+off)))
  if bid>=ask:ask=min(api.price_max,bid+1)
  want={};lots=min(10,api.qty_max)
  if p<50:want[(api.BUY,bid)]=lots
  if p>-50:want[(api.SELL,ask)]=lots
  ops=[];have={}
  mine=api.my_orders()
  for oid,side,price,left in zip(mine.order_id,mine.side,mine.price,mine.remaining):
   k=(int(side),int(price))
   if k in want:have[k]=have.get(k,0)+int(left)
   else:ops.append(api.cancel(int(oid)))
  for (side,price),target in want.items():
   missing=target-have.get((side,price),0)
   if missing>0:ops.append(api.buy(price,missing) if side==api.BUY else api.sell(price,missing))
  return ops
