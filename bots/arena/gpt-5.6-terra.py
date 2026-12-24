"""Flow-following market maker with inventory-skewed, bounded quotes.
It uses signed public trade direction with a small size adjustment, retains queues,
and shifts its two-sided quotes to reduce inventory after fills.
"""
class Bot:
 OFFSET=4; LOTS=12; MAXPOS=60; SKEW=.15
 def __init__(self,**args): self.center=None
 def on_step(self,api):
  if self.center is None:self.center=int(api.fv0)
  t=api.new_trades(); self.center+=int(t.side.sum())+int(t.side.dot(t.qty)//40)
  o=self.OFFSET;c=min(max(self.center,api.price_min+o+20),api.price_max-o-20);z=int(round(self.SKEW*api.position));want={}
  if api.position<self.MAXPOS:want[(api.BUY,c-o-z)]=self.LOTS
  if api.position>-self.MAXPOS:want[(api.SELL,c+o-z)]=self.LOTS
  ops=[];have={};mine=api.my_orders()
  for oid,s,p,q in zip(mine.order_id,mine.side,mine.price,mine.remaining):
   k=(int(s),int(p))
   if k in want:have[k]=have.get(k,0)+int(q)
   else:ops.append(api.cancel(int(oid)))
  for (s,p),q in want.items():
   q-=have.get((s,p),0)
   if q>0:ops.append(api.buy(p,q) if s==api.BUY else api.sell(p,q))
  return ops
