"""Behavior checks for controls, and full finite-grid coverage at small size."""
import numpy as np
from adaptive_fireworks import AdaptiveConfig,AdaptiveFireworks,optimize_adaptive
from fireworks import optimize
def setup(o=15+15*32,**config):
    x=AdaptiveFireworks(32,lambda z:-float(z),500,np.random.default_rng(5),AdaptiveConfig(**config),True)
    x.query(o,'test')
    return x,o
for q,r in [(0,4),(1,8),(2,8),(3,16)]:
    x,o=setup(adaptive_radius=True)
    x.exploded.update([o+1,o+32,o-1][:q]);x.fan(o)
    event=next(t for t in x.trace if t['event']=='burst')
    assert event['coarse_radius']==r
    n=len(x.pending);x.fan(o);assert len(x.pending)==n
    assert x.stats['bursts']==1 and n<=12
for h,inc,delta,expected in [(2,True,1,4),(8,True,1,16),(1,True,1,1),(4,False,1,4),(4,True,-1,4),(16,True,1,16)]:
    x,z=setup(adaptive_step=True)
    x.forward(z,0,h,inc,delta,True,False,'continuation')
    task=x.pop()
    assert task[3]==expected,(h,inc,delta,task)
x,z=setup(adaptive_step=True);x.seen[x.target(z,0,4)]=True
x.forward(z,0,2,True,1,True,False,'continuation')
assert x.pop()[3]==2 and x.stats['grow_fallback']==1
for w in [4,9,16]:
    a=np.random.default_rng(5).normal(size=w*w)
    for radius in [False,True]:
        for step in [False,True]:
            cfg=AdaptiveConfig(adaptive_radius=radius,adaptive_step=step)
            h,x=optimize_adaptive(w,lambda z:a[z],w*w,17,cfg)
            assert len(set(x.ids))==w*w and h[-1]==a.max()
            if not radius and not step:
                ref,y=optimize(w,lambda z:a[z],w*w,17)
                assert np.array_equal(h,ref) and np.array_equal(x.ids,y.ids)
print('Radius thresholds, direction preservation, step growth/fallback, unit search, peak deduplication, full coverage and F01 compatibility passed.')
