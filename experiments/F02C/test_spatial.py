import numpy as np
from spatial_fireworks import SpatialConfig,SpatialFireworks,optimize_spatial
from curvature_fireworks import CurvatureConfig,optimize_curvature
def compare(w,a,b,seed):
    h0,o0=optimize_curvature(w,lambda z:float(a[z]),b,seed,CurvatureConfig(mode='quadratic_lattice',peak_model=True),True)
    for dense in (False,True):
        h,o=optimize_spatial(w,lambda z:float(a[z]),b,seed,SpatialConfig(index_ratio=.001,dense_frontier=dense),True)
        assert np.array_equal(o0.ids,o.ids)
        assert np.array_equal(h0,h)
        assert o.trace==o0.trace
        assert all(o.stats[k]==v for k,v in o0.stats.items())
for w in [4,9,17,50]:
    xx,yy=np.meshgrid(np.arange(w),np.arange(w))
    for a in [np.zeros(w*w),-(xx**2+yy**2).ravel(),np.random.default_rng(3).normal(size=w*w)]:
        compare(w,a,min(w*w,500),3)
# Neighbor identity, including dense equal-distance rings and boundaries.
w=100;rng=np.random.default_rng(4)
o=SpatialFireworks(w,lambda z:float(z),4000,rng,SpatialConfig(index_ratio=0))
for p in rng.choice(w*w,4000,replace=False):o.query(int(p),'test')
for z in [0,99,9900,9999,5050,*rng.integers(0,w*w,200)]:
    for r in [1,4,6,12,24,36,48,60]:
        for k in [12,24,100]:
            dx=o.x[:o.t]-z%w;dy=o.y[:o.t]-z//w;d2=dx*dx+dy*dy
            ids=np.flatnonzero((d2>0)&(d2<=r*r))
            if len(ids)>k:ids=ids[np.argpartition(d2[ids],k-1)[:k]]
            i,a,b,d=o.neighbors(int(z),r,k)
            assert np.array_equal(ids,i) and np.array_equal(a,dx[ids]) and np.array_equal(b,dy[ids]) and np.array_equal(d,d2[ids])
print('Exact trace, history, statistics, tie-order and 4896 neighbor selection checks passed.')
