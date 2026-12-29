import numpy as np,math
from curvature_fireworks import CurvatureConfig,CurvatureFireworks,optimize_curvature,design
from adaptive_fireworks import AdaptiveConfig,optimize_adaptive
# Exact rotated quadratic: model should reproduce Hessian and discrete argmax
w=31;c=np.array([14.,16.]);H=np.array([[-8.,5.],[5.,-4.]])
def oracle(i):
    p=np.array([i%w,i//w])-c;return float(.5*p@H@p)
x=CurvatureFireworks(w,oracle,300,np.random.default_rng(3),CurvatureConfig(mode='quadratic_lattice'),True)
o=12+14*w;x.query(o,'test')
for dx,dy in [(1,0),(0,1),(-1,0),(0,-1),(1,1),(-1,-1),(2,1),(-2,1),(1,-2),(-1,2),(3,-2)]:
    x.query(o+dx+dy*w,'test')
fit=x.fit(o,4);assert fit is not None
coef,s,eps=fit
g=H@(np.array([12,14])-c)
assert np.allclose(coef[:2]/s,g)
assert np.allclose(np.array([[coef[2],coef[3]],[coef[3],coef[4]]])/(s*s),H)
before=x.t;ok=x.model_lattice(o,4,True,False,'model_fork')
assert ok and x.t==before # model proposal costs 0 evaluations
q=x.pop();z=q[1];assert not x.seen[z]
x.process(q);assert x.t==before+1
# Rank-deficient and undersampled models must fail safely.
x=CurvatureFireworks(w,oracle,300,np.random.default_rng(3),CurvatureConfig())
o=14+14*w;x.query(o,'test')
assert x.fit(o,4) is None
for dx in [-5,-4,-3,-2,-1,1,2,3,4,5]:x.query(o+dx,'test')
assert x.fit(o,4) is None
# Full finite-grid coverage and F02A identity with guidance off.
for w in [4,9,16]:
    a=np.random.default_rng(5).normal(size=w*w)
    for mode,peak in [('none',False),('compass',False),('gradient_lattice',False),('quadratic_lattice',False),('quadratic_lattice',True)]:
        h,x=optimize_curvature(w,lambda z:a[z],w*w,17,CurvatureConfig(mode=mode,peak_model=peak))
        assert len(set(x.ids))==w*w and h[-1]==a.max()
        if mode=='none':
            ref,y=optimize_adaptive(w,lambda z:a[z],w*w,17,AdaptiveConfig(adaptive_radius=True))
            assert np.array_equal(h,ref) and np.array_equal(x.ids,y.ids)
# No false peak for oblique proposal landing downhill; no extra oracle call.
w=31
x=CurvatureFireworks(w,lambda z:-float(z),100,np.random.default_rng(3),CurvatureConfig(),True)
o=10+10*w;x.query(o,'test');assert x.offset_enqueue(o,2,1,True,True,'model_fork')
t=x.t;x.process(x.pop());assert x.t==t+1 and x.stats['brackets']==0
print('Exact quadratic coefficient test, model failure gates, no unpaid oracle calls, oblique-probe checks, F02A identity and complete coverage passed.')
