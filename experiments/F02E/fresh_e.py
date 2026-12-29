"""F02E prospective suite, formulas frozen before experiments."""
import numpy as np
from extension import W
def fresh_e():
    x,y=np.meshgrid(np.linspace(-1,1,W),np.linspace(-1,1,W))
    u=.58*(x+.173)+.815*(y-.237);v=-.815*(x+.173)+.58*(y-.237)
    rng=np.random.default_rng(402052)
    specs=[
       ('L01 oblique elliptical bowl', .13*u*u+95*v*v),
       ('L02 curved asymmetric canyon', .1*(u-.26)**2+50*(v-.45*np.sin(3*u)-.12*u*u)**2),
       ('L03 narrow summit beside decoy', -1.15*np.exp(-250*((x-.58)**2+(y+.57)**2))-.95*np.exp(-9*((x+.42)**2+(y-.46)**2))),
       ('L04 rotated rugged funnel', .12*(u*u+v*v)+.15*(2-np.cos(24*u)-np.cos(19*v))-.48*np.exp(-28*((u+.32)**2+(v-.45)**2))),
       ('L05 bent nonsmooth valley', np.abs(v-.6*np.abs(u))+.08*(u+.29)**2),
       ('L06 clipped edge ridge', (x+1.27)**2+24*(y-.25-.56*x)**2),
       ('L07 discontinuous twin basins', np.minimum(.25+np.abs(x+.53)+.5*np.abs(y+.41),.055*np.floor(20*((x-.42)**2+(y-.39)**2)))+.002*(x+y)),
       ('L08 rough anisotropic basin', .2*u*u+3*v*v+.09*np.sin(26*u+6*v)+.04*rng.normal(size=x.shape)),
    ]
    for n,a in specs:yield 'fresh_e',n,np.round(a.ravel(),12)
    yield 'fresh_e control','L09 permuted L01',rng.permutation(np.round(specs[0][1].ravel(),12))
