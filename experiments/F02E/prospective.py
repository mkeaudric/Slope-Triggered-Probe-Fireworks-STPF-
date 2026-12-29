"""F02D prospective landscapes, fixed before running any result."""
import numpy as np
from extension import W
def prospective_data():
    x,y=np.meshgrid(np.linspace(-1,1,W),np.linspace(-1,1,W))
    u=.731*(x-.127)-.682*(y+.183);v=.682*(x-.127)+.731*(y+.183)
    rng=np.random.default_rng(402041)
    specs=[
      ('K01 warped anisotropic bowl',u*u+70*v*v+.8*u**4+2*u*v*v),
      ('K02 boundary quadratic', (x-1.3)**2+4*(y-.247-.2*x)**2),
      ('K03 separated asymmetric basins',-np.exp(-10*((x+.62)**2+(y-.38)**2))-1.18*np.exp(-95*((x-.51)**2+(y+.47)**2))),
      ('K04 disconnected ridges',np.minimum(.15*(u+.35)**2+40*(v+.31)**2,.15*(u-.29)**2+37*(v-.32)**2+.015)),
      ('K05 spiral ribbon', (np.hypot(u,v)-.48-.10*np.arctan2(v,u))**2+.025*(1-np.cos(np.arctan2(v,u)-1.2))),
      ('K06 multi-funnel',.35*(u*u+v*v)+.18*(1-np.cos(19*u))+.18*(1-np.cos(19*v))-.85*np.exp(-85*((u-.63)**2+(v+.33)**2))),
      ('K07 terraced saddle valley',np.floor(18*(.2*u*u+np.abs(v-.4*u*u)))/18+.001*(u-.2)**2),
      ('K08 rough correlated landscape', .4*(u*u+v*v)+.11*np.sin(13*x+7*y)+.14*np.cos(5*x-11*y)+.025*rng.normal(size=x.shape)),
    ]
    for n,a in specs:yield 'prospective',n,np.round(a.ravel(),12)
    yield 'prospective control','K09 permuted K01',rng.permutation(np.round(specs[0][1].ravel(),12))
