"""F02B prospective suite. Fixed formulas, defined before running F02B."""
import numpy as np
from extension import W
def fresh_data():
    x,y=np.meshgrid(np.linspace(-1,1,W),np.linspace(-1,1,W))
    for i,(name,theta,cx,cy) in enumerate([
        ('J01 rotated quadratic k100',.29,-.137,.243),
        ('J02 rotated quadratic k10000',.97,.183,-.321),
        ('J03 rotated shallow ridge',.58,-.21,-.06),
        ('J04 rotated curved valley',-.48,.16,.13),
        ('J05 sinusoidal valley',.44,-.12,-.18),
        ('J06 rotated multimodal ridge',-.83,.17,-.23),
        ('J07 unequal Gaussian basins',.31,.08,.06),
        ('J08 nonsmooth tilted valley',-.69,-.18,.17),
    ]):
        u=np.cos(theta)*(x-cx)-np.sin(theta)*(y-cy)
        v=np.sin(theta)*(x-cx)+np.cos(theta)*(y-cy)
        if i==0:f=u*u+100*v*v
        elif i==1:f=u*u+10000*v*v
        elif i==2:f=.1*u*u+50*v*v+.08*(1-np.cos(12*u))
        elif i==3:f=u*u+120*(v-1.6*u*u)**2
        elif i==4:f=.3*u*u+45*(v-.35*np.sin(5*u))**2
        elif i==5:f=u*u+24*v*v+.6*(2-np.cos(16*u)-np.cos(16*v))
        elif i==6:f=-(np.exp(-38*((u+.43)**2+(v-.29)**2))+1.15*np.exp(-120*((u-.33)**2+(v+.38)**2))+.73*np.exp(-9*((u+.12)**2+(v+.5)**2)))
        else:f=np.abs(u)+18*np.abs(v-.25*np.abs(u))
        assert np.isfinite(f).all()
        yield 'fresh',name,np.round(f.ravel(),12)
