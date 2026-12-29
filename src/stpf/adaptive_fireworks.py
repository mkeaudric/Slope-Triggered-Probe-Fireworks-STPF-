"""F02A: two independent adaptive controls; F01 kept untouched."""
from dataclasses import dataclass
import numpy as np
from .fireworks import Config, ProbeFireworks, DIRS, LENS

@dataclass(frozen=True)
class AdaptiveConfig(Config):
    adaptive_radius: bool=False
    adaptive_step: bool=False
    near_radius: int=4
    max_radius: int=16
    max_step: int=16

class AdaptiveFireworks(ProbeFireworks):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.stats.update(radius4=0,radius8=0,radius16=0,coarse_sparks=0,
                          grow_attempt=0,grow_success=0,grow_fallback=0)
    def fan(self,o):
        if o in self.exploded:return
        self.stats['bursts']+=1
        # Counts existing directional peak origins, NOT arbitrary true basin labels.
        # Each peak can still explode only once.
        q=sum(max(abs(o%self.w-p%self.w),abs(o//self.w-p//self.w))<=self.cfg.near_radius
              for p in self.exploded) if self.cfg.adaptive_radius else 0
        r=min(self.cfg.max_radius,4*(2**(int(q>=1)+int(q>=3))))
        self.exploded.add(o)
        self.evt('burst',point=o,fitness=self.f[o],multi=self.cfg.burst,
                 nearby_prior_peaks=q,coarse_radius=r)
        if not self.cfg.burst:
            for d in map(int,self.rng.permutation(8)):
                if self.enqueue(o,d,1,kind='single_spark'):
                    self.stats['fan_proposals']+=1;break
            return
        self.stats[f'radius{r}']+=1
        ds=list(map(int,self.rng.permutation(8)))
        for d in ds:self.stats['fan_proposals']+=int(self.enqueue(o,d,1,kind='spark'))
        # Keep identical number and directions of proposed sparks to F01.
        for d in ds[:4]:
            k=r
            while k>1 and self.target(o,d,k) is None:k//=2
            n=int(self.enqueue(o,d,k,kind='spark'))
            self.stats['fan_proposals']+=n;self.stats['coarse_sparks']+=n

    def forward(self,z,d,h,incoming,delta,may_fork,urgent,kind):
        # Only consecutive improvements at non-unit resolution permit growth.
        # Descending momentum is unchanged; unit-resolution search is protected.
        if self.cfg.adaptive_step and incoming and delta>0 and 2<=h<self.cfg.max_step:
            k=min(2*h,self.cfg.max_step)
            self.stats['grow_attempt']+=1
            if self.enqueue(z,d,k,incoming=True,may_fork=may_fork,urgent=urgent,kind=kind):
                self.stats['grow_success']+=1
                self.evt('grow',point=z,direction=d,old_step=h,new_step=k)
                return
            self.stats['grow_fallback']+=1
        self.enqueue(z,d,h,incoming=delta>0,may_fork=may_fork,urgent=urgent,kind=kind)

    def process(self,task):
        # F01 event logic unchanged except calls to forward().
        o,z,d,h,incoming,may_fork,kind=task;v=self.query(z,kind,origin=o);self.stats['queue_queries']+=1
        delta=v-self.f[o];s=delta/(h*LENS[d]);abs_s=abs(s)
        steep=abs_s>0 and abs_s>=self.cfg.slope_factor*self.scale
        self.scale=.9*self.scale+.1*abs_s
        split=self.cfg.fork and may_fork and steep
        if split:
            self.stats['forks']+=1;self.evt('fork',origin=o,point=z,slope=s,scale=self.scale)
            self.forward(z,d,h,incoming,delta,False,True,'momentum')
            g=self.gradient(z,h)
            if g is not None:
                scores=[(g[0]*dx+g[1]*dy)/LENS[j] for j,(dx,dy) in enumerate(DIRS)]
                feasible=[j for j in range(8) if self.target(z,j,h) is not None]
                if feasible:
                    j=max(feasible,key=lambda j:scores[j])
                    if scores[j]>0 and self.enqueue(z,j,h,may_fork=False,urgent=True,kind='uphill'):
                        self.stats['gradient_distinct']+=1;self.evt('uphill',point=z,direction=j,gradient=list(g))
                    else:self.stats['gradient_merged']+=1
            else:self.evt('gradient_unidentified',point=z)
        elif delta>0:
            self.forward(z,d,h,incoming,delta,may_fork,False,'continuation')
        if delta<=0:
            bracket=self.confirm_bracket(o,d,h)
            if bracket and h==1:
                self.stats['brackets']+=1;self.evt('peak',point=o,direction=d)
                self.fan(o)
            elif h>1:
                self.enqueue(o,d,max(1,h//2),may_fork=True,kind='refine')
                if bracket:self.enqueue(o,(d+4)%8,max(1,h//2),may_fork=True,kind='refine')
            elif not bracket:
                self.enqueue(o,(d+4)%8,1,may_fork=True,kind='confirm')
        if delta>0 and self.target(z,d,h) is None:
            if h>1:self.enqueue(z,d,max(1,h//2),may_fork=True,kind='refine')
            else:
                for j in ((d+2)%8,(d+6)%8):self.enqueue(z,j,1,may_fork=True,kind='boundary_turn')
        return self.best

def optimize_adaptive(width,oracle,budget=500,seed=0,config=AdaptiveConfig(),trace=False):
    opt=AdaptiveFireworks(width,oracle,budget,np.random.default_rng(seed),config,trace)
    hist=np.fromiter(opt.run(),float,count=budget)
    assert len(hist)==budget and opt.t==budget and opt.seen.sum()==budget and np.all(np.diff(hist)>=0)
    return hist,opt
