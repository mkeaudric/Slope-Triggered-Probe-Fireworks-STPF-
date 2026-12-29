"""F02D: bounded cross-region information exchange on F02C.
Only already observed points update the archive. Sharing consumes the existing
global-restart slots; it never introduces extra objective calls."""
from dataclasses import dataclass
import math
import numpy as np
from .spatial_fireworks import SpatialFireworks, SpatialConfig

@dataclass(frozen=True)
class SharingConfig(SpatialConfig):
    dense_frontier:bool=True
    sharing:str='off' # off, relay, transport, consensus, hybrid
    share_probability:float=.5
    cells:int=10
    attempts:int=6
    consensus_min_cells:int=12
    consensus_residual:float=.25
    consensus_condition:float=1000.

class SharingFireworks(SpatialFireworks):
    def __init__(self,width,oracle,budget,rng,config=SharingConfig(),trace=False,share_rng=None):
        super().__init__(width,oracle,budget,rng,config,trace)
        if config.sharing not in ('off','relay','transport','consensus','hybrid'):
            raise ValueError('Unknown sharing mode')
        if not 0<=config.share_probability<=1 or config.cells<2 or config.attempts<1:
            raise ValueError('Invalid sharing config')
        self.share_rng=share_rng if share_rng is not None else np.random.default_rng(0)
        self.k=min(config.cells,width)
        self.elite=np.full(self.k**2,-1,dtype=int)
        # Most recent positive observed secant ending within each cell.
        self.secant=np.zeros((self.k**2,2),dtype=int)
        self.secant_origin=np.full(self.k**2,-1,dtype=int)
        self.secant_end=np.full(self.k**2,-1,dtype=int)
        self.stats.update(share_attempt=0,share_fallback=0,share_paid=0,
                          share_improved_anchor=0,share_new_best=0,
                          random_new_best=0,archive_updates=0,secant_updates=0)
        for kind in ('relay','transport','consensus'):
            for metric in ('attempt','paid','improved_anchor','new_best'):
                self.stats[f'{kind}_{metric}']=0

    def cell(self,z):
        return (z%self.w*self.k//self.w)+self.k*(z//self.w*self.k//self.w)

    def query(self,z,kind,origin=None):
        v=super().query(z,kind,origin)
        if self.cfg.sharing=='off':return v
        c=self.cell(z)
        old=self.elite[c]
        if old<0 or v>self.f[old]:
            self.elite[c]=z;self.stats['archive_updates']+=1
        if origin is not None and not kind.startswith('shared_') and v>self.f[origin]:
            dx=z%self.w-origin%self.w;dy=z//self.w-origin//self.w
            if 0<max(abs(dx),abs(dy))<=self.cfg.max_radius:
                self.secant[c]=(dx,dy);self.secant_origin[c]=origin
                self.secant_end[c]=z;self.stats['secant_updates']+=1
        return v

    def valid(self,x,y):
        if not (0<=x<self.w and 0<=y<self.w):return None
        z=int(x+self.w*y)
        return z if not self.seen[z] and z not in self.pending else None

    def elites(self):
        e=self.elite[self.elite>=0]
        return e[np.argsort(-self.f[e],kind='stable')]

    def relay(self,e):
        # Anchor drawn from top third by cell rank, donor from far cells in top half.
        if len(e)<2:return None
        rng=self.share_rng
        near=max(2,self.w//10)
        a=int(e[rng.integers(max(1,(len(e)+2)//3))])
        ax,ay=a%self.w,a//self.w
        q=e[:max(2,(len(e)+1)//2)]
        q=q[np.maximum(np.abs(q%self.w-ax),np.abs(q//self.w-ay))>=near]
        if not len(q):return None
        for _ in range(self.cfg.attempts):
            b=int(q[rng.integers(len(q))])
            # Orient inferior -> superior. Interpolate or extrapolate beyond better elite.
            hi,lo=(a,b) if self.f[a]>=self.f[b] else (b,a)
            t=(.25,.5,.75,1.25)[int(rng.integers(4))]
            x=round(lo%self.w+t*(hi%self.w-lo%self.w))
            y=round(lo//self.w+t*(hi//self.w-lo//self.w))
            z=self.valid(x,y)
            if z is not None:return z,hi,(lo,hi)
        return None

    def transport(self,e):
        if not len(e):return None
        rng=self.share_rng;near=max(2,self.w//10)
        a=int(e[rng.integers(max(1,(len(e)+2)//3))])
        ax,ay=a%self.w,a//self.w
        ends=self.secant_end
        donors=np.flatnonzero((ends>=0)&(np.maximum(np.abs(ends%self.w-ax),np.abs(ends//self.w-ay))>=near))
        if not len(donors):return None
        for _ in range(self.cfg.attempts):
            c=int(donors[rng.integers(len(donors))])
            dx,dy=map(int,self.secant[c]);s=(1,1,2)[int(rng.integers(3))]
            z=self.valid(ax+s*dx,ay+s*dy)
            if z is not None:return z,a,(int(self.secant_origin[c]),int(ends[c]))
        return None

    def consensus(self,e):
        # Global least-squares model of cell elites. Fixed normalized coordinates;
        # centered/scaled response avoids numerical dependence on fitness units.
        if len(e)<self.cfg.consensus_min_cells:return None
        x=2*(e%self.w)/(self.w-1)-1;y=2*(e//self.w)/(self.w-1)-1
        f=self.f[e];fm=float(np.mean(f));scale=float(np.linalg.norm(f-fm))
        if not scale>0:return None
        A=np.column_stack([np.ones(len(e)),x,y,.5*x*x,x*y,.5*y*y])
        b=(f-fm)/scale
        c,_,rank,s=np.linalg.lstsq(A,b,rcond=None)
        if rank<6 or s[0]>self.cfg.consensus_condition*s[-1] or np.linalg.norm(A@c-b)>self.cfg.consensus_residual:
            return None
        H=np.array([[c[3],c[4]],[c[4],c[5]]])
        ev=np.linalg.eigvalsh(H)
        if ev[-1]>=-1e-12 or abs(ev[0])>self.cfg.consensus_condition*abs(ev[-1]):return None
        center=-np.linalg.solve(H,c[1:3])
        if np.any(np.abs(center)>1):return None
        ix,iy=np.rint((center+1)*(self.w-1)/2).astype(int)
        # Find the best predicted unseen point within two grid cells of the vertex.
        candidates=[]
        for yy in range(iy-2,iy+3):
            for xx in range(ix-2,ix+3):
                z=self.valid(xx,yy)
                if z is not None:
                    u=2*np.array([xx,yy])/(self.w-1)-1
                    candidates.append((float(c[1:3]@u+.5*u@H@u),z))
        if not candidates:return None
        z=max(candidates,key=lambda v:v[0])[1]
        return z,int(e[0]),tuple(map(int,e))

    def proposal(self):
        mode=self.cfg.sharing
        if mode=='hybrid':mode=('relay','transport','consensus')[int(self.share_rng.integers(3))]
        self.stats['share_attempt']+=1;self.stats[f'{mode}_attempt']+=1
        p=getattr(self,mode)(self.elites())
        if p is None:
            self.stats['share_fallback']+=1;return None
        return mode,p

    def run(self):
        # The disabled version runs the exact inherited engine with zero extra RNG draws.
        if self.cfg.sharing=='off':
            yield from super().run();return
        yield from self.initial()
        while self.t<self.budget:
            task=None
            if self.urgent:task=self.pop()
            if task is None and self.rng.random()>=self.cfg.global_probability:task=self.pop()
            if task is not None:
                yield self.process(task);continue
            old=self.best
            p=self.proposal() if self.share_rng.random()<self.cfg.share_probability else None
            if p is None:
                z=self.available_random();v=self.query(z,'global')
                self.stats['random_new_best']+=int(v>old)
            else:
                mode,(z,anchor,donors)=p
                self.evt('sharing',mode=mode,point=z,anchor=anchor,donors=list(donors))
                v=self.query(z,'shared_'+mode,origin=anchor)
                for prefix in ('share',mode):
                    self.stats[prefix+'_paid']+=1
                    self.stats[prefix+'_improved_anchor']+=int(v>self.f[anchor])
                    self.stats[prefix+'_new_best']+=int(v>old)
            self.stats['global_queries']+=1
            self.launch(z,self.cfg.initial_step,self.best>old)
            yield self.best
        assert self.t==self.budget and self.seen.sum()==self.budget

def optimize_sharing(width,oracle,budget=500,seed=0,config=SharingConfig(),trace=False):
    opt=SharingFireworks(width,oracle,budget,np.random.default_rng(seed),config,trace,
                         np.random.default_rng(np.random.SeedSequence([seed,40204])))
    hist=np.fromiter(opt.run(),float,count=budget)
    assert opt.t==budget and opt.seen.sum()==budget and np.all(np.diff(hist)>=0)
    assert np.array_equal(np.flatnonzero(opt.frontier),np.array(sorted(opt.pending),dtype=int))
    assert opt.stats['share_paid']+opt.stats['share_fallback']==opt.stats['share_attempt']
    return hist,opt
