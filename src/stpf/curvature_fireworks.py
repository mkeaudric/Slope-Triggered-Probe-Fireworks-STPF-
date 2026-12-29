"""F02B: guarded local quadratic model from *previously paid* observations.
F02A radius remains on; adaptive step expansion stays off.
"""
from dataclasses import dataclass
import heapq,math
import numpy as np
from .fireworks import DIRS,LENS
from .adaptive_fireworks import AdaptiveConfig,AdaptiveFireworks

@dataclass(frozen=True)
class CurvatureConfig(AdaptiveConfig):
    adaptive_radius: bool=True
    adaptive_step: bool=False
    mode: str='none' # none, compass, gradient_lattice, quadratic_lattice
    peak_model: bool=False
    model_neighbors: int=24
    model_min_samples: int=8
    max_condition: float=1000.
    max_relative_residual: float=.25
    max_trust: int=12

# Fixed offset sets, no objective values.
OFFSETS={}
for r in range(1,13):
    u=np.array([(x,y) for y in range(-r,r+1) for x in range(-r,r+1)
                if 0<x*x+y*y<=r*r], dtype=int)
    OFFSETS[r]=u

def design(u):
    x,y=u[:,0],u[:,1]
    return np.column_stack((x,y,.5*x*x,x*y,.5*y*y))

class CurvatureFireworks(AdaptiveFireworks):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.stats.update(model_attempt=0,model_accepted=0,model_too_few=0,
                          model_condition=0,model_residual=0,model_fork_proposed=0,
                          model_peak_proposed=0,model_fallback=0,model_paid=0,
                          model_improved=0,model_new_best=0)
    def fit(self,z,r):
        """q(u)=g^T u + 1/2 u^T H u in normalized coordinates u=offset/r_fit."""
        self.stats['model_attempt']+=1
        dx=self.x[:self.t]-z%self.w;dy=self.y[:self.t]-z//self.w
        d2=dx*dx+dy*dy
        fit_radius=max(3*r,6)
        ids=np.flatnonzero((d2>0)&(d2<=fit_radius*fit_radius))
        if len(ids)<self.cfg.model_min_samples:
            self.stats['model_too_few']+=1;return None
        if len(ids)>self.cfg.model_neighbors:
            ids=ids[np.argpartition(d2[ids],self.cfg.model_neighbors-1)[:self.cfg.model_neighbors]]
        # Actual neighborhood radius improves conditioning; never use unknown f.
        scale=math.sqrt(float(np.max(d2[ids])))
        u=np.column_stack((dx[ids],dy[ids]))/scale;A=design(u)
        vals=self.fs[ids]-self.f[z]
        weight=1/np.sqrt(d2[ids])
        A=A*weight[:,None];b=vals*weight
        coef,_,rank,s=np.linalg.lstsq(A,b,rcond=None)
        if rank<5 or s[0]>self.cfg.max_condition*s[-1]:
            self.stats['model_condition']+=1;return None
        norm=np.linalg.norm(b)
        if norm==0 or np.linalg.norm(A@coef-b)>self.cfg.max_relative_residual*norm:
            self.stats['model_residual']+=1;return None
        self.stats['model_accepted']+=1
        return coef,scale,max(float(np.max(np.abs(vals)))*1e-10,1e-300)

    def offset_enqueue(self,o,dx,dy,urgent,may_fork,kind):
        x=o%self.w+dx;y=o//self.w+dy
        if not(0<=x<self.w and 0<=y<self.w):return False
        z=x+self.w*y
        if self.seen[z] or z in self.pending:return False
        self.serial+=1;self.pending.add(z)
        # For model tasks d stores the actual vector, not a compass index.
        task=(o,z,(int(dx),int(dy)),1,False,may_fork,kind)
        if urgent:self.urgent.append(task)
        else:heapq.heappush(self.queue,(-self.f[o],self.serial,task))
        return True

    def model_lattice(self,z,r,urgent,may_fork,kind,gradient_only=False):
        fit=self.fit(z,r)
        if fit is None:return False
        c,scale,eps=fit
        r=max(1,min(r,int(math.floor(scale)),self.cfg.max_trust))
        u=OFFSETS[r]
        xx=u[:,0]+z%self.w;yy=u[:,1]+z//self.w
        ok=(xx>=0)&(xx<self.w)&(yy>=0)&(yy<self.w)
        u=u[ok];idx=(xx[ok]+self.w*yy[ok]).astype(int)
        ok=~self.seen[idx];u=u[ok];idx=idx[ok]
        if len(u)==0:return False
        if gradient_only:gain=(u/scale)@c[:2]
        else:gain=design(u/scale)@c
        # Best positive predicted increment among unseen and unreserved points.
        for i in np.argsort(-gain,kind='stable'):
            if gain[i]<=eps:return False
            if int(idx[i]) in self.pending:continue
            dx,dy=map(int,u[i])
            if self.offset_enqueue(z,dx,dy,urgent,may_fork,kind):
                self.evt('model_proposal',point=z,target=int(idx[i]),offset=[dx,dy],gain=float(gain[i]),radius=r,kind=kind)
                return True
        return False

    def model_compass(self,z,h):
        # Same displacement length candidates and secant score as F01, now
        # predicted using curvature. No extrapolation outside observed radius.
        fit=self.fit(z,max(2,min(self.cfg.max_trust,math.ceil(h*math.sqrt(2)))))
        if fit is None:return False
        c,scale,eps=fit
        u=np.array(DIRS)*h
        scores=(design(u/scale)@c)/(h*np.array(LENS))
        feasible=[j for j in range(8) if self.target(z,j,h) is not None and h*LENS[j]<=scale]
        if not feasible:return False
        j=max(feasible,key=lambda j:scores[j])
        if scores[j]<=eps/(h*LENS[j]):return False
        return self.enqueue(z,j,h,may_fork=False,urgent=True,kind='model_compass')

    def linear_branch(self,z,h):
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

    def branch(self,z,h):
        mode=self.cfg.mode
        if mode=='compass':ok=self.model_compass(z,h)
        elif mode in ('gradient_lattice','quadratic_lattice'):
            r=max(2,min(self.cfg.max_trust,math.ceil(h*math.sqrt(2))))
            ok=self.model_lattice(z,r,True,False,'model_fork',mode=='gradient_lattice')
        else:ok=False
        if ok:self.stats['model_fork_proposed']+=1
        else:
            if mode!='none':self.stats['model_fallback']+=1
            self.linear_branch(z,h)

    def fan(self,o):
        if not self.cfg.peak_model:return super().fan(o)
        if o in self.exploded:return
        if not self.cfg.burst:return super().fan(o)
        self.stats['bursts']+=1
        q=sum(max(abs(o%self.w-p%self.w),abs(o//self.w-p//self.w))<=self.cfg.near_radius
              for p in self.exploded) if self.cfg.adaptive_radius else 0
        r=min(self.cfg.max_radius,4*(2**(int(q>=1)+int(q>=3))))
        self.exploded.add(o)
        self.evt('burst',point=o,fitness=self.f[o],multi=True,nearby_prior_peaks=q,coarse_radius=r)
        self.stats[f'radius{r}']+=1
        ds=list(map(int,self.rng.permutation(8)))
        # Preserve all eight unit sparks; replace AT MOST one coarse slot.
        for d in ds:self.stats['fan_proposals']+=int(self.enqueue(o,d,1,kind='spark'))
        guided=self.model_lattice(o,min(r,self.cfg.max_trust),False,True,'model_peak')
        if guided:
            self.stats['model_peak_proposed']+=1
            self.stats['fan_proposals']+=1;self.stats['coarse_sparks']+=1
        for d in ds[int(guided):4]:
            k=r
            while k>1 and self.target(o,d,k) is None:k//=2
            n=int(self.enqueue(o,d,k,kind='spark'))
            self.stats['fan_proposals']+=n;self.stats['coarse_sparks']+=n

    def process_vector(self,task):
        o,z,vec,h,incoming,may_fork,kind=task
        old=self.best;v=self.query(z,kind,origin=o);self.stats['queue_queries']+=1
        delta=v-self.f[o];length=math.hypot(*vec)
        self.scale=.9*self.scale+.1*abs(delta/length)
        self.stats['model_paid']+=1
        self.stats['model_improved']+=int(delta>0)
        self.stats['model_new_best']+=int(v>old)
        # Successful model probes resume an ordinary ray in nearest compass
        # direction. Failed oblique jumps are not falsely certified as peaks.
        if delta>0:
            d=max(range(8),key=lambda j:(vec[0]*DIRS[j][0]+vec[1]*DIRS[j][1])/LENS[j])
            step=max(1,min(self.cfg.max_trust,int(round(length/LENS[d]))))
            while step>1 and self.target(z,d,step) is None:step//=2
            self.enqueue(z,d,step,incoming=True,may_fork=may_fork,kind='continuation')
        return self.best

    def process(self,task):
        o,z,d,h,incoming,may_fork,kind=task
        if isinstance(d,tuple):return self.process_vector(task)
        old=self.best
        v=self.query(z,kind,origin=o);self.stats['queue_queries']+=1
        delta=v-self.f[o];s=delta/(h*LENS[d]);abs_s=abs(s)
        if kind=='model_compass':
            self.stats['model_paid']+=1;self.stats['model_improved']+=int(delta>0);self.stats['model_new_best']+=int(v>old)
        steep=abs_s>0 and abs_s>=self.cfg.slope_factor*self.scale
        self.scale=.9*self.scale+.1*abs_s
        split=self.cfg.fork and may_fork and steep
        if split:
            self.stats['forks']+=1;self.evt('fork',origin=o,point=z,slope=s,scale=self.scale)
            self.forward(z,d,h,incoming,delta,False,True,'momentum')
            self.branch(z,h)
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
            elif not bracket:self.enqueue(o,(d+4)%8,1,may_fork=True,kind='confirm')
        if delta>0 and self.target(z,d,h) is None:
            if h>1:self.enqueue(z,d,max(1,h//2),may_fork=True,kind='refine')
            else:
                for j in ((d+2)%8,(d+6)%8):self.enqueue(z,j,1,may_fork=True,kind='boundary_turn')
        return self.best

def optimize_curvature(width,oracle,budget=500,seed=0,config=CurvatureConfig(),trace=False):
    opt=CurvatureFireworks(width,oracle,budget,np.random.default_rng(seed),config,trace)
    hist=np.fromiter(opt.run(),float,count=budget)
    assert len(hist)==budget and opt.t==budget and opt.seen.sum()==budget and np.all(np.diff(hist)>=0)
    return hist,opt
