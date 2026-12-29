"""F01: Slope-Triggered Probe Fireworks (STPF), discrete 2-D black-box optimizer.
Maximizes observed fitness (benchmark minimizes loss, so fitness=-loss).
"""
from dataclasses import dataclass
from collections import deque
import heapq, math
import numpy as np

DIRS=((1,0),(1,1),(0,1),(-1,1),(-1,0),(-1,-1),(0,-1),(1,-1))
LENS=tuple(math.hypot(*d) for d in DIRS)
@dataclass(frozen=True)
class Config:
    initial: int=16
    initial_step: int=8
    slope_factor: float=1.5
    global_probability: float=.15
    fork: bool=True
    burst: bool=True
    neighbors: int=12

class ProbeFireworks:
    def __init__(self,width,oracle,budget,rng,config=Config(),trace=False):
        if width<4 or budget<1 or budget>width*width:raise ValueError("invalid grid or budget")
        self.w=width; self.n=width*width; self.oracle=oracle; self.budget=budget; self.rng=rng; self.cfg=config
        self.seen=np.zeros(self.n,dtype=bool); self.f=np.full(self.n,np.nan)
        self.ids=np.empty(budget,int);self.x=np.empty(budget,int);self.y=np.empty(budget,int);self.fs=np.empty(budget)
        self.best=-np.inf;self.best_id=-1;self.t=0;self.queue=[];self.urgent=deque();self.pending=set();self.serial=0
        self.exploded=set();self.scale=0.;self.trace=[] if trace else None
        self.stats=dict(forks=0,gradient_distinct=0,gradient_merged=0,brackets=0,bursts=0,fan_proposals=0,global_queries=0,queue_queries=0,initial_queries=0)
    def evt(self,event,**kw):
        if self.trace is not None:self.trace.append(dict(t=self.t,event=event,**kw))
    def query(self,z,kind,origin=None):
        assert 0<=z<self.n and not self.seen[z] and self.t<self.budget
        val=float(self.oracle(z))
        if not math.isfinite(val):raise ValueError("non-finite objective")
        self.seen[z]=True;self.f[z]=val
        self.ids[self.t]=z;self.x[self.t]=z%self.w;self.y[self.t]=z//self.w;self.fs[self.t]=val;self.t+=1
        if val>self.best:self.best=val;self.best_id=z
        self.evt('query',point=z,fitness=val,kind=kind,origin=origin)
        return val
    def target(self,o,d,h):
        dx,dy=DIRS[d];xx=o%self.w+h*dx;yy=o//self.w+h*dy
        return xx+self.w*yy if 0<=xx<self.w and 0<=yy<self.w else None
    def enqueue(self,o,d,h,incoming=False,may_fork=True,urgent=False,kind='ray'):
        z=self.target(o,d,h)
        if z is None or self.seen[z] or z in self.pending:return False
        self.serial+=1;self.pending.add(z)
        task=(o,z,d,h,incoming,may_fork,kind)
        if urgent:self.urgent.append(task)
        else:heapq.heappush(self.queue,(-self.f[o],self.serial,task))
        return True
    def pop(self):
        while self.urgent or self.queue:
            q=self.urgent.popleft() if self.urgent else heapq.heappop(self.queue)[2]
            self.pending.discard(q[1])
            if not self.seen[q[1]]:return q
        return None
    def available_random(self):
        z=int(self.rng.integers(self.n))
        while self.seen[z]:z=int(self.rng.integers(self.n))
        return z
    def launch(self,o,h,all_directions):
        ds=self.rng.permutation(8) if all_directions else [int(self.rng.integers(8))]
        for d in ds:
            # Clip step by halving until the ray is feasible, without changing direction.
            k=h
            while k>1 and self.target(o,int(d),k) is None:k//=2
            self.enqueue(o,int(d),k,kind='launch')
    def initial(self):
        # 4x4 equal-width integer partition, not necessarily equally sized cells.
        k=4;bounds=np.linspace(0,self.w,k+1,dtype=int);cells=self.rng.permutation(k*k)
        for c in cells[:min(self.cfg.initial,self.budget,k*k)]:
            c=int(c);i=c%k;j=c//k
            z=int(self.rng.integers(bounds[i],bounds[i+1]))+self.w*int(self.rng.integers(bounds[j],bounds[j+1]))
            self.query(z,'initial');self.stats['initial_queries']+=1
            yield self.best
        if self.t>1:
            x=self.x[:self.t];y=self.y[:self.t];f=self.fs[:self.t]
            ii,jj=np.triu_indices(self.t,1);dist=np.hypot(x[ii]-x[jj],y[ii]-y[jj])
            self.scale=float(np.median(np.abs(f[ii]-f[jj])/dist))
        if self.t<self.budget:self.launch(self.best_id,self.cfg.initial_step,True)
    def gradient(self,y,h):
        """Weighted, regularized linear fit centered on observed y, using nearby observed points only.
        Full 2D rank is checked; no claim of knowing actual maximum ascent direction."""
        xx=y%self.w;yy=y//self.w
        dx=self.x[:self.t]-xx;dy=self.y[:self.t]-yy;d2=dx*dx+dy*dy
        radius=max(3*h,4)
        ids=np.flatnonzero((d2>0)&(d2<=radius*radius))
        if len(ids)<2:return None
        if len(ids)>self.cfg.neighbors:ids=ids[np.argpartition(d2[ids],self.cfg.neighbors-1)[:self.cfg.neighbors]]
        a=dx[ids].astype(float);b=dy[ids].astype(float);weight=1./d2[ids];delta=self.fs[ids]-self.f[y]
        aa=float(np.sum(weight*a*a));ab=float(np.sum(weight*a*b));bb=float(np.sum(weight*b*b))
        det=aa*bb-ab*ab
        if det<=1e-8*(aa+bb)**2:return None
        ra=float(np.sum(weight*a*delta));rb=float(np.sum(weight*b*delta))
        lam=.05*(aa+bb);aa+=lam;bb+=lam;det=aa*bb-ab*ab
        gx=(bb*ra-ab*rb)/det;gy=(aa*rb-ab*ra)/det
        return gx,gy
    def fan(self,o):
        if o in self.exploded:return
        self.exploded.add(o);self.stats['bursts']+=1;self.evt('burst',point=o,fitness=self.f[o],multi=self.cfg.burst)
        if self.cfg.burst:
            ds=list(map(int,self.rng.permutation(8)))
            for d in ds:self.stats['fan_proposals']+=int(self.enqueue(o,d,1,kind='spark'))
            # Four coarser sparks escape the basin; the same directions get unit probes first.
            for d in ds[:4]:
                k=4
                while k>1 and self.target(o,d,k) is None:k//=2
                self.stats['fan_proposals']+=int(self.enqueue(o,d,k,kind='spark'))
        else:
            # Keep a single child rather than full fan; choose an unvisited feasible unit direction.
            for d in map(int,self.rng.permutation(8)):
                if self.enqueue(o,d,1,kind='single_spark'):
                    self.stats['fan_proposals']+=1;break
    def confirm_bracket(self,o,d,h):
        a=self.target(o,(d+4)%8,h);b=self.target(o,d,h)
        return (a is not None and b is not None and self.seen[a] and self.seen[b]
                and self.f[o]>=self.f[a] and self.f[o]>=self.f[b])
    def process(self,task):
        o,z,d,h,incoming,may_fork,kind=task;v=self.query(z,kind,origin=o);self.stats['queue_queries']+=1
        delta=v-self.f[o];s=delta/(h*LENS[d]);abs_s=abs(s)
        steep=abs_s>0 and abs_s>=self.cfg.slope_factor*self.scale
        self.scale=.9*self.scale+.1*abs_s
        split=self.cfg.fork and may_fork and steep
        if split:
            self.stats['forks']+=1;self.evt('fork',origin=o,point=z,slope=s,scale=self.scale)
            # First probe keeps moving, even on a steep descent.
            self.enqueue(z,d,h,incoming=delta>0,may_fork=False,urgent=True,kind='momentum')
            g=self.gradient(z,h)
            # Most uphill among feasible discrete directions according to the fitted gradient.
            if g is not None:
                scores=[(g[0]*dx+g[1]*dy)/LENS[j] for j,(dx,dy) in enumerate(DIRS)]
                feasible=[j for j in range(8) if self.target(z,j,h) is not None]
                if feasible:
                    j=max(feasible,key=lambda j:scores[j])
                    # Merge when momentum and uphill candidate coincide. Do not substitute a worse direction.
                    if scores[j]>0 and self.enqueue(z,j,h,may_fork=False,urgent=True,kind='uphill'):
                        self.stats['gradient_distinct']+=1;self.evt('uphill',point=z,direction=j,gradient=list(g))
                    else:self.stats['gradient_merged']+=1
            else:self.evt('gradient_unidentified',point=z)
        elif delta>0:
            self.enqueue(z,d,h,incoming=True,may_fork=may_fork,kind='continuation')
        # If we overshot after a rising segment, a directional bracket may be available.
        # At coarse scales refine before declaring a unit directional peak.
        if delta<=0:
            bracket=self.confirm_bracket(o,d,h)
            if bracket and h==1:
                self.stats['brackets']+=1;self.evt('peak',point=o,direction=d)
                self.fan(o)
            elif h>1:
                self.enqueue(o,d,max(1,h//2),may_fork=True,kind='refine')
                if bracket:self.enqueue(o,(d+4)%8,max(1,h//2),may_fork=True,kind='refine')
            elif not bracket:
                # To confirm a directional peak at unit scale, measure the opposite side if unknown.
                self.enqueue(o,(d+4)%8,1,may_fork=True,kind='confirm')
        # Boundary handling: no extrapolation outside domain and no false peak declaration.
        if delta>0 and self.target(z,d,h) is None:
            if h>1:self.enqueue(z,d,max(1,h//2),may_fork=True,kind='refine')
            else:
                for j in ((d+2)%8,(d+6)%8):self.enqueue(z,j,1,may_fork=True,kind='boundary_turn')
        return self.best
    def run(self):
        yield from self.initial()
        while self.t<self.budget:
            # Finish the paired urgent forks before probabilistic restarts.
            task=None
            if self.urgent:task=self.pop()
            if task is None and self.rng.random()>=self.cfg.global_probability:task=self.pop()
            if task is None:
                z=self.available_random();old=self.best;self.query(z,'global');self.stats['global_queries']+=1
                self.launch(z,self.cfg.initial_step,self.best>old)
                yield self.best
            else:yield self.process(task)
        assert self.t==self.budget and self.seen.sum()==self.budget

def optimize(width,oracle,budget=500,seed=0,config=Config(),trace=False):
    opt=ProbeFireworks(width,oracle,budget,np.random.default_rng(seed),config,trace)
    hist=np.fromiter(opt.run(),float,count=budget)
    assert len(hist)==budget and opt.t==budget and opt.seen.sum()==budget and np.all(np.diff(hist)>=0)
    return hist,opt
