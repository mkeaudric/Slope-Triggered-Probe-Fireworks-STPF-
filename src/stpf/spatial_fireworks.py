"""F02C: exact hybrid disk index and optional dense frontier mask.

Only observed positions are indexed. Neighbors are returned in the same insertion
order used by F02B, so NumPy argpartition receives identical distances even at ties.
"""
from functools import lru_cache
from dataclasses import dataclass
import heapq,math
import numpy as np
from .fireworks import DIRS,LENS
from .curvature_fireworks import CurvatureConfig,CurvatureFireworks,OFFSETS,design

PAD=48
@lru_cache(maxsize=192)
def disk_offsets(stride,r):
    yy,xx=np.mgrid[-r:r+1,-r:r+1]
    disk=(xx*xx+yy*yy<=r*r)&((xx!=0)|(yy!=0))
    a=(xx[disk]+stride*yy[disk]).astype(np.int64)
    a.flags.writeable=False
    return a

@dataclass(frozen=True)
class SpatialConfig(CurvatureConfig):
    mode:str='quadratic_lattice'
    peak_model:bool=True
    # The index is used only when candidate disk size is small relative to history.
    index_ratio:float=2.
    dense_frontier:bool=False

class SpatialFireworks(CurvatureFireworks):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.stride=self.w+2*PAD
        self.index=np.full(self.stride*self.stride,-1,dtype=np.int32)
        self.peak_grid=np.zeros((self.w,self.w),dtype=bool)
        self.frontier=np.zeros(self.n,dtype=bool) if self.cfg.dense_frontier else None
        self.stats.update(index_calls=0,scan_calls=0,examined_index=0,examined_scan=0,
                          full_scan_equivalent=0)
    def query(self,z,kind,origin=None):
        val=super().query(z,kind,origin)
        self.index[(z//self.w+PAD)*self.stride+z%self.w+PAD]=self.t-1
        return val
    def neighbors(self,z,r,k):
        """Return identical selected IDs and integer offsets as the original."""
        self.stats['full_scan_equivalent']+=self.t
        # Approximate disk size for fast switching; exact disk offsets cached.
        # Do not enumerate a large disk just to decide to scan.
        if r<=PAD and math.pi*r*r*self.cfg.index_ratio<=self.t:
            off=disk_offsets(self.stride,r)
            center=(z//self.w+PAD)*self.stride+z%self.w+PAD
            ids=self.index[center+off]
            ids=np.sort(ids[ids>=0].astype(np.intp),kind='stable')
            dx=self.x[ids]-z%self.w;dy=self.y[ids]-z//self.w;d2=dx*dx+dy*dy
            self.stats['index_calls']+=1;self.stats['examined_index']+=len(off)
            if len(ids)>k:
                ii=np.argpartition(d2,k-1)[:k]
                return ids[ii],dx[ii],dy[ii],d2[ii]
            return ids,dx,dy,d2
        self.stats['scan_calls']+=1;self.stats['examined_scan']+=self.t
        dx=self.x[:self.t]-z%self.w;dy=self.y[:self.t]-z//self.w;d2=dx*dx+dy*dy
        ids=np.flatnonzero((d2>0)&(d2<=r*r))
        if len(ids)>k:ids=ids[np.argpartition(d2[ids],k-1)[:k]]
        return ids,dx[ids],dy[ids],d2[ids]
    def gradient(self,y,h):
        ids,dx,dy,d2=self.neighbors(y,max(3*h,4),self.cfg.neighbors)
        if len(ids)<2:return None
        a=dx.astype(float);b=dy.astype(float);weight=1./d2;delta=self.fs[ids]-self.f[y]
        aa=float(np.sum(weight*a*a));ab=float(np.sum(weight*a*b));bb=float(np.sum(weight*b*b))
        det=aa*bb-ab*ab
        if det<=1e-8*(aa+bb)**2:return None
        ra=float(np.sum(weight*a*delta));rb=float(np.sum(weight*b*delta))
        lam=.05*(aa+bb);aa+=lam;bb+=lam;det=aa*bb-ab*ab
        return (bb*ra-ab*rb)/det,(aa*rb-ab*ra)/det
    def fit(self,z,r):
        self.stats['model_attempt']+=1
        ids,dx,dy,d2=self.neighbors(z,max(3*r,6),self.cfg.model_neighbors)
        if len(ids)<self.cfg.model_min_samples:
            self.stats['model_too_few']+=1;return None
        scale=math.sqrt(float(np.max(d2)))
        u=np.column_stack((dx,dy))/scale;A=design(u)
        vals=self.fs[ids]-self.f[z];weight=1/np.sqrt(d2)
        A=A*weight[:,None];b=vals*weight
        coef,_,rank,s=np.linalg.lstsq(A,b,rcond=None)
        if rank<5 or s[0]>self.cfg.max_condition*s[-1]:
            self.stats['model_condition']+=1;return None
        norm=np.linalg.norm(b)
        if norm==0 or np.linalg.norm(A@coef-b)>self.cfg.max_relative_residual*norm:
            self.stats['model_residual']+=1;return None
        self.stats['model_accepted']+=1
        return coef,scale,max(float(np.max(np.abs(vals)))*1e-10,1e-300)

    def fan(self,o):
        if not self.cfg.peak_model or not self.cfg.burst:return super().fan(o)
        if o in self.exploded:return
        self.stats['bursts']+=1
        x,y=o%self.w,o//self.w;a=self.cfg.near_radius
        q=int(np.count_nonzero(self.peak_grid[max(0,y-a):min(self.w,y+a+1),max(0,x-a):min(self.w,x+a+1)])) if self.cfg.adaptive_radius else 0
        r=min(self.cfg.max_radius,4*(2**(int(q>=1)+int(q>=3))))
        self.exploded.add(o);self.peak_grid[y,x]=True
        self.evt('burst',point=o,fitness=self.f[o],multi=True,nearby_prior_peaks=q,coarse_radius=r)
        self.stats[f'radius{r}']+=1
        ds=list(map(int,self.rng.permutation(8)))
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

    def enqueue(self,o,d,h,incoming=False,may_fork=True,urgent=False,kind='ray'):
        if self.frontier is None:return super().enqueue(o,d,h,incoming,may_fork,urgent,kind)
        z=self.target(o,d,h)
        if z is None or self.seen[z] or self.frontier[z]:return False
        self.serial+=1;self.pending.add(z);self.frontier[z]=True
        task=(o,z,d,h,incoming,may_fork,kind)
        if urgent:self.urgent.append(task)
        else:heapq.heappush(self.queue,(-self.f[o],self.serial,task))
        return True

    def offset_enqueue(self,o,dx,dy,urgent,may_fork,kind):
        if self.frontier is None:return super().offset_enqueue(o,dx,dy,urgent,may_fork,kind)
        x=o%self.w+dx;y=o//self.w+dy
        if not(0<=x<self.w and 0<=y<self.w):return False
        z=x+self.w*y
        if self.seen[z] or self.frontier[z]:return False
        self.serial+=1;self.pending.add(z);self.frontier[z]=True
        task=(o,z,(int(dx),int(dy)),1,False,may_fork,kind)
        if urgent:self.urgent.append(task)
        else:heapq.heappush(self.queue,(-self.f[o],self.serial,task))
        return True

    def pop(self):
        if self.frontier is None:return super().pop()
        while self.urgent or self.queue:
            q=self.urgent.popleft() if self.urgent else heapq.heappop(self.queue)[2]
            self.pending.discard(q[1]);self.frontier[q[1]]=False
            if not self.seen[q[1]]:return q
        return None

    def model_lattice(self,z,r,urgent,may_fork,kind,gradient_only=False):
        if self.frontier is None:return super().model_lattice(z,r,urgent,may_fork,kind,gradient_only)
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
        # Preserve the original candidate matrix and floating-point operations
        # before masking pending cells, so even close scores are unchanged.
        if gradient_only:gain=(u/scale)@c[:2]
        else:gain=design(u/scale)@c
        gain[self.frontier[idx]]=-np.inf
        i=int(np.argmax(gain)) # first maximal entry = stable sort's first maximum
        if gain[i]<=eps:return False
        dx,dy=map(int,u[i])
        if not self.offset_enqueue(z,dx,dy,urgent,may_fork,kind):
            raise AssertionError('dense frontier inconsistent')
        self.evt('model_proposal',point=z,target=int(idx[i]),offset=[dx,dy],gain=float(gain[i]),radius=r,kind=kind)
        return True

def optimize_spatial(width,oracle,budget=500,seed=0,config=SpatialConfig(),trace=False):
    opt=SpatialFireworks(width,oracle,budget,np.random.default_rng(seed),config,trace)
    hist=np.fromiter(opt.run(),float,count=budget)
    assert len(hist)==budget and opt.t==budget and opt.seen.sum()==budget and np.all(np.diff(hist)>=0)
    if opt.frontier is not None:
        assert np.array_equal(np.flatnonzero(opt.frontier),np.array(sorted(opt.pending),dtype=int))
    return hist,opt
