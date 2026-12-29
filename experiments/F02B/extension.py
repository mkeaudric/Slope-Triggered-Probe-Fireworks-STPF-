"""Second-stage STPF evaluation: original paper-inspired FWA grid adaptations,
positive rank-mu CMA-ES grid, and 10 additional deterministic test landscapes.
All policies are budgeted; objectives are available exclusively at queried indices.
"""
import numpy as np,pandas as pd,time,math
from pathlib import Path
from e04 import all_data, AB, N, W, random_hit,random_mean
import e04
from fireworks import optimize,Config
R=128;B=max(AB);RR=np.arange(R)
ROOT=Path(__file__).resolve().parent
OLD=list(all_data())
def heldout():
    x,y=np.meshgrid(np.linspace(-1,1,W),np.linspace(-1,1,W))
    specs=[('H01 rotated ill-conditioned',.37,-.23,.21),
           ('H02 rotated banana',-.71,.17,-.14),
           ('H03 rotated Rastrigin',.53,.23,.13),
           ('H04 shifted Ackley',-.41,-.17,.27),
           ('H05 rotated Griewank',.63,.12,-.19),
           ('H06 rotated Levy',.84,-.26,-.17),
           ('H07 Beale',-.52,.19,.22),
           ('H08 Booth',.28,-.11,-.28),
           ('H09 Schaffer pair',-.91,.08,.21),
           ('H10 Branin',0.,0.,0.)]
    for i,(name,t,cx,cy) in enumerate(specs):
        u=np.cos(t)*(x-cx)-np.sin(t)*(y-cy);v=np.sin(t)*(x-cx)+np.cos(t)*(y-cy)
        if i==0:f=u*u+1000*v*v
        elif i==1:
            a=1+2*u;b=1+2*v;f=100*(b-a*a)**2+(a-1)**2
        elif i==2:
            a=4*u;b=4*v;f=20+a*a+b*b-10*(np.cos(2*np.pi*a)+np.cos(2*np.pi*b))
        elif i==3:
            a=5*u;b=5*v;f=-20*np.exp(-.2*np.sqrt((a*a+b*b)/2))-np.exp((np.cos(2*np.pi*a)+np.cos(2*np.pi*b))/2)+20+np.e
        elif i==4:
            a=200*u;b=200*v;f=1+(a*a+b*b)/4000-np.cos(a)*np.cos(b/np.sqrt(2))
        elif i==5:
            a=1+8*u/4;b=1+8*v/4;f=np.sin(np.pi*a)**2+(a-1)**2*(1+10*np.sin(np.pi*a+1)**2)+(b-1)**2*(1+np.sin(2*np.pi*b)**2)
        elif i==6:
            a=3+3*u;b=.5+2*v;f=(1.5-a+a*b)**2+(2.25-a+a*b*b)**2+(2.625-a+a*b**3)**2
        elif i==7:
            a=1+6*u;b=3+6*v;f=(a+2*b-7)**2+(2*a+b-5)**2
        elif i==8:
            a=12*u;b=12*v;f=.5+(np.sin(a*a-b*b)**2-.5)/(1+.001*(a*a+b*b))**2
        elif i==9:
            a=2.5+7.5*x;b=7.5+7.5*y;f=(b-5.1*a*a/(4*np.pi**2)+5*a/np.pi-6)**2+10*(1-1/(8*np.pi))*np.cos(a)+10
        assert np.isfinite(f).all()
        yield 'heldout',name,np.round(f.ravel(),12)
NEW=list(heldout())
class Oracle:
    def __init__(self,a,rng):
        self.a=a;self.rng=rng;self.seen=np.zeros(N,bool);self.best=np.inf;self.history=[];self.repair=0
    def eval(self,p):
        p=int(p)
        assert 0<=p<N and not self.seen[p] and len(self.history)<B
        self.seen[p]=True;v=float(self.a[p]);self.best=min(self.best,v);self.history.append(self.best);return v
    def uniform(self):
        p=int(self.rng.integers(N))
        while self.seen[p]:p=int(self.rng.integers(N))
        return p
    def checkpoints(self):
        assert len(self.history)==B and self.seen.sum()==B and np.all(np.diff(self.history)<=0)
        return np.array(self.history)[np.array(AB)-1]
def fwa_batch(a,seed,mode):
    """Synchronous population FWA on the integer grid; batched independent trials."""
    rng=np.random.default_rng(seed);n=5;m=50;amax=19.8;eps=1e-14
    seen=np.zeros((R,N),bool);t=np.zeros(R,int);hist=np.full((R,B),np.nan);best=np.full(R,np.inf);repair=np.zeros(R,int)
    def xy(p):return np.stack([p%W,p//W],axis=-1).astype(float)
    def project(q):
        q=np.where((q<0)|(q>W-1),np.mod(np.abs(q),W-1),q)
        q=np.clip(np.rint(q),0,W-1).astype(int);return q[...,0]+W*q[...,1]
    def pay(j,z):
        assert np.all(t[j]<B) and not np.any(seen[j,z]);seen[j,z]=True;val=a[z];best[j]=np.minimum(best[j],val);hist[j,t[j]]=best[j];t[j]+=1;return val
    def repair_draw(j,z,draw):
        for _ in range(6):
            bad=np.flatnonzero(seen[j,z])
            if not len(bad):break
            z[bad]=draw(bad)
        for b in np.flatnonzero(seen[j,z]):
            z[b]=rng.choice(np.flatnonzero(~seen[j[b]]));repair[j[b]]+=1
        return z
    pop=np.empty((R,n),int);pv=np.empty((R,n))
    for k in range(n):
        z=repair_draw(RR,rng.integers(N,size=R),lambda b:rng.integers(N,size=len(b)))
        pop[:,k]=z;pv[:,k]=pay(RR,z)
    while np.any(t<B):
        pos=xy(pop);gap=pv.max(1,keepdims=True)-pv
        counts=np.rint(np.clip(m*(gap+eps)/(gap.sum(1,keepdims=True)+n*eps),.04*m,.8*m)).astype(int)
        gap=pv-pv.min(1,keepdims=True);amp=amax*(gap+eps)/(gap.sum(1,keepdims=True)+n*eps)
        if mode!='FWA grid':amp=np.maximum(amp,2.)
        total=counts.sum(1);K=int(total.max());columns=np.arange(K)
        parent=(columns[None,:,None]>=np.cumsum(counts,axis=1)[:,None,:]).sum(2)
        valid=parent<n;keys=np.where(valid,rng.random((R,K)),np.inf)
        parent=np.take_along_axis(parent,np.argsort(keys,axis=1),axis=1)
        sparks=np.full((R,K),-1,int);sv=np.full((R,K),np.inf)
        def spark(j,p):
            k=len(j);shift=rng.uniform(-1,1,k)*amp[j,p]
            mask=np.zeros((k,2),bool);mask[np.arange(k),rng.integers(2,size=k)]=True;mask[rng.random(k)<.25]=True
            return project(pos[j,p]+mask*shift[:,None])
        for k in range(K):
            j=np.flatnonzero((parent[:,k]<n)&(t<B))
            if not len(j):continue
            p=parent[j,k]
            z=repair_draw(j,spark(j,p),lambda b:spark(j[b],p[b]));sparks[j,k]=z;sv[j,k]=pay(j,z)
        gp=np.full((R,5),-1,int);gv=np.full((R,5),np.inf)
        def gaussian(j,p):
            k=len(j);mask=np.zeros((k,2),bool);mask[np.arange(k),rng.integers(2,size=k)]=True;mask[rng.random(k)<.25]=True
            g=rng.normal(1,1,k);return project((pos[j,p]-(W-1)/2)*np.where(mask,g[:,None],1)+(W-1)/2)
        for k in range(5):
            j=np.flatnonzero(t<B)
            if not len(j):break
            p=rng.integers(n,size=len(j));z=repair_draw(j,gaussian(j,p),lambda b:gaussian(j[b],p[b]));gp[j,k]=z;gv[j,k]=pay(j,z)
        allp=[pop,sparks,gp];allv=[pv,sv,gv]
        if mode=='FWA guided grid':
            guide=np.full((R,n),-1,int);gval=np.full((R,n),np.inf)
            for p in range(n):
                mask=(parent==p)&(sparks>=0);count=mask.sum(1);w=np.maximum(1,np.floor(.2*count).astype(int))
                j=np.flatnonzero((count>=2)&(t<B))
                if not len(j):continue
                scores=np.where(mask[j],sv[j],np.inf);up=np.argsort(scores,axis=1)
                scores=np.where(mask[j],sv[j],-np.inf);down=np.argsort(-scores,axis=1)
                WW=w[j];take=np.arange(K)[None,:]<WW[:,None]
                good=xy(np.take_along_axis(sparks[j],up,axis=1));bad=xy(np.take_along_axis(sparks[j],down,axis=1))
                shift=np.sum((good-bad)*take[:,:,None],axis=1)/WW[:,None]
                z=project(pos[j,p]+shift)
                for k in np.flatnonzero(seen[j,z]):
                    z[k]=rng.choice(np.flatnonzero(~seen[j[k]]));repair[j[k]]+=1
                guide[j,p]=z;gval[j,p]=pay(j,z)
            allp.append(guide);allv.append(gval)
        pool=np.concatenate(allp,axis=1);vals=np.concatenate(allv,axis=1);valid=pool>=0
        coords=xy(pool);diff=coords[:,:,None,:]-coords[:,None,:,:]
        dist=(np.hypot(diff[:,:,:,0],diff[:,:,:,1])*valid[:,None,:]).sum(2)
        elite=np.argmin(vals,axis=1);weights=np.where(valid,dist,0.);weights[RR,elite]=0.
        # Exponential race implements weighted sampling without replacement.
        weights=np.where(valid & (weights==0),1e-14,weights);weights[RR,elite]=0.
        with np.errstate(divide='ignore'):keys=-np.log(np.maximum(rng.random(weights.shape),1e-300))/weights
        other=np.argsort(keys,axis=1)[:,:n-1];idx=np.concatenate([elite[:,None],other],axis=1)
        pop=np.take_along_axis(pool,idx,axis=1);pv=np.take_along_axis(vals,idx,axis=1)
        assert np.all(pop>=0)
    assert np.all(t==B) and np.all(seen.sum(1)==B) and np.all(np.diff(hist,axis=1)<=0)
    return hist[:,np.array(AB)-1],repair
def cma_batch(a,seed):
    """Positive-weight rank-mu CMA-ES; full covariance and cumulation.
    Population lambda=6, mu=3. Grid rounding/clipping, up to 8 duplicate resamples,
    uniform fallback. No active covariance, step-size floor .5, no restart."""
    rng=np.random.default_rng(seed);d=2;lam=6;mu=3
    w=np.log(mu+.5)-np.log(np.arange(1,mu+1));w/=w.sum();me=1/np.sum(w*w)
    cc=(4+me/d)/(d+4+2*me/d);cs=(me+2)/(d+me+5);c1=2/((d+1.3)**2+me);cmu=min(1-c1,2*(me-2+1/me)/((d+2)**2+me));damps=1+2*max(0,np.sqrt((me-1)/(d+1))-1)+cs
    chi=np.sqrt(d)*(1-1/(4*d)+1/(21*d*d))
    mean=rng.uniform(0,W-1,(R,2));sigma=np.full(R,25.);C=np.broadcast_to(np.eye(d),(R,d,d)).copy()
    ps=np.zeros((R,d));pc=ps.copy();seen=np.zeros((R,N),bool);best=np.full(R,np.inf);hist=[];repair=np.zeros(R,int);t=0;gen=0
    while t<B:
        E,U=np.linalg.eigh(C);E=np.clip(E,1e-12,1e12);A=U*np.sqrt(E[:,None,:]);invsqrt=(U*(1/np.sqrt(E[:,None,:])))@U.transpose(0,2,1)
        K=min(lam,B-t);P=np.empty((R,K,2));V=np.empty((R,K))
        def draw(j):
            q=mean[j]+sigma[j,None]*np.einsum('rij,rj->ri',A[j],rng.normal(size=(len(j),2)))
            q=np.clip(np.rint(q),0,W-1).astype(int)
            return q[:,0]+W*q[:,1]
        for k in range(K):
            z=draw(RR)
            for _ in range(8):
                j=np.flatnonzero(seen[RR,z])
                if not len(j):break
                z[j]=draw(j)
            for j in np.flatnonzero(seen[RR,z]):
                z[j]=rng.choice(np.flatnonzero(~seen[j]));repair[j]+=1
            assert not seen[RR,z].any();seen[RR,z]=True
            P[:,k]=np.column_stack([z%W,z//W]);V[:,k]=a[z];best=np.minimum(best,V[:,k]);hist.append(best.copy());t+=1
        if K<lam:break
        order=np.argsort(V,axis=1)[:,:mu];good=P[RR[:,None],order];Y=(good-mean[:,None,:])/sigma[:,None,None]
        yw=np.sum(Y*w[None,:,None],axis=1)
        mean+=sigma[:,None]*yw
        ps=(1-cs)*ps+np.sqrt(cs*(2-cs)*me)*np.einsum('rij,rj->ri',invsqrt,yw)
        gen+=1;hs=(np.linalg.norm(ps,axis=1)/np.sqrt(1-(1-cs)**(2*gen))/chi)<1.4+2/(d+1)
        pc=(1-cc)*pc+hs[:,None]*np.sqrt(cc*(2-cc)*me)*yw
        C=(1-c1-cmu+c1*(~hs)*cc*(2-cc))[:,None,None]*C+c1*pc[:,:,None]*pc[:,None,:]+cmu*np.einsum('k,rki,rkj->rij',w,Y,Y)
        C=(C+C.transpose(0,2,1))*.5
        # Bound sigma to avoid numerical blow-up with heavily repaired lattice samples.
        sigma=np.clip(sigma*np.exp(np.clip(cs/damps*(np.linalg.norm(ps,axis=1)/chi-1),-2,2)),.5,100.)
    assert np.all(seen.sum(1)==B);return np.array(hist)[np.array(AB)-1].T,repair
def report(a,vals,g,n,m):
    mn=a.min();cut=np.sort(a)[N//100-1];span=a.max()-mn;rows=[]
    for b,v in zip(AB,vals.T):
        reg=v-mn
        rows.append(dict(group=g,instance=n,method=m,budget=b,p_top=np.mean(v<=cut),p_opt=np.mean(reg==0),mean_regret=reg.mean(),normalized_mean_regret=reg.mean()/span,trials=R))
    return rows
def main():
    rows=[];raw=[];diagnostics=[];start=time.monotonic()
    e04.R=R;e04.RR=RR
    for i,(g,n,a) in enumerate(OLD+NEW):
        def save(m,vals,rep=None):
            assert vals.shape==(R,len(AB)) and np.all(np.diff(vals,axis=1)<=1e-12)
            rows.extend(report(a,vals,g,n,m));raw.extend((g,n,m,b,j,v) for j,row in enumerate(vals) for b,v in zip(AB,row))
            if rep is not None:diagnostics.append((g,n,m,np.mean(rep),np.max(rep)))
        for m in ['FWA grid','FWA floor grid','FWA guided grid']:
            vv,rep=fwa_batch(a,700000+i,m);save(m,vv,rep)
        vv,rep=cma_batch(a,710000+i);save('CMA-ES grid',vv,rep)
        if g=='heldout':
            for m,cfg in [('STPF',Config()),('STPF no steep fork',Config(fork=False)),('STPF single spark',Config(burst=False))]:
                vv=[]
                for j in range(R):
                    hist,opt=optimize(W,lambda z:-a[z],B,seed=720000+i*1000+j,config=cfg)
                    vv.append(-hist[np.array(AB)-1])
                save(m,np.array(vv))
            for m in ('Hill climbing','DE','PSO','Adaptive directional'):
                out,_=e04.simulate(a,m,730000+i);save(m,np.array([out[b] for b in AB]).T)
            ref=np.sort(a);span=ref[-1]-ref[0]
            for b in AB:
                reg=random_mean(ref-ref[0],b)
                rows.append(dict(group=g,instance=n,method='Random exact',budget=b,p_top=random_hit(N,int(np.sum(a<=ref[N//100-1])),b),p_opt=random_hit(N,int(np.sum(a==ref[0])),b),mean_regret=reg,normalized_mean_regret=reg/span,trials=0))
        pd.DataFrame(rows).to_csv(ROOT/'extension_results.csv',index=False)
        print(i,n,'elapsed',round(time.monotonic()-start,1),flush=True)
    pd.DataFrame(raw,columns=['group','instance','method','budget','trial','best']).to_csv(ROOT/'extension_trials.csv.gz',index=False,compression='gzip')
    pd.DataFrame(diagnostics,columns=['group','instance','method','mean_global_duplicate_repairs','max_global_duplicate_repairs']).to_csv(ROOT/'repair_stats.csv',index=False)
    print('Completed objective-budget, uniqueness and incumbent-monotonicity checks.',flush=True)
if __name__=='__main__':main()
