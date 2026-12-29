"""E03: fixed Morton schedules and adaptive search, minimization, no repeated queries."""
from pathlib import Path
import numpy as np
import pandas as pd
from e01_reference import W,N,BUDGETS,STEPS,window_min,gaps,random_hit,random_mean
from e02_reference import run_instances
BASE=Path(__file__).resolve().parent
R=512; AB=(25,50,100,200,500); rr=np.arange(R); row=np.arange(N); x=row%W; y=row//W

def morton(x,y):
    c=np.zeros_like(x+y)
    for b in range(7):c|=((x>>b)&1)<<(2*b);c|=((y>>b)&1)<<(2*b+1)
    return c

def decode(c):
    x=np.zeros_like(c);y=x.copy()
    for b in range(7):x|=((c>>(2*b))&1)<<b;y|=((c>>(2*b+1))&1)<<b
    return x,y
raw=morton(x,y);order=np.argsort(raw);codes=raw[order];rank=np.argsort(order)
assert np.array_equal(decode(raw),(x,y)) and len(np.unique(raw))==N
levels=np.arange(8)[:,None];start=(codes[None,:]>>(2*levels))<<(2*levels)
lo=np.searchsorted(codes,start);hi=np.searchsorted(codes,start+(1<<(2*levels)))
assert np.all(lo<=np.arange(N)) and np.all(hi>np.arange(N))
# Row-major blocks with the same nominal size, for a representation ablation.
ll=(row[None,:]//(1<<(2*levels)))*(1<<(2*levels));lh=np.minimum(N,ll+(1<<(2*levels)))
strata=np.unique(codes>>10);sl=np.searchsorted(codes,strata<<10);sh=np.searchsorted(codes,(strata+1)<<10)
assert len(strata)==16

def dataset():
    for name,a in run_instances():yield 'original',name,np.round(a.ravel(),12)
    for (name,a),(dy,dx) in zip(list(run_instances())[:6],[(17,31),(23,11),(37,19),(13,43),(29,7),(41,27)]):
        yield 'shifted',name+' shifted',np.round(np.roll(a,(dy,dx),axis=(0,1)).ravel(),12)
    for j in range(4):yield 'iid control',f'Random {j+1}',np.random.default_rng(81000+j).random(N).round(12)

def exact(name,a):
    ref=np.sort(a);cut=ref[N//100-1];out=[]
    for s in STEPS:
        v=a[order[(np.arange(N)*s)%N]];g=gaps(v,cut)
        for B in BUDGETS:
            m=window_min(v,B);p=np.mean(m<=cut)
            assert round(p*N)==np.minimum(B,g).sum()
            out.append(dict(instance=name,method=f'Morton {s}',budget=B,p_top=p,p_opt=np.mean(m==ref[0]),mean_regret=np.mean(m-ref[0]),mean_first_hit=np.sum(g.astype(float)*(g+1))/(2*N),max_gap=g.max()))
    return out

class Oracle:
    def __init__(self,a):self._a=a;self.count=0
    def query(self,idx):self.count+=len(idx);return self._a[idx]

def simulate(oracle,method,seed):
    rng=np.random.default_rng(seed);seen=np.zeros((R,N),bool)
    best=np.full(R,np.inf);bestid=np.zeros(R,int);lev=np.full(R,4,int);fail=np.zeros(R,int)
    initial=np.argsort(rng.random((R,16)),axis=1);out={}
    ord_=order if method!='Adaptive linear blocks' else row
    rank_=rank if method!='Adaptive linear blocks' else row
    low,high=(lo,hi) if method!='Adaptive linear blocks' else (ll,lh)
    def draw(L,H):
        idx=ord_[L+(rng.random(R)*(H-L)).astype(int)]
        for _ in range(8):
            j=np.flatnonzero(seen[rr,idx]);
            if not len(j):break
            idx[j]=ord_[L[j]+(rng.random(len(j))*(H[j]-L[j])).astype(int)]
        for j in np.flatnonzero(seen[rr,idx]):
            ids=ord_[L[j]:H[j]];avail=ids[~seen[j,ids]]
            if not len(avail):avail=np.flatnonzero(~seen[j])
            idx[j]=rng.choice(avail)
        return idx
    for t in range(max(AB)):
        if method=='Random MC':idx=draw(np.zeros(R,int),np.full(R,N,int))
        elif t<16:
            st=initial[:,t];idx=order[sl[st]+(rng.random(R)*(sh[st]-sl[st])).astype(int)]
        elif method=='Stratified Morton':
            if t%16==0:initial=np.argsort(rng.random((R,16)),axis=1)
            st=initial[:,t%16];idx=draw(sl[st],sh[st])
        else:
            glob=rng.random(R)<.2
            if method=='Adaptive square':
                rad=(1<<lev)//2;xx,yy=bestid%W,bestid//W
                xl=np.where(glob,0,np.maximum(0,xx-rad));xh=np.where(glob,W,np.minimum(W,xx+rad+1));yl=np.where(glob,0,np.maximum(0,yy-rad));yh=np.where(glob,W,np.minimum(W,yy+rad+1))
                def sq(j):return xl[j]+(rng.random(len(j))*(xh[j]-xl[j])).astype(int)+W*(yl[j]+(rng.random(len(j))*(yh[j]-yl[j])).astype(int))
                idx=sq(rr)
                for _ in range(8):
                    j=np.flatnonzero(seen[rr,idx]);
                    if not len(j):break
                    idx[j]=sq(j)
                for j in np.flatnonzero(seen[rr,idx]):
                    ids=(np.arange(xl[j],xh[j])[None,:]+W*np.arange(yl[j],yh[j])[:,None]).ravel();avail=ids[~seen[j,ids]]
                    if not len(avail):avail=np.flatnonzero(~seen[j])
                    idx[j]=rng.choice(avail)
            else:
                r=rank_[bestid];L=low[lev,r].copy();H=high[lev,r].copy();L[glob]=0;H[glob]=N;idx=draw(L,H)
        assert not np.any(seen[rr,idx]);seen[rr,idx]=True
        val=oracle.query(idx);improved=val<best;best=np.minimum(best,val);bestid=np.where(improved,idx,bestid)
        if t>=16 and method.startswith('Adaptive'):
            fail=np.where(improved,0,fail+1);lev=np.where(improved,np.maximum(1,lev-1),lev)
            expand=fail>=4;lev=np.where(expand,np.minimum(7,lev+1),lev);fail=np.where(expand,0,fail)
        if t+1 in AB:out[t+1]=best.copy()
    assert oracle.count==R*max(AB) and np.all(seen.sum(axis=1)==max(AB))
    return out

def main():
    ex=[];mc=[];tr=[]
    for i,(group,name,a) in enumerate(dataset()):
        ref=np.sort(a);cut=ref[N//100-1];k=int(np.sum(a<=cut))
        if group=='original':ex.extend(exact(name,a))
        def record(m,B,p,q,reg,n):mc.append(dict(group=group,instance=name,method=m,budget=B,p_top=p,p_opt=q,mean_regret=reg,normalized_mean_regret=reg/(ref[-1]-ref[0]),trials=n))
        for B in AB:record('Random exact',B,random_hit(N,k,B),random_hit(N,int(np.sum(a==ref[0])),B),random_mean(ref-ref[0],B),0)
        for m in ['Random MC','Stratified Morton','Adaptive Morton','Adaptive linear blocks','Adaptive square']:
            for B,v in simulate(Oracle(a),m,73031+i).items():
                reg=v-ref[0];record(m,B,np.mean(v<=cut),np.mean(reg==0),np.mean(reg),R)
                tr.extend((group,name,m,B,j,b,b<=cut) for j,b in enumerate(v))
        print(name,flush=True)
    pd.DataFrame(ex).to_csv(BASE/'fixed_results.csv',index=False);pd.DataFrame(mc).to_csv(BASE/'adaptive_results.csv',index=False)
    pd.DataFrame(tr,columns=['group','instance','method','budget','trial','best','hit_top']).to_csv(BASE/'trials.csv.gz',index=False,compression='gzip')
    print('Checks passed.')
if __name__=='__main__':main()
