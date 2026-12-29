"""E04: Hilbert traversal and feedback-controlled finite-grid black-box optimization."""
from pathlib import Path
import numpy as np
import pandas as pd
from e03 import dataset, W, N, R, AB, BUDGETS, STEPS, window_min, gaps, random_hit, random_mean, order as morton, rank as mrank, lo as mlo, hi as mhi, sl, sh, simulate as e03_simulate, Oracle
BASE=Path(__file__).resolve().parent
ROW=np.arange(N); X=ROW%W; Y=ROW//W
RR=np.arange(R); POP=16; SIDE=128

def hxy(d,n=SIDE):
    """Standard recursive Hilbert index -> coordinates."""
    t=d;x=y=0;s=1
    while s<n:
        rx=(t//2)&1;ry=(t^rx)&1
        if ry==0:
            if rx==1:x,y=s-1-x,s-1-y
            x,y=y,x
        x+=s*rx;y+=s*ry;t//=4;s*=2
    return x,y

xy=np.array([hxy(d) for d in range(SIDE**2)])
assert len(np.unique(xy,axis=0))==SIDE**2
assert np.all(np.abs(np.diff(xy,axis=0)).sum(axis=1)==1)
valid=np.all(xy<W,axis=1)
HCODE=np.flatnonzero(valid)
HORDER=xy[valid,0]+W*xy[valid,1]
HRANK=np.argsort(HORDER)
assert np.array_equal(np.sort(HORDER),ROW)
# Exact prefix-set equivalence (the same coordinate cells, irrespective of child order).
for lev in range(8):
    side=1<<lev; keys=HCODE>>(2*lev)
    edges=np.r_[0,np.flatnonzero(np.diff(keys))+1,N]
    for a,b in zip(edges[:-1],edges[1:]):
        ids=HORDER[a:b]; x0=(ids[0]%W//side)*side; y0=(ids[0]//W//side)*side
        expected=(np.arange(x0,min(x0+side,W))[None,:]+W*np.arange(y0,min(y0+side,W))[:,None]).ravel()
        assert np.array_equal(np.sort(ids),expected)
        rank=mrank[ids[0]]
        assert np.array_equal(np.sort(morton[mlo[lev,rank]:mhi[lev,rank]]),expected)

def extra():
    """New stress landscapes, fixed definitions before running."""
    x,y=np.meshgrid(np.linspace(-1,1,W),np.linspace(-1,1,W))
    u=.8*(x-.19)+.6*(y+.28);v=-.6*(x-.19)+.8*(y+.28)
    rng=np.random.default_rng(441903)
    yield 'stress','Rotated narrow quadratic', (u*u+100*v*v).ravel()
    yield 'stress','Noisy quadratic', (u*u+v*v+.08*rng.normal(size=x.shape)).ravel()
    yield 'stress','Needle plus broad decoy', (-1.3*np.exp(-((x-.63)**2+(y+.51)**2)/.002)-np.exp(-((x+.43)**2+(y-.37)**2)/.14)).ravel()
    yield 'stress','Rippled valley', (u*u+8*v*v+.18*(1-np.cos(18*u))).ravel()
    yield 'stress','Step bowl', (np.floor(8*(u*u+v*v))/8).ravel()
    yield 'stress','Periodic grating', (np.sin(17*x+11*y)**2+0.03*(u*u+v*v)).ravel()
    yield 'unstructured','Permuted quadratic',rng.permutation((u*u+v*v).ravel())
    yield 'unstructured','New iid',rng.random(N)

def all_data():
    for g,n,a in dataset():
        yield ('unstructured' if n=='Random' or g=='iid control' else g),n,a
    for g,n,a in extra():yield g,n,np.round(a,12)

def fixed(a):
    ref=np.sort(a);cut=ref[N//100-1]
    for s in STEPS:
        v=a[HORDER[(ROW*s)%N]];g=gaps(v,cut)
        for B in BUDGETS:
            m=window_min(v,B);p=np.mean(m<=cut)
            assert round(p*N)==np.minimum(B,g).sum()
            yield dict(method=f'Hilbert {s}',budget=B,p_top=p,p_opt=np.mean(m==ref[0]),mean_regret=np.mean(m-ref[0]),mean_first_hit=np.sum(g.astype(float)*(g+1))/(2*N),max_gap=g.max())

def simulate(a,method,seed):
    rng=np.random.default_rng(seed);seen=np.zeros((R,N),bool);oracle=Oracle(a)
    best=np.full(R,np.inf);bestid=np.zeros(R,int);lev=np.full(R,4,int);fail=np.zeros(R,int)
    strata=np.argsort(rng.random((R,POP)),axis=1)
    pv=np.full((R,POP),np.inf);pos=np.zeros((R,POP,2),int);vel=np.zeros((R,POP,2));pbest=pos.copy();pbv=pv.copy()
    anchor=np.zeros(R,int);af=np.zeros(R);pair_pending=np.zeros(R,bool)
    ca=np.full((R,32),np.nan);cb=ca.copy();pc=np.zeros(R,int);eps=np.full(R,.2)
    local_n=np.zeros(R,int);global_n=np.zeros(R,int);out={};diag=[]
    # Cyclic deterministic directions under randomly selected rotation per trial.
    dirs=np.array([[1,0],[0,1],[-1,0],[0,-1],[1,1],[-1,1],[-1,-1],[1,-1]])
    phase=rng.integers(0,8,R);poll=np.zeros(R,int)
    pair_method=method in ('Paired fixed','Paired adaptive','Adaptive directional')
    adaptive_eps=method in ('Paired adaptive','Adaptive directional')
    def global_draw(j):
        # Sample uniformly from unvisited points (rejection then explicit fallback).
        z=rng.integers(N,size=len(j))
        for _ in range(16):
            bad=np.flatnonzero(seen[j,z])
            if not len(bad):break
            z[bad]=rng.integers(N,size=len(bad))
        for k in np.flatnonzero(seen[j,z]):z[k]=rng.choice(np.flatnonzero(~seen[j[k]]))
        return z
    def square(j,center,rad):
        x=center%W;y=center//W
        xl=np.maximum(0,x-rad);xh=np.minimum(W,x+rad+1);yl=np.maximum(0,y-rad);yh=np.minimum(W,y+rad+1)
        def sample(k):return rng.integers(xl[k],xh[k])+W*rng.integers(yl[k],yh[k])
        z=sample(np.arange(len(j)))
        for _ in range(8):
            k=np.flatnonzero(seen[j,z])
            if not len(k):break
            z[k]=sample(k)
        for k in np.flatnonzero(seen[j,z]):
            ids=(np.arange(xl[k],xh[k])[None,:]+W*np.arange(yl[k],yh[k])[:,None]).ravel();av=ids[~seen[j[k],ids]]
            z[k]=rng.choice(av) if len(av) else global_draw(j[k:k+1])[0]
        return z
    def curve(j,center,radius,ord_,rank_):
        r=rank_[center];l=np.maximum(0,r-radius);h=np.minimum(N,r+radius+1)
        z=ord_[rng.integers(l,h)]
        for _ in range(8):
            k=np.flatnonzero(seen[j,z])
            if not len(k):break
            z[k]=ord_[rng.integers(l[k],h[k])]
        for k in np.flatnonzero(seen[j,z]):
            ids=ord_[l[k]:h[k]];av=ids[~seen[j[k],ids]]
            z[k]=rng.choice(av) if len(av) else global_draw(j[k:k+1])[0]
        return z
    def repair(z):
        bad=np.flatnonzero(seen[RR,z])
        if len(bad):z[bad]=global_draw(bad)
        return z
    def rankcorr():
        # Paired Pearson correlation of separate within-trial ranks, with tie midranks.
        # Only completed pairs; conservative shrinkage of the correlation towards zero.
        from scipy.stats import rankdata
        ra=rankdata(ca,axis=1,nan_policy='omit');rb=rankdata(cb,axis=1,nan_policy='omit')
        n=np.minimum(pc,32);ma=np.nansum(ra,axis=1)/np.maximum(n,1);mb=np.nansum(rb,axis=1)/np.maximum(n,1)
        da=ra-ma[:,None];db=rb-mb[:,None];den=np.sqrt(np.nansum(da*da,axis=1)*np.nansum(db*db,axis=1))
        rho=np.divide(np.nansum(da*db,axis=1),den,out=np.zeros(R),where=den>0)
        return rho*n/(n+8)
    rho=np.zeros(R)
    for t in range(max(AB)):
        pending=pair_pending.copy();newpair=np.zeros(R,bool);local=np.zeros(R,bool);p=t%POP
        if pair_method:
            if t<16:
                newpair=~pending
            else:
                if adaptive_eps and t%8==0:
                    rho=rankcorr()
                    eps=np.clip(.75-1.15*np.maximum(rho,0),.12,.75)
                newpair=(~pending)&(rng.random(R)<eps/2)
                local=(~pending)&(~newpair)
            z=np.empty(R,int)
            j=np.flatnonzero(newpair);z[j]=global_draw(j)
            j=np.flatnonzero(pending);z[j]=square(j,anchor[j],np.full(len(j),5,int))
            j=np.flatnonzero(local)
            if len(j):
                if method=='Adaptive directional':
                    step=1<<np.maximum(0,lev[j]-1)
                    direction=dirs[(phase[j]+poll[j])%8]
                    xx=np.clip(bestid[j]%W+direction[:,0]*step,0,W-1);yy=np.clip(bestid[j]//W+direction[:,1]*step,0,W-1)
                    z[j]=xx+W*yy
                    bad=j[seen[j,z[j]]]
                    if len(bad):z[bad]=square(bad,bestid[bad],np.maximum(1,step[seen[j,z[j]]]))
                else:z[j]=square(j,bestid[j],(1<<lev[j])//2)
        elif t<POP:
            st=strata[:,t];z=morton[sl[st]+(rng.random(R)*(sh[st]-sl[st])).astype(int)]
        elif method in ('Hilbert window','Morton window','Hill climbing','Square matched'):
            glob=rng.random(R)<(.15 if method=='Hill climbing' else .2);local=~glob
            z=np.empty(R,int);j=np.flatnonzero(glob);z[j]=global_draw(j);j=np.flatnonzero(local)
            if method=='Hill climbing':
                direction=dirs[(phase[j]+poll[j])%8];step=np.maximum(1,(1<<lev[j])//2)
                z[j]=np.clip(bestid[j]%W+direction[:,0]*step,0,W-1)+W*np.clip(bestid[j]//W+direction[:,1]*step,0,W-1)
                bad=j[seen[j,z[j]]]
                if len(bad):z[bad]=square(bad,bestid[bad],np.maximum(1,(1<<lev[bad])//2))
            elif method=='Square matched':z[j]=square(j,bestid[j],(1<<lev[j])//2)
            else:
                ord_,rank_=(HORDER,HRANK) if method=='Hilbert window' else (morton,mrank)
                z[j]=curve(j,bestid[j],(1<<(2*lev[j]))//2,ord_,rank_)
        elif method=='PSO':
            bxy=np.column_stack([bestid%W,bestid//W])
            vel[:,p]=np.clip(.729*vel[:,p]+1.49445*rng.random((R,2))*(pbest[:,p]-pos[:,p])+1.49445*rng.random((R,2))*(bxy-pos[:,p]),-30,30)
            q=np.clip(np.rint(pos[:,p]+vel[:,p]),0,W-1).astype(int);z=q[:,0]+W*q[:,1];z=repair(z)
        elif method=='DE':
            keys=rng.random((R,POP));keys[:,p]=np.inf;ix=np.argsort(keys,axis=1)[:,:3]
            q=pos[RR,ix[:,0]]+.8*(pos[RR,ix[:,1]]-pos[RR,ix[:,2]])
            cross=rng.random((R,2))<.9;cross[RR,rng.integers(2,size=R)]=True
            q=np.clip(np.rint(np.where(cross,q,pos[:,p])),0,W-1).astype(int);z=repair(q[:,0]+W*q[:,1])
        else:raise ValueError(method)
        assert not np.any(seen[RR,z]);seen[RR,z]=True
        val=oracle.query(z);impr=val<best;best=np.minimum(best,val);bestid=np.where(impr,z,bestid)
        if pair_method:
            anchor[newpair]=z[newpair];af[newpair]=val[newpair];pair_pending=newpair
            j=np.flatnonzero(pending);ca[j,pc[j]%32]=af[j];cb[j,pc[j]%32]=val[j];pc[j]+=1
        if method in ('PSO','DE'):
            q=np.column_stack([z%W,z//W])
            if method=='PSO':
                if t<POP:vel[:,p]=rng.uniform(-10,10,(R,2))
                pos[:,p]=q;ok=val<pbv[:,p];pbest[ok,p]=q[ok];pbv[ok,p]=val[ok]
            else:
                ok=val<pv[:,p];pos[ok,p]=q[ok];pv[ok,p]=val[ok]
        elif t>=16:
            if method in ('Hill climbing','Adaptive directional'):
                # Reduce step after exhausting 8 local poll attempts; restart at larger scale on global improvement.
                poll=np.where(impr,0,poll+local);shrink=local&(poll>=8)
                lev=np.where(shrink,np.maximum(1,lev-1),lev);poll=np.where(shrink,0,poll)
                lev=np.where(impr&~local,4,lev)
            else:
                fail=np.where(impr,0,fail+1);lev=np.where(impr,np.maximum(1,lev-1),lev)
                expand=fail>=4;lev=np.where(expand,np.minimum(7,lev+1),lev);fail=np.where(expand,0,fail)
        local_n+=local;global_n+=newpair
        if t+1 in AB:
            out[t+1]=best.copy()
            if pair_method:diag.append((t+1,float(np.mean(eps)),float(np.mean(rho)),float(np.mean(pc)),float(np.mean(local_n)),float(np.mean(global_n))))
    assert oracle.count==R*max(AB) and np.all(seen.sum(1)==max(AB))
    return out,diag

def main():
    rows=[];raw=[];ex=[];diagnostics=[]
    methods=['Hilbert window','Morton window','Square matched','Paired fixed','Paired adaptive','Adaptive directional','Hill climbing','PSO','DE']
    for i,(group,name,a) in enumerate(all_data()):
        ref=np.sort(a);cut=ref[N//100-1];k=int(np.sum(a<=cut));nopt=int(np.sum(a==ref[0]))
        if i<12:ex.extend(dict(instance=name,**r) for r in fixed(a))
        def record(m,B,v):
            reg=v-ref[0];hit=v<=cut
            rows.append(dict(group=group,instance=name,method=m,budget=B,p_top=hit.mean(),p_opt=(reg==0).mean(),mean_regret=reg.mean(),normalized_mean_regret=reg.mean()/(ref[-1]-ref[0]),trials=R))
            raw.extend((group,name,m,B,j,b,h) for j,(b,h) in enumerate(zip(v,hit)))
        for B in AB:
            reg=random_mean(ref-ref[0],B);rows.append(dict(group=group,instance=name,method='Random exact',budget=B,p_top=random_hit(N,k,B),p_opt=random_hit(N,nopt,B),mean_regret=reg,normalized_mean_regret=reg/(ref[-1]-ref[0]),trials=0))
        for m in methods:
            out,diag=simulate(a,m,44000+i)
            for B,v in out.items():record(m,B,v)
            diagnostics.extend((group,name,m,*d) for d in diag)
        # Re-run E03 adaptive baselines on newly added stress/control fields, same budget.
        if i>=22:
            for m in ['Adaptive Morton','Adaptive square']:
                for B,v in e03_simulate(Oracle(a),m,44000+i).items():record(m,B,v)
        print(i,name,flush=True)
    pd.DataFrame(rows).to_csv(BASE/'adaptive_results.csv',index=False)
    pd.DataFrame(raw,columns=['group','instance','method','budget','trial','best','hit_top']).to_csv(BASE/'trials.csv.gz',index=False,compression='gzip')
    pd.DataFrame(ex).to_csv(BASE/'fixed_results.csv',index=False)
    pd.DataFrame(diagnostics,columns=['group','instance','method','budget','mean_epsilon','mean_shrunk_rho','mean_completed_pairs','mean_local','mean_global_anchors']).to_csv(BASE/'diagnostics.csv',index=False)
    print('All uniqueness, prefix, adjacency and budget assertions passed.',flush=True)
if __name__=='__main__':main()
