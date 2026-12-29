import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import time,argparse
import numpy as np,pandas as pd
import e04
from extension import OLD,NEW,AB,W,R,cma_batch
from new_landscapes import fresh_data
from prospective import prospective_data
from fresh_e import fresh_e
from adaptive_sharing import MetaConfig,optimize_meta
from sharing_fireworks import SharingConfig,optimize_sharing
P=Path(__file__).resolve().parent
PREVIOUS=OLD+NEW+list(fresh_data())+list(prospective_data())
DATA=PREVIOUS+list(fresh_e())
NEW_METHODS={'F02E '+s:MetaConfig(policy=s) for s in ('phase','gated','credit')}
PREV_METHODS={'F02C':SharingConfig(),**{'F02D '+s:SharingConfig(sharing=s) for s in ('relay','transport','consensus','hybrid')}}
B=max(AB)
def seed_for(i,j):
    base=100000 if i<len(OLD) else 720000 if i<len(OLD)+len(NEW) else 910000 if i<48 else 40204000 if i<57 else 402050000
    return base+1000*i+j
def run_block(i,start,stop):
    g,n,a=DATA[i];rows=[];diag=[]
    methods=NEW_METHODS if i<len(PREVIOUS) else {**NEW_METHODS,**PREV_METHODS}
    names=list(methods)
    for j in range(start,stop):
        o=j%len(names)
        for m in names[o:]+names[:o]:
            t=time.process_time_ns()
            fun=optimize_meta if m.startswith('F02E') else optimize_sharing
            h,opt=fun(W,lambda z:-a[z],B,seed_for(i,j),methods[m])
            ms=(time.process_time_ns()-t)/1e6
            rows.extend((g,n,m,j,b,-h[b-1]) for b in AB)
            diag.append(dict(group=g,instance=n,method=m,trial=j,cpu_ms=ms,**opt.stats))
    return rows,diag
def comparators():
    rows=[];e04.R=R;e04.RR=np.arange(R)
    for i,(g,n,a) in enumerate(fresh_e()):
        out,_=e04.simulate(a,'DE',402051000+i)
        cma,_=cma_batch(a,402052000+i)
        for m,res in [('DE',np.array([out[b] for b in AB]).T),('CMA-ES grid',cma)]:
            for j,row in enumerate(res):rows.extend((g,n,m,j,b,v) for b,v in zip(AB,row))
    pd.DataFrame(rows,columns=['group','instance','method','trial','budget','best']).to_csv(P/'fresh_comparators.csv.gz',index=False,compression='gzip')
def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=7);args=p.parse_args()
    assert len(DATA)==66
    jobs=[(i,j,min(j+8,R)) for i in range(len(DATA)) for j in range(0,R,8)]
    np.random.default_rng(402050).shuffle(jobs)
    rows=[];diag=[];t=time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        fs=[pool.submit(run_block,*j) for j in jobs]
        for k,f in enumerate(as_completed(fs),1):
            a,b=f.result();rows.extend(a);diag.extend(b)
            if k%40==0 or k==len(fs):print(f'{k}/{len(fs)} blocks, {time.monotonic()-t:.1f}s',flush=True)
    q=pd.DataFrame(rows,columns=['group','instance','method','trial','budget','best']).sort_values(['instance','method','trial','budget'])
    d=pd.DataFrame(diag).sort_values(['instance','method','trial'])
    runs=(66*3+9*5)*R
    assert len(q)==runs*len(AB) and len(d)==runs
    assert not q.duplicated(['instance','method','trial','budget']).any()
    assert (d[['initial_queries','global_queries','queue_queries']].sum(axis=1)==B).all()
    assert np.all(np.diff(q.pivot(index=['instance','trial','method'],columns='budget',values='best').to_numpy(),axis=1)<=0)
    q.to_csv(P/'f02e_trials.csv.gz',index=False,compression='gzip');d.to_csv(P/'f02e_diagnostics.csv.gz',index=False,compression='gzip')
    comparators();print('All budget/uniqueness/monotonicity checks and new comparators passed.',flush=True)
if __name__=='__main__':main()
