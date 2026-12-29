import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import argparse,time
import numpy as np,pandas as pd
import e04
from extension import OLD,NEW,AB,W,R,cma_batch
from new_landscapes import fresh_data
from prospective import prospective_data
from sharing_fireworks import SharingConfig,optimize_sharing
P=Path(__file__).resolve().parent
PREVIOUS=OLD+NEW+list(fresh_data())
DATA=PREVIOUS+list(prospective_data())
METHODS={'F02C':SharingConfig(),**{'F02D '+s:SharingConfig(sharing=s) for s in ('relay','transport','consensus','hybrid')}}
B=max(AB)
def seed_for(i,j):
    base=100000 if i<len(OLD) else 720000 if i<len(OLD)+len(NEW) else 910000 if i<len(PREVIOUS) else 40204000
    return base+1000*i+j
def run_block(i,start,stop):
    g,n,a=DATA[i];rows=[];diag=[]
    names=list(METHODS)
    for j in range(start,stop):
        # Rotate timing order within repeated trials.
        o=j%len(names)
        for m in names[o:]+names[:o]:
            t=time.process_time_ns()
            h,opt=optimize_sharing(W,lambda z:-a[z],B,seed_for(i,j),METHODS[m])
            ms=(time.process_time_ns()-t)/1e6
            rows.extend((g,n,m,j,b,-h[b-1]) for b in AB)
            diag.append(dict(group=g,instance=n,method=m,trial=j,cpu_ms=ms,**opt.stats))
    return rows,diag
def fresh_baselines():
    rows=[]
    e04.R=R;e04.RR=np.arange(R)
    for i,(g,n,a) in enumerate(prospective_data()):
        out,_=e04.simulate(a,'DE',40205000+i)
        de=np.array([out[b] for b in AB]).T
        cma,_=cma_batch(a,40206000+i)
        for m,res in [('DE',de),('CMA-ES grid',cma)]:
            assert res.shape==(R,len(AB)) and np.all(np.diff(res,axis=1)<=1e-12)
            for j,row in enumerate(res):rows.extend((g,n,m,j,b,v) for b,v in zip(AB,row))
    pd.DataFrame(rows,columns=['group','instance','method','trial','budget','best']).to_csv(P/'prospective_comparators.csv.gz',index=False,compression='gzip')
def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=7);args=p.parse_args()
    if len(DATA)!=57:raise AssertionError(len(DATA))
    jobs=[(i,j,min(j+8,R)) for i in range(len(DATA)) for j in range(0,R,8)]
    # Interleave landscapes so progress reflects the whole suite rather than only familiar cases.
    np.random.default_rng(402040).shuffle(jobs)
    rows=[];diag=[];t=time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        fs=[pool.submit(run_block,*j) for j in jobs]
        for k,f in enumerate(as_completed(fs),1):
            a,b=f.result();rows.extend(a);diag.extend(b)
            if k%40==0 or k==len(fs):
                print(f'{k}/{len(fs)} blocks, {k/len(fs):.1%}, {time.monotonic()-t:.1f}s',flush=True)
    q=pd.DataFrame(rows,columns=['group','instance','method','trial','budget','best']).sort_values(['instance','method','trial','budget'])
    d=pd.DataFrame(diag).sort_values(['instance','method','trial'])
    assert len(q)==len(DATA)*len(METHODS)*R*len(AB)
    assert not q.duplicated(['instance','method','trial','budget']).any()
    assert np.all(np.diff(q.pivot(index=['instance','method','trial'],columns='budget',values='best').to_numpy(),axis=1)<=0)
    assert (d[['queue_queries','global_queries','initial_queries']].sum(axis=1)==B).all()
    assert (d.share_paid<=d.global_queries).all()
    arch=pd.read_csv(P/'archive_f02c_trials.csv.gz',float_precision='round_trip').set_index(['instance','trial','budget']).best.sort_index()
    ref=q[(q.method=='F02C')&~q.group.isin(['prospective','prospective control'])].set_index(['instance','trial','budget']).best.sort_index()
    assert arch.index.equals(ref.index) and np.array_equal(arch.to_numpy(),ref.to_numpy()),'F02C archive mismatch'
    print('All previous F02C checkpoints reproduced; budget and monotonicity verified.',flush=True)
    q.to_csv(P/'f02d_trials.csv.gz',index=False,compression='gzip')
    d.to_csv(P/'f02d_diagnostics.csv.gz',index=False,compression='gzip')
    fresh_baselines()
    print('Prospective DE and CMA-ES comparators completed.',flush=True)
if __name__=='__main__':main()
