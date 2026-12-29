import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import argparse,time
import numpy as np,pandas as pd
import e04
from extension import OLD,NEW,AB,W,N,R,cma_batch,random_hit,random_mean
from new_landscapes import fresh_data
from curvature_fireworks import CurvatureConfig,optimize_curvature
from adaptive_fireworks import AdaptiveConfig,optimize_adaptive
P=Path(__file__).resolve().parent
METHODS={
 'F02A radius replay':CurvatureConfig(),
 'F02B Q-compass':CurvatureConfig(mode='compass'),
 'F02B G-lattice':CurvatureConfig(mode='gradient_lattice'),
 'F02B Q-lattice':CurvatureConfig(mode='quadratic_lattice'),
 'F02B Q-lattice+peak':CurvatureConfig(mode='quadratic_lattice',peak_model=True),
}
DATA=OLD+NEW+list(fresh_data())
B=max(AB)
def run_block(i,method,start,stop):
    g,n,a=DATA[i];cfg=METHODS[method];rows=[];diagnostics=[]
    for j in range(start,stop):
        seed=(100000 if i<len(OLD) else (720000 if i<len(OLD)+len(NEW) else 910000))+i*1000+j
        t=time.process_time_ns();hist,opt=optimize_curvature(W,lambda z:-a[z],B,seed,cfg)
        ms=(time.process_time_ns()-t)/1e6
        if method=='F02A radius replay' and j==0:
            ref,original=optimize_adaptive(W,lambda z:-a[z],B,seed,AdaptiveConfig(adaptive_radius=True))
            assert np.array_equal(hist,ref) and np.array_equal(opt.ids,original.ids)
        for b in AB:rows.append((g,n,method,j,b,-hist[b-1]))
        diagnostics.append(dict(group=g,instance=n,method=method,trial=j,cpu_ms=ms,**opt.stats))
    return rows,diagnostics
def fresh_baselines():
    rows=[]
    for i,(g,n,a) in enumerate(fresh_data()):
        # Match comparator configurations in F01, separate seeded RNG streams.
        e04.R=R;e04.RR=np.arange(R)
        out,_=e04.simulate(a,'DE',960000+i)
        de=np.array([out[b] for b in AB]).T
        cma,_=cma_batch(a,970000+i)
        for method,res in [('DE',de),('CMA-ES grid',cma)]:
            assert res.shape==(R,len(AB)) and np.all(np.diff(res,axis=1)<=1e-12)
            for j,row in enumerate(res):
                rows.extend((g,n,method,j,b,v) for b,v in zip(AB,row))
    pd.DataFrame(rows,columns=['group','instance','method','trial','budget','best']).to_csv(P/'fresh_comparator_trials.csv.gz',index=False,compression='gzip')
def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=6);args=p.parse_args()
    jobs=[(i,m,start,min(start+32,R)) for i in range(len(DATA)) for m in METHODS for start in range(0,R,32)]
    rows=[];diag=[];t=time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        fs=[pool.submit(run_block,*j) for j in jobs]
        for k,f in enumerate(as_completed(fs),1):
            a,b=f.result();rows.extend(a);diag.extend(b)
            if k%40==0 or k==len(fs):print(f'{k}/{len(fs)} blocks, {k/len(fs):.1%}, {time.monotonic()-t:.1f}s',flush=True)
    cols=['group','instance','method','trial','budget','best']
    q=pd.DataFrame(rows,columns=cols).sort_values(['instance','method','trial','budget'])
    s=pd.DataFrame(diag).sort_values(['instance','method','trial'])
    assert len(q)==len(DATA)*len(METHODS)*R*len(AB)
    assert not q.duplicated(['instance','method','trial','budget']).any()
    assert np.all(np.diff(q.pivot(index=['instance','method','trial'],columns='budget',values='best').to_numpy(),axis=1)<=0)
    assert (s[['queue_queries','global_queries','initial_queries']].sum(axis=1)==B).all()
    assert (s.model_paid<=s.model_fork_proposed+s.model_peak_proposed).all()
    arch=pd.read_csv(P/'f02a_trials.csv.gz',float_precision='round_trip').query("method=='F02A radius'").set_index(['instance','trial','budget']).best.sort_index()
    replay=q[(q.method=='F02A radius replay')&(q.group!='fresh')].set_index(['instance','trial','budget']).best.sort_index()
    assert arch.index.equals(replay.index) and np.array_equal(arch.to_numpy(),replay.to_numpy()),'radius replay mismatch'
    print('Exact F02A radius checkpoint replay verified for all 40 x 128 old trials.',flush=True)
    q.to_csv(P/'f02b_trials.csv.gz',index=False,compression='gzip');s.to_csv(P/'f02b_diagnostics.csv.gz',index=False,compression='gzip')
    print('Unique-query, monotone incumbent, model budget assertions passed. Fresh DE/CMA baselines...',flush=True)
    fresh_baselines()
    print('Fresh comparator assertions passed.',flush=True)
if __name__=='__main__':main()
