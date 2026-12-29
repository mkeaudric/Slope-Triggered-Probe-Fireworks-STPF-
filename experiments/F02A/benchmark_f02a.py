import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import argparse,time
import numpy as np,pandas as pd
from extension import OLD,NEW,AB,W,N,R
from adaptive_fireworks import AdaptiveConfig,optimize_adaptive
from fireworks import optimize
P=Path(__file__).resolve().parent
METHODS={
 'F01 replay':AdaptiveConfig(),
 'F02A radius':AdaptiveConfig(adaptive_radius=True),
 'F02A step':AdaptiveConfig(adaptive_step=True),
 'F02A both':AdaptiveConfig(adaptive_radius=True,adaptive_step=True)
}
DATA=OLD+NEW
B=max(AB)
def run_block(i,method,start,stop):
    g,n,a=DATA[i];cfg=METHODS[method];rows=[];diagnostics=[]
    for j in range(start,stop):
        seed=(100000 if i<len(OLD) else 720000)+i*1000+j
        t=time.process_time_ns();hist,opt=optimize_adaptive(W,lambda z:-a[z],B,seed,cfg)
        ms=(time.process_time_ns()-t)/1e6
        if method=='F01 replay' and j==0:
            ref,original=optimize(W,lambda z:-a[z],B,seed)
            assert np.array_equal(hist,ref) and np.array_equal(opt.ids,original.ids)
        for b in AB:rows.append((g,n,method,j,b,-hist[b-1]))
        diagnostics.append(dict(group=g,instance=n,method=method,trial=j,cpu_ms=ms,**opt.stats))
    return rows,diagnostics

def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=6);p.add_argument('--trials',type=int,default=R)
    args=p.parse_args()
    jobs=[(i,m,start,min(start+32,args.trials)) for i in range(len(DATA)) for m in METHODS for start in range(0,args.trials,32)]
    rows=[];diag=[];t=time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        fs=[pool.submit(run_block,*j) for j in jobs]
        for k,f in enumerate(as_completed(fs),1):
            a,b=f.result();rows.extend(a);diag.extend(b)
            if k%32==0 or k==len(fs):print(f'{k}/{len(fs)} blocks, {k/len(fs):.1%}, {time.monotonic()-t:.1f}s',flush=True)
    cols=['group','instance','method','trial','budget','best']
    q=pd.DataFrame(rows,columns=cols).sort_values(['instance','method','trial','budget'])
    s=pd.DataFrame(diag).sort_values(['instance','method','trial'])
    assert len(q)==len(DATA)*len(METHODS)*args.trials*len(AB)
    assert not q.duplicated(['instance','method','trial','budget']).any()
    assert np.all(np.diff(q.pivot(index=['instance','method','trial'],columns='budget',values='best').to_numpy(),axis=1)<=0)
    assert (s[['queue_queries','global_queries','initial_queries']].sum(axis=1)==B).all()
    if args.trials==R:
        old=pd.read_csv(P/'trials.csv.gz',float_precision='round_trip').query("method=='STPF'")
        new=pd.read_csv(P/'extension_trials.csv.gz',float_precision='round_trip').query("method=='STPF'")
        arch=pd.concat([old,new]).set_index(['instance','trial','budget']).best.sort_index()
        replay=q[q.method=='F01 replay'].set_index(['instance','trial','budget']).best.sort_index()
        assert arch.index.equals(replay.index) and np.array_equal(arch.to_numpy(),replay.to_numpy()),'F01 replay mismatch'
        print('Exact archived STPF checkpoint replay verified for all 40 x 128 trials.',flush=True)
    q.to_csv(P/'f02a_trials.csv.gz',index=False,compression='gzip');s.to_csv(P/'f02a_diagnostics.csv.gz',index=False,compression='gzip')
    print('Verified paid query budgets, unique trial keys and monotone incumbent.',flush=True)
if __name__=='__main__':main()
