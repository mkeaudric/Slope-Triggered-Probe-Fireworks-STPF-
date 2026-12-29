import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import argparse,time,hashlib
import numpy as np,pandas as pd
from extension import OLD,NEW,AB,W,R
from new_landscapes import fresh_data
from curvature_fireworks import CurvatureConfig,optimize_curvature
from spatial_fireworks import SpatialConfig,optimize_spatial
P=Path(__file__).resolve().parent
DATA=OLD+NEW+list(fresh_data())
BASE=CurvatureConfig(mode='quadratic_lattice',peak_model=True)
CONFIG={'F02C spatial':SpatialConfig(),'F02C full':SpatialConfig(dense_frontier=True)}
def seed_for(i,j):return (100000 if i<len(OLD) else 720000 if i<len(OLD)+len(NEW) else 910000)+1000*i+j
def run_job(i,start,stop,budget,suite):
    g,n,a=DATA[i];rows=[];checkpoints=[]
    for j in range(start,stop):
        methods=['F02B scan','F02C spatial','F02C full'] if suite=='scaling' or j<32 else ['F02B scan','F02C full']
        # Rotate first method deterministically, reducing ordering bias.
        shift=j%len(methods);methods=methods[shift:]+methods[:shift]
        outputs={}
        for m in methods:
            cpu=time.process_time_ns()
            if m=='F02B scan':h,o=optimize_curvature(W,lambda z:-a[z],budget,seed_for(i,j),BASE)
            else:h,o=optimize_spatial(W,lambda z:-a[z],budget,seed_for(i,j),CONFIG[m])
            elapsed=(time.process_time_ns()-cpu)/1e6
            outputs[m]=(h,o)
            digest=hashlib.sha256(o.ids.astype('<i8',copy=False).tobytes()).hexdigest()
            rows.append(dict(suite=suite,group=g,instance=n,trial=j,budget=budget,method=m,cpu_ms=elapsed,trajectory_sha256=digest,**o.stats))
            if suite=='main':
                checkpoints.extend((g,n,m,j,b,-h[b-1]) for b in AB)
        ref,ro=outputs['F02B scan']
        for m,(h,o) in outputs.items():
            assert np.array_equal(h,ref),(i,j,m,'history')
            assert np.array_equal(o.ids,ro.ids),(i,j,m,'trajectory')
            assert all(o.stats[k]==v for k,v in ro.stats.items()),(i,j,m,'stats')
    return rows,checkpoints
def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=6);args=p.parse_args()
    jobs=[(i,j,min(j+8,R),500,'main') for i in range(len(DATA)) for j in range(0,R,8)]
    # Fixed scaling cases span smooth, rugged, narrow valleys, and random control.
    target=['Sphere','Rastrigin','H01 rotated ill-conditioned','J04 rotated curved valley','J05 sinusoidal valley','New iid']
    lookup={n:i for i,(g,n,a) in enumerate(DATA)}
    assert all(n in lookup for n in target)
    jobs += [(lookup[n],0,4,b,'scaling') for n in target for b in [2000,5000]]
    rows=[];checkpoints=[];t=time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        fs=[pool.submit(run_job,*j) for j in jobs]
        for k,f in enumerate(as_completed(fs),1):
            a,b=f.result();rows.extend(a);checkpoints.extend(b)
            if k%40==0 or k==len(fs):print(f'{k}/{len(fs)} jobs, {time.monotonic()-t:.1f}s',flush=True)
    d=pd.DataFrame(rows).sort_values(['suite','instance','budget','trial','method'])
    q=pd.DataFrame(checkpoints,columns=['group','instance','method','trial','budget','best']).sort_values(['instance','trial','budget','method'])
    arch=pd.read_csv(P/'f02b_trials.csv.gz',float_precision='round_trip').query("method=='F02B Q-lattice+peak'").set_index(['instance','trial','budget']).best.sort_index()
    ref=q[q.method=='F02B scan'].set_index(['instance','trial','budget']).best.sort_index()
    assert arch.index.equals(ref.index) and np.array_equal(arch.to_numpy(),ref.to_numpy()),'archived F02B mismatch'
    assert (d[['initial_queries','global_queries','queue_queries']].sum(axis=1)==d.budget).all()
    assert not d.duplicated(['suite','instance','budget','trial','method']).any()
    assert len(d[d.suite=='main'])==48*(128*2+32)
    assert len(d[d.suite=='scaling'])==6*2*4*3
    assert (d.groupby(['suite','instance','budget','trial']).trajectory_sha256.nunique()==1).all()
    d.to_csv(P/'timing_and_trajectory.csv.gz',index=False,compression='gzip')
    q.to_csv(P/'checkpoints.csv.gz',index=False,compression='gzip')
    print('All 6144 baseline/optimized complete 500-query trajectories, archived checkpoints, and scaling paths verified; spatial-only subset also exact.',flush=True)
if __name__=='__main__':main()
