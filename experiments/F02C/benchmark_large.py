"""End-to-end scaling on broader 512x512 grids; no claims of optimizer-superiority."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import time,hashlib
import numpy as np,pandas as pd
from curvature_fireworks import CurvatureConfig,optimize_curvature
from spatial_fireworks import SpatialConfig,optimize_spatial
W=512;P=Path(__file__).resolve().parent
x,y=np.meshgrid(np.linspace(-1,1,W),np.linspace(-1,1,W))
u=np.cos(.49)*(x-.173)-np.sin(.49)*(y+.227)
v=np.sin(.49)*(x-.173)+np.cos(.49)*(y+.227)
DATA={
 'L01 anisotropic quadratic':-(u*u+100*v*v).ravel(),
 'L02 curved valley':-(u*u+90*(v-1.3*u*u)**2).ravel(),
 'L03 rotated Rastrigin':-(u*u+v*v+.2*(2-np.cos(20*u)-np.cos(20*v))).ravel(),
}
def job(n,b,trial):
    a=DATA[n];seed=20261229+trial;rows=[];paths={}
    methods=['F02B scan','F02C full']
    if trial%2:methods=methods[::-1]
    for m in methods:
        start=time.process_time_ns()
        if m=='F02B scan':h,o=optimize_curvature(W,lambda z:a[z],b,seed,CurvatureConfig(mode='quadratic_lattice',peak_model=True))
        else:h,o=optimize_spatial(W,lambda z:a[z],b,seed,SpatialConfig(dense_frontier=True))
        cpu=(time.process_time_ns()-start)/1e6
        digest=hashlib.sha256(o.ids.astype('<i8',copy=False).tobytes()).hexdigest()
        paths[m]=(h,o)
        rows.append(dict(suite='large',group='large',instance=n,trial=trial,budget=b,method=m,cpu_ms=cpu,trajectory_sha256=digest,**o.stats))
    h0,o0=paths['F02B scan'];h1,o1=paths['F02C full']
    assert np.array_equal(h0,h1) and np.array_equal(o0.ids,o1.ids)
    assert all(o1.stats[k]==v for k,v in o0.stats.items())
    return rows
if __name__=='__main__':
    jobs=[(n,b,j) for n in DATA for b in [5000,20000,50000] for j in [0,1]]
    out=[];start=time.monotonic()
    with ProcessPoolExecutor(max_workers=6) as ex:
        fs=[ex.submit(job,*args) for args in jobs]
        for i,f in enumerate(as_completed(fs),1):
            rows=f.result();out.extend(rows)
            print(i,'/',len(fs), rows[0]['instance'], rows[0]['budget'],round(time.monotonic()-start,1),flush=True)
    d=pd.DataFrame(out).sort_values(['instance','budget','trial','method'])
    assert len(d)==36 and (d.groupby(['instance','budget','trial']).trajectory_sha256.nunique()==1).all()
    d.to_csv(P/'large_timing.csv',index=False)
    print('All 18 long paired trajectories identical.',flush=True)
