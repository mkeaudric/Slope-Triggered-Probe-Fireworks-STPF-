"""Isolated neighborhood query benchmark (not optimizer trials).
A fixed synthetic cloud with uniformly sampled unique lattice positions."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
import time
from pathlib import Path
import numpy as np,pandas as pd
from spatial_fireworks import SpatialConfig,SpatialFireworks,PAD,disk_offsets
P=Path(__file__).resolve().parent
def brute(o,z,r,k=24):
    dx=o.x[:o.t]-z%o.w;dy=o.y[:o.t]-z//o.w;d2=dx*dx+dy*dy
    ids=np.flatnonzero((d2>0)&(d2<=r*r))
    if len(ids)>k:ids=ids[np.argpartition(d2[ids],k-1)[:k]]
    return ids,dx[ids],dy[ids],d2[ids]
def main():
    w=512;rng=np.random.default_rng(1301);rows=[]
    for n in [500,2000,10000,50000,100000]:
        points=rng.choice(w*w,n,replace=False);centers=points[rng.integers(n,size=256)]
        o=SpatialFireworks(w,lambda z:float(z),n,np.random.default_rng(1),SpatialConfig())
        o.t=n;o.ids[:]=points;o.x[:]=points%w;o.y[:]=points//w
        o.index[(o.y+PAD)*o.stride+o.x+PAD]=np.arange(n,dtype=np.int32)
        for r in [6,12,24,36,48]:
            disk_offsets(o.stride,r)
            for z in centers[:32]:
                a=brute(o,int(z),r);b=o.neighbors(int(z),r,24)
                assert all(np.array_equal(x,y) for x,y in zip(a,b))
            for rep in range(3):
                fs=[('scan',lambda z:brute(o,z,r)),('hybrid',lambda z:o.neighbors(z,r,24))]
                if rep%2:fs=fs[::-1]
                for m,f in fs:
                    start=time.process_time_ns()
                    for z in centers:f(int(z))
                    elapsed=(time.process_time_ns()-start)/len(centers)/1000
                    rows.append(dict(history=n,radius=r,repeat=rep,method=m,us_per_lookup=elapsed,lookups=len(centers)))
        print('Completed microbenchmark',n,flush=True)
    pd.DataFrame(rows).to_csv(P/'index_microbenchmark.csv',index=False)
if __name__=='__main__':main()
