"""E02: exact offline comparison of spatial encodings on a finite grid."""
from pathlib import Path
import csv
import math
import numpy as np
from e01_reference import W,N,BUDGETS,STEPS,instances,window_min,gaps,random_hit,random_mean,verify

BASE=Path(__file__).resolve().parent

def triangular(d):
    return d*(d+1)//2

def cantor(x,y):
    return triangular(x+y)+y

def cantor_inverse(c):
    d=(math.isqrt(8*c+1)-1)//2
    y=c-triangular(d)
    return d-y,y

def diagonal_start(d,n):
    if d<=n:
        return triangular(d)
    return n*n-triangular(2*n-1-d)

def dense(x,y,n=W):
    d=x+y
    return diagonal_start(d,n)+y-max(0,d-n+1)

def dense_inverse(r,n=W):
    if not 0<=r<n*n:
        raise ValueError('Rank outside grid')
    # Find the last diagonal start <= r.
    lo,hi=0,2*n-1
    while hi-lo>1:
        mid=(lo+hi)//2
        if diagonal_start(mid,n)<=r:lo=mid
        else:hi=mid
    y=r-diagonal_start(lo,n)+max(0,lo-n+1)
    return lo-y,y

def orderings(n=W):
    row=np.arange(n*n)
    x,y=row%n,row//n
    d=x+y
    raw=cantor(x,y)
    c=np.argsort(raw)
    # Alternating traversal of consecutive diagonals; addresses stay dense.
    off=y-np.maximum(0,d-n+1)
    length=np.minimum(d+1,2*n-1-d)
    zig=np.argsort(np.array([diagonal_start(int(v),n) for v in d])+np.where(d%2==0,off,length-1-off))
    # Reflect across horizontal axis before encoding.
    mirror=np.argsort(cantor(x,n-1-y))
    return {'Linear':row,'Cantor':c,'Cantor zigzag':zig,'Cantor mirror':mirror}

def run_instances():
    yield from instances()
    y,x=np.indices((W,W))
    a=(x+y-(W-1))**2+1e-6*(x-50)**2
    yield 'Diagonal sum',a
    yield 'Diagonal difference',a[::-1,:].copy()

def methods():
    orders=orderings()
    k=np.arange(N)
    for name in ('Linear','Cantor'):
        for s in STEPS:
            yield f'{name} {s}', orders[name][s*k%N]
    for name in ('Cantor zigzag','Cantor mirror'):
        yield name,orders[name]
    yield 'Random',None

def checks():
    verify()
    for n in (1,2,3,7,25,100):
        orders=orderings(n)
        for p in orders.values():
            assert np.array_equal(np.sort(p),np.arange(n*n))
        for rank,addr in enumerate(orders['Cantor']):
            x,y=int(addr%n),int(addr//n)
            assert cantor_inverse(int(cantor(x,y)))==(x,y)
            assert dense(x,y,n)==rank
            assert dense_inverse(rank,n)==(x,y)
        assert diagonal_start(2*n-1,n)==n*n
    for method,p in methods():
        if p is not None: assert np.array_equal(np.sort(p),np.arange(N))
    a=dict(run_instances())
    assert np.array_equal(np.sort(a['Diagonal sum'].ravel()),np.sort(a['Diagonal difference'].ravel()))
    # Verify both exact finite-sample gap bounds for all small subsets.
    from itertools import combinations
    for n in range(1,9):
        for k in range(1,n+1):
            for B in range(1,n+1):
                counts=[]
                for s in combinations(range(n),k):
                    g=np.diff(s,append=s[0]+n)
                    counts.append(int(np.minimum(B,g).sum()))
                assert min(counts)==min(n,k+B-1)
                assert max(counts)==min(n,k*B)

def run():
    checks()
    hist = {(r['instance'],int(r['budget']),r['step_or_random']):r for r in csv.DictReader(open(BASE/'e01_original.csv',encoding='utf8'))}
    matched=0
    with (BASE/'results.csv').open('w',newline='',encoding='utf8') as f, (BASE/'gap_metrics.csv').open('w',newline='',encoding='utf8') as gf:
        out=csv.writer(f);go=csv.writer(gf)
        out.writerow(['instance','budget','method','grid_min','n_opt','cut_1pct','n_top','p_opt','p_top','mean_regret','normalized_mean_regret'])
        go.writerow(['instance','method','n_top','largest_gap','mean_gap','gap_cv','mean_first_hit','lower_bound_B100','upper_bound_B100','first_hit_B100'])
        for name,arr in run_instances():
            a=arr.ravel().round(12);ref=np.sort(a)
            cuts=[ref[0],ref[N//100-1]]
            k,h=[int(np.sum(a<=c)) for c in cuts]
            bounds=(min(N,h+99)/N,min(N,h*100)/N)
            for method,p in methods():
                if p is not None:
                    ordered=a[p]
                    gs=[gaps(ordered,c) for c in cuts]
                    for g in gs:assert g.sum()==N and np.all(g>0)
                    g=gs[1].astype(float)
                    go.writerow([name,method,h,int(g.max()),g.mean(),g.std()/g.mean(),np.sum(g*(g+1))/(2*N),*bounds,np.minimum(g,100).sum()/N])
                else:
                    go.writerow([name,method,h,'','','',(N+1)/(h+1),*bounds,random_hit(N,h,100)])
                for B in BUDGETS:
                    if p is None:
                        hit,hit_top=[random_hit(N,t,B) for t in (k,h)]
                        regret=random_mean(ref-ref[0],B)
                    else:
                        vals=window_min(ordered,B)
                        hit,hit_top=[float(np.mean(vals<=c)) for c in cuts]
                        for g,v in zip(gs,(hit,hit_top)):
                            assert round(v*N)==np.minimum(B,g).sum()
                            assert np.isclose(v,min(N,len(g)*B)/N) or v<=min(N,len(g)*B)/N
                            assert v+1e-12>=min(N,len(g)+B-1)/N
                        regret=float(np.mean(vals-ref[0]))
                    if k==1:assert np.isclose(hit,B/N)
                    if B==N:assert hit==hit_top==1 and abs(regret)<1e-10
                    norm=regret/(ref[-1]-ref[0])
                    out.writerow([name,B,method,ref[0],k,cuts[1],h,hit,hit_top,regret,norm])
                    orig='random' if method=='Random' else method.split()[-1] if method.startswith('Linear ') else ''
                    key=(name,B,orig)
                    if key in hist:
                        row=hist[key]
                        for col,val in [('grid_min',ref[0]),('n_opt',k),('cut_1pct',cuts[1]),('n_top',h),('p_opt',hit),('p_top',hit_top),('mean_regret',regret),('normalized_mean_regret',norm)]:
                            assert np.isclose(float(row[col]),val,atol=1e-12,rtol=1e-12),(key,col)
                        matched+=1
    assert matched==440,matched
    with (BASE/'geometry.csv').open('w',newline='',encoding='utf8') as f:
        out=csv.writer(f)
        out.writerow(['method','mean_manhattan_exclude_wrap','max_manhattan_exclude_wrap','fraction_manhattan_le_2_exclude_wrap','wrap_manhattan'])
        for name,p in methods():
            if p is None:continue
            xy=np.column_stack([p%W,p//W])
            dist=np.abs(np.diff(xy,axis=0)).sum(axis=1)
            out.writerow([name,dist.mean(),dist.max(),np.mean(dist<=2),np.abs(xy[-1]-xy[0]).sum()])
    print(f'All assertions passed; reproduced all {matched} E01 rows.')

if __name__=='__main__': run()
