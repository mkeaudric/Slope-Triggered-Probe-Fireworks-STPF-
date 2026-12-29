"""E01. Run with Python 3.10+ and NumPy. Offline exhaustive scoring of blind schedules."""
import math
from pathlib import Path
import csv
import numpy as np
from collections import deque

W = 100
N = W*W
BASE = Path(__file__).resolve().parent
BUDGETS = (1, 10, 25, 50, 100, 200, 500, 1000, 2500, 5000, 10000)
STEPS = (1,101,6181)
def encode(x,y,w=W):
    return x+w*y
def decode(i,w=W):
    return i%w,i//w
def instances():
    j,i=np.indices((W,W))
    u,v=(i-50)/50,(j-50)/50
    x,y=5*u,5*v
    yield 'Sphere',x*x+y*y
    yield 'Rosenbrock',(1-2*u)**2+100*(2*v-(2*u)**2)**2
    a,b=5.12*u,5.12*v
    yield 'Rastrigin',20+a*a+b*b-10*(np.cos(2*np.pi*a)+np.cos(2*np.pi*b))
    yield 'Ackley',-20*np.exp(-.2*np.hypot(x,y)/np.sqrt(2))-np.exp((np.cos(2*np.pi*x)+np.cos(2*np.pi*y))/2)+20+np.e
    yield 'Himmelblau',(x*x+y-11)**2+(x+y*y-7)**2
    yield 'Gaussian mixture',-sum(A*np.exp(-((x-c)**2+(y-d)**2)/(2*s*s)) for A,c,d,s in [(1,2,1,.5),(.94,-2,-2,.85),(.80,-2,3,.4)])
    yield 'Random',np.random.default_rng(20261227).random((W,W))
    yield 'Symmetry',(x*x-4)**2+(y*y-4)**2
    yield 'Vertical',x*x+1e-6*y*y
    yield 'Horizontal',y*y+1e-6*x*x

def window_min(a,b):
    """Best loss for each circular start. O(N) by monotone queue."""
    q=deque()
    out=np.empty(len(a))
    for t in range(len(a)+b-1):
        if q and q[0][0]<=t-b: q.popleft()
        z=a[t%len(a)]
        while q and q[-1][1]>=z: q.pop()
        q.append((t,z))
        if t>=b-1: out[t-b+1]=q[0][1]
    return out

def gaps(a,cut):
    idx=np.flatnonzero(a<=cut)
    return np.diff(idx,append=idx[0]+len(a))

def random_hit(n,k,b):
    return 1-math.comb(n-k,b)/math.comb(n,b)
def random_mean(sorted_a,b):
    # P(minimum rank = 1) = b/N, then use successive ratios.
    n=len(sorted_a)
    m=np.arange(n-1,b-1,-1,dtype=float)
    p=np.r_[b/n,(b/n)*np.cumprod((m-b+1)/m)]
    assert abs(p.sum()-1)<1e-10
    return float(np.sum(p*sorted_a[:len(p)]))

def verify():
    i=np.arange(N)
    x,y=decode(i)
    assert np.array_equal(encode(x,y),i)
    assert len(set(zip(x,y)))==N and x.min()==y.min()==0 and x.max()==y.max()==W-1
    assert np.array_equal(encode(*decode(i,80),80),i)
    for s in STEPS: assert math.gcd(N,s)==1
    from itertools import combinations
    a=np.array([5.,1.,7.,3.,4.,1.,8.])
    for b in range(1,len(a)+1):
        assert np.array_equal(window_min(a,b),[min(a[(t+np.arange(b))%len(a)]) for t in range(len(a))])
        sample=[min(c) for c in combinations(a,b)]
        assert np.isclose(np.mean(sample),random_mean(np.sort(a),b))
        assert np.isclose(np.mean(np.array(sample)==1),random_hit(len(a),2,b))

def run():
    verify()
    with (BASE/'results.csv').open('w',newline='',encoding='utf-8') as f:
        out=csv.writer(f)
        out.writerow(['instance','budget','step_or_random','grid_min','n_opt','cut_1pct','n_top','p_opt','p_top','mean_regret','normalized_mean_regret'])
        for name,arr in instances():
            # Rounding for numerical symmetry, ties included at all thresholds.
            a=np.round(arr.ravel(),12)
            ref=np.sort(a)
            cuts=[ref[0],ref[N//100-1]]
            k,h=[int(np.sum(a<=c)) for c in cuts]
            for b in BUDGETS:
                for step in (*STEPS,'random'):
                    if step=='random':
                        p,q=[random_hit(N,n,b) for n in (k,h)]
                        regret=random_mean(ref-ref[0],b)
                    else:
                        ordered=a[(step*np.arange(N))%N]
                        vals=window_min(ordered,b)
                        p,q=[float(np.mean(vals<=c)) for c in cuts]
                        for c,prob in zip(cuts,(p,q)):
                            assert round(prob*N)==np.minimum(b,gaps(ordered,c)).sum()
                        regret=float(np.mean(vals-ref[0]))
                    if k==1: assert np.isclose(p,b/N)
                    if b==N: assert p==q==1 and abs(regret)<1e-10
                    out.writerow([name,b,step,ref[0],k,cuts[1],h,p,q,regret,regret/(ref[-1]-ref[0])])
    print('Checks passed. See results.csv')
if __name__=='__main__': run()
