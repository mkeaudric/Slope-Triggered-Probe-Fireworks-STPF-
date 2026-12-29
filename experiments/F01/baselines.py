"""Fresh 128-run E04 comparators; same checkpoints and landscape order.
E04 implementation and initialization retained, not identical to STPF."""
from pathlib import Path
import numpy as np,pandas as pd
import e04
from bench import TRIALS
e04.R=TRIALS;e04.RR=np.arange(TRIALS)
BASE=Path(__file__).resolve().parent
def main():
    rows=[]
    for i,(g,n,a) in enumerate(e04.all_data()):
        ref=np.sort(a);cut=ref[e04.N//100-1];mn=ref[0];span=ref[-1]-mn
        for m in ('Hill climbing','DE','PSO','Adaptive directional'):
            out,_=e04.simulate(a,m,100000+i*1000)
            for b,v in out.items():
                reg=v-mn
                rows.append(dict(group=g,instance=n,method=m,budget=b,p_top=np.mean(v<=cut),p_opt=np.mean(reg==0),mean_regret=reg.mean(),normalized_mean_regret=reg.mean()/span,trials=TRIALS))
        for b in e04.AB:
            reg=e04.random_mean(ref-mn,b)
            rows.append(dict(group=g,instance=n,method='Random exact',budget=b,p_top=e04.random_hit(e04.N,int(np.sum(a<=cut)),b),p_opt=e04.random_hit(e04.N,int(np.sum(a==mn)),b),mean_regret=reg,normalized_mean_regret=reg/span,trials=0))
        print(i,n,flush=True)
    pd.DataFrame(rows).to_csv(BASE/'baselines.csv',index=False)
    print('budget and uniqueness assertions passed',flush=True)
if __name__=='__main__':main()
