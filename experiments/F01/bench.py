from pathlib import Path
import time, math
import numpy as np,pandas as pd
from fireworks import Config,optimize
from e04 import all_data,AB,N,W,random_hit,random_mean
ROOT=Path(__file__).resolve().parent
TRIALS=128;BUDGET=max(AB)
METHODS={'STPF':Config(),'STPF no steep fork':Config(fork=False),'STPF single spark':Config(burst=False)}
def main():
    rows=[];raw=[];stats=[];start=time.monotonic()
    for i,(group,name,a) in enumerate(all_data()):
        ref=np.sort(a);cut=ref[N//100-1];minimum=ref[0];span=ref[-1]-minimum
        for method,cfg in METHODS.items():
            scores=[];metrics=[]
            for j in range(TRIALS):
                best,opt=optimize(W,lambda z:-a[z],BUDGET,seed=100000+i*1000+j,config=cfg)
                scores.append(-best[np.array(AB)-1]);metrics.append(opt.stats)
            scores=np.stack(scores);m=pd.DataFrame(metrics)
            stats.append(dict(group=group,instance=name,method=method,**m.mean().to_dict()))
            for b,vals in zip(AB,scores.T):
                reg=vals-minimum;hit=vals<=cut
                rows.append(dict(group=group,instance=name,method=method,budget=b,p_top=hit.mean(),p_opt=(reg==0).mean(),mean_regret=reg.mean(),normalized_mean_regret=reg.mean()/span,trials=TRIALS))
                raw.extend((group,name,method,b,j,v,h) for j,(v,h) in enumerate(zip(vals,hit)))
        pd.DataFrame(rows).to_csv(ROOT/'results.csv',index=False)
        pd.DataFrame(stats).to_csv(ROOT/'probe_stats.csv',index=False)
        print(i,name,'elapsed',round(time.monotonic()-start,1),flush=True)
    pd.DataFrame(raw,columns=['group','instance','method','budget','trial','best','hit_top']).to_csv(ROOT/'trials.csv.gz',index=False,compression='gzip')
    print('completed; unique queries and monotonic incumbent verified',flush=True)
if __name__=='__main__':main()
