from pathlib import Path
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from e04 import all_data,AB,N
from bench import TRIALS
BASE=Path(__file__).resolve().parent
a=pd.read_csv(BASE/'results.csv');b=pd.read_csv(BASE/'baselines.csv')
t=pd.read_csv(BASE/'trials.csv.gz',float_precision='round_trip')
assert len(a)==30*3*5 and len(b)==30*5*5 and len(t)==30*3*TRIALS*5
assert not t.duplicated(['instance','method','budget','trial']).any()
wide=t.pivot(index=['instance','method','trial'],columns='budget',values='best')
assert (np.diff(wide.to_numpy(),axis=1)<=0).all()
for group,name,arr in all_data():
    v=t[t.instance==name];minimum=arr.min();cut=np.sort(arr)[N//100-1]
    assert np.array_equal(v.hit_top.to_numpy(),(v.best<=cut).to_numpy())
    q=v.assign(opt=v.best==minimum,reg=v.best-minimum).groupby(['method','budget']).agg(p_top=('hit_top','mean'),p_opt=('opt','mean'),mean_regret=('reg','mean')).reset_index()
    q=q.merge(a[a.instance==name],on=['method','budget'],suffixes=('_check','_reported'))
    for m in ['p_top','p_opt','mean_regret']:assert np.allclose(q[m+'_check'],q[m+'_reported'],rtol=1e-10,atol=1e-12)
z=pd.concat([a,b],ignore_index=True)
z['suite']=z.group.replace({'original':'prior structured','shifted':'prior structured'})
z.to_csv(BASE/'combined_f01.csv',index=False)
metric=['p_top','p_opt','normalized_mean_regret']
s=z.groupby(['suite','method','budget'])[metric].mean().reset_index()
extra=z[(z.suite=='stress')&(z.instance!='Step bowl')].groupby(['method','budget'])[metric].mean().reset_index();extra['suite']='stress unique'
s=pd.concat([s,extra],ignore_index=True);s.to_csv(BASE/'summary.csv',index=False)
rng=np.random.default_rng(550131)
rows=[]
for suite in ('prior structured','stress','unstructured'):
    for budget in AB:
        q=z[(z.suite==suite)&(z.budget==budget)]
        for m in metric:
            p=q.pivot(index='instance',columns='method',values=m)
            for base in ('STPF no steep fork','STPF single spark','Hill climbing','DE','PSO','Adaptive directional','Random exact'):
                d=(p.STPF-p[base]).to_numpy();bootstrap=d[rng.integers(len(d),size=(10000,len(d)))].mean(1)
                rows.append((suite,budget,m,base,len(d),d.mean(),*np.quantile(bootstrap,[.025,.975])))
pd.DataFrame(rows,columns=['suite','budget','metric','comparator','landscapes','difference','q025','q975']).to_csv(BASE/'comparisons.csv',index=False)
fig,axes=plt.subplots(1,2,figsize=(12,4.6),sharex=True)
colors={'STPF':'#008d70','STPF no steep fork':'#58bfa8','STPF single spark':'#b98c00','Hill climbing':'#993bc3','DE':'#2563eb','PSO':'#c02675','Adaptive directional':'#ea580c','Random exact':'#718096'}
for ax,m in zip(axes,['p_top','p_opt']):
    for method,c in colors.items():
        q=s[(s.suite=='prior structured')&(s.method==method)]
        ax.plot(q.budget,100*q[m],'-o',label=method,color=c)
    ax.set_title('Top target' if m=='p_top' else 'Exact grid optimum');ax.set_ylabel('Probability (%)');ax.set_xlabel('Evaluations');ax.set_xscale('log');ax.set_xticks(AB,labels=list(map(str,AB)));ax.grid(alpha=.2)
fig.legend(*axes[0].get_legend_handles_labels(),ncol=4,loc='lower center',frameon=False)
fig.tight_layout(rect=(0,.12,1,1));fig.savefig(BASE/'benchmark.png',dpi=160)
print('Result counts, unique trial keys, monotonic loss, exact scoring and aggregation verified.')
print(s[s.budget.isin([100,500])].to_string(index=False))
