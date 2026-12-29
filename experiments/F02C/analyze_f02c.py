from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent
d=pd.concat([pd.read_csv(P/'timing_and_trajectory.csv.gz'),pd.read_csv(P/'large_timing.csv')],ignore_index=True);q=pd.read_csv(P/'checkpoints.csv.gz')
assert (d.groupby(['suite','instance','budget','trial']).trajectory_sha256.nunique()==1).all()
assert (q.groupby(['instance','trial','budget']).best.nunique()==1).all()
base=d.query("method=='F02B scan'")[['suite','instance','budget','trial','cpu_ms']].rename(columns={'cpu_ms':'base_ms'})
x=d.merge(base,on=['suite','instance','budget','trial'],validate='many_to_one')
x['speedup']=x.base_ms/x.cpu_ms
x['delta_ms']=x.cpu_ms-x.base_ms
x['examined']=x.examined_index+x.examined_scan
x['reduction']=1-x.examined/x.full_scan_equivalent.replace(0,np.nan)
rows=[]
for (suite,b,m),t in x.groupby(['suite','budget','method']):
    rows.append(dict(suite=suite,budget=b,method=m,trials=len(t),cpu_mean_ms=t.cpu_ms.mean(),cpu_median_ms=t.cpu_ms.median(),
                     paired_base_mean_ms=t.base_ms.mean(),ratio_of_means=t.base_ms.mean()/t.cpu_ms.mean(),
                     paired_median_speedup=t.speedup.median(),p10_speedup=t.speedup.quantile(.1),p90_speedup=t.speedup.quantile(.9),
                     mean_reduction=1-t.examined.sum()/t.full_scan_equivalent.sum() if t.full_scan_equivalent.sum()>0 else np.nan,
                     index_fraction=t.index_calls.sum()/(t.index_calls.sum()+t.scan_calls.sum()) if t.index_calls.sum()>0 else 0))
s=pd.DataFrame(rows);s.to_csv(P/'timing_summary.csv',index=False)
# Also compare all three on the same 32-seed subset.
sub=x[(x.suite=='main')&(x.trial<32)]
print('Main same-seed subset:')
print(sub.groupby('method')[['cpu_ms','speedup','reduction']].agg(['mean','median']).to_string())
print('All results:')
print(s.to_string(index=False))
p=x.groupby(['suite','budget','instance','method']).agg(cpu_mean_ms=('cpu_ms','mean'),cpu_median_ms=('cpu_ms','median'),
        paired_baseline=('base_ms','mean'),median_speedup=('speedup','median'),mean_reduction=('reduction','mean')).reset_index()
p.to_csv(P/'per_landscape_timing.csv',index=False)
# Paired landscape-bootstrap CI on aggregate CPU ratio using landscape means,
# not independent trials as population units. Timing measurements descriptive.
rng=np.random.default_rng(20261229);boot=[]
for (suite,b,m),t in x[x.method!='F02B scan'].groupby(['suite','budget','method']):
    a=t.groupby('instance')[['base_ms','cpu_ms']].mean().to_numpy();ix=rng.integers(len(a),size=(10000,len(a)))
    means=a[ix].mean(1);ratio=means[:,0]/means[:,1]
    boot.append((suite,b,m,len(a),a[:,0].mean()/a[:,1].mean(),*np.quantile(ratio,[.025,.975])))
pd.DataFrame(boot,columns=['suite','budget','method','landscapes','speedup','lo','hi']).to_csv(P/'speedup_bootstrap.csv',index=False)
micro=pd.read_csv(P/'index_microbenchmark.csv').groupby(['history','radius','method']).us_per_lookup.median().unstack()
micro['speedup']=micro['scan']/micro['hybrid'];micro.reset_index().to_csv(P/'index_microbenchmark_summary.csv',index=False)
print('Microbenchmark ratios:');print(micro.round(3).to_string())
fig,axes=plt.subplots(1,2,figsize=(10.6,4.2))
for r,t in micro.reset_index().groupby('radius'):
    axes[0].plot(t.history,t.speedup,marker='o',label=f'r={r}')
axes[0].axhline(1,color='#777777',ls='--');axes[0].set_xscale('log');axes[0].set_yscale('log');axes[0].set_xlabel('Observed points');axes[0].set_ylabel('Scan / hybrid CPU time');axes[0].set_title('Isolated neighbor queries');axes[0].legend(fontsize=8);axes[0].grid(alpha=.2)
for (m,suite),t in s[s.method!='F02B scan'].assign(grid=lambda x:np.where(x.suite=='large','512²','100²')).groupby(['method','grid']):
    axes[1].plot(t.budget,t.ratio_of_means,marker='o',label=f'{m} ({suite})')
axes[1].axhline(1,color='#777777',ls='--');axes[1].set_xscale('log');axes[1].set_xticks([500,2000,5000,20000,50000],labels=['500','2k','5k','20k','50k']);axes[1].set_xlabel('Query budget');axes[1].set_ylabel('Paired baseline / indexed CPU time');axes[1].set_title('End-to-end timing');axes[1].legend(fontsize=8);axes[1].grid(alpha=.2)
fig.tight_layout();fig.savefig(P/'scaling.png',dpi=170)
