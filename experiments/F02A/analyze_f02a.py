"""Recompute every score; paired bootstrap across 40 fixed landscapes."""
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from extension import OLD,NEW,N,R,AB
P=Path(__file__).resolve().parent
q=pd.read_csv(P/'f02a_trials.csv.gz',float_precision='round_trip')
d=pd.read_csv(P/'f02a_diagnostics.csv.gz')
assert len(q)==40*4*R*5 and len(d)==40*4*R
rows=[]
for g,n,a in OLD+NEW:
    t=q[q.instance==n].copy();mn=a.min();span=a.max()-mn;cut=np.sort(a)[N//100-1]
    t['p_opt']=t.best==mn;t['p_top']=t.best<=cut;t['mean_regret']=t.best-mn
    t['normalized_mean_regret']=t.mean_regret/span
    t['suite']={'original':'prior structured','shifted':'prior structured','heldout':'heldout'}.get(g,g)
    z=t.groupby(['group','suite','instance','method','budget'])[['p_opt','p_top','mean_regret','normalized_mean_regret']].mean().reset_index()
    z['trials']=R;rows.append(z)
a=pd.concat(rows,ignore_index=True)
a.to_csv(P/'f02a_results.csv',index=False)
arch=pd.read_csv(P/'all_results.csv')
r=a[a.method=='F01 replay'].merge(arch[arch.method=='STPF'],on=['instance','budget'],suffixes=('_r','_arch'),validate='one_to_one')
assert len(r)==200
for m in ['p_opt','p_top','mean_regret','normalized_mean_regret']:
    assert np.allclose(r[m+'_r'],r[m+'_arch'],rtol=1e-10,atol=1e-12)
def suitegroups(x):
    for label in ['prior structured','heldout','stress','unstructured']:
        yield label,x[x.suite==label]
    yield 'stress unique',x[(x.suite=='stress')&(x.instance!='Step bowl')]
    yield 'structured combined',x[x.suite.isin(['prior structured','heldout'])]
    yield 'all',x
metrics=['p_opt','p_top','normalized_mean_regret']
def summaries(z):
    ss=[]
    for group,t in suitegroups(z):
        s=t.groupby(['method','budget'])[metrics].mean().reset_index()
        s['suite']=group;s['landscapes']=t.instance.nunique();ss.append(s)
    return pd.concat(ss,ignore_index=True)
summ=summaries(a);summ.to_csv(P/'f02a_summary.csv',index=False)
comp=summaries(pd.concat([a,arch[arch.method.isin(['DE','CMA-ES grid','Random exact','Hill climbing','FWA floor grid'])]],ignore_index=True))
comp.to_csv(P/'comparison_summary.csv',index=False)
piv=a.pivot(index=['suite','instance','budget'],columns='method',values=metrics)
rng=np.random.default_rng(2512026);boot=[]
for suite,t in suitegroups(a):
    for b in AB:
        for metric in metrics:
            p=t[t.budget==b].pivot(index='instance',columns='method',values=metric)
            for m in ['F02A radius','F02A step','F02A both']:
                ds=(p[m]-p['F01 replay']).to_numpy()
                samples=ds[rng.integers(len(ds),size=(10000,len(ds)))].mean(1)
                boot.append((suite,b,metric,m,len(ds),ds.mean(),*np.quantile(samples,[.025,.975]),(ds>0).sum(),(ds==0).sum(),(ds<0).sum()))
            # Factorial interaction (both - radius - step + baseline).
            ds=(p['F02A both']-p['F02A radius']-p['F02A step']+p['F01 replay']).to_numpy()
            samples=ds[rng.integers(len(ds),size=(10000,len(ds)))].mean(1)
            boot.append((suite,b,metric,'interaction',len(ds),ds.mean(),*np.quantile(samples,[.025,.975]),(ds>0).sum(),(ds==0).sum(),(ds<0).sum()))
pd.DataFrame(boot,columns=['suite','budget','metric','method','landscapes','delta','lo','hi','positive','tie','negative']).to_csv(P/'paired_landscape_bootstrap.csv',index=False)
d['suite']=d.group.replace({'original':'prior structured','shifted':'prior structured'})
ds=[]
for suite,t in suitegroups(d):
    u=t.groupby(['instance','method']).mean(numeric_only=True).groupby('method').mean(numeric_only=True)
    u['suite']=suite;ds.append(u.reset_index())
diag=pd.concat(ds,ignore_index=True);diag.to_csv(P/'diagnostics_summary.csv',index=False)
colors=['#303946','#2d8b73','#d48230','#326bb8','#5e4390','#a3455a','#a3a3a3']
methods=['F01 replay','F02A radius','F02A step','F02A both','CMA-ES grid','DE','Random exact']
fig,axes=plt.subplots(1,2,figsize=(11,4.5),sharey=True)
for ax,suite in zip(axes,['prior structured','heldout']):
    for i,m in enumerate(methods):
        k=comp[(comp.suite==suite)&(comp.method==m)].sort_values('budget')
        ax.plot(k.budget,100*k.p_opt,marker='o',ms=4,color=colors[i],label=m,lw=1.8,ls='--' if i>=4 else '-')
    ax.set_xscale('log');ax.set_xticks(AB,labels=AB);ax.set_ylim(0,100);ax.grid(alpha=.2);ax.set_xlabel('Distinct objective evaluations');ax.set_title('17 prior structured landscapes' if suite=='prior structured' else '10 additional F01 landscapes')
axes[0].set_ylabel('Exact grid optimum hits (%)')
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False)
fig.tight_layout(rect=(0,.13,1,1));fig.savefig(P/'comparison.png',dpi=170)
print('All F01 metrics match archive; scoring verified.')
print(comp[(comp.budget==500)&(comp.suite.isin(['prior structured','heldout','stress unique','unstructured','structured combined']))].to_string(index=False))
print(diag[diag.suite=='structured combined'][['method','cpu_ms','radius4','radius8','radius16','bursts','grow_attempt','grow_success','coarse_sparks']].to_string(index=False))
