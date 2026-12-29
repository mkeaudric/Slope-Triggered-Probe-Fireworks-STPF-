"""Recompute scores, paired landscape bootstrap and mechanism diagnostics."""
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from extension import OLD,NEW,N,R,AB,random_hit,random_mean
from new_landscapes import fresh_data
P=Path(__file__).resolve().parent
q=pd.read_csv(P/'f02b_trials.csv.gz',float_precision='round_trip')
d=pd.read_csv(P/'f02b_diagnostics.csv.gz')
f=pd.read_csv(P/'fresh_comparator_trials.csv.gz',float_precision='round_trip')
assert len(q)==48*5*R*5 and len(d)==48*5*R and len(f)==8*2*R*5
q=pd.concat([q,f],ignore_index=True)
assert not q.duplicated(['instance','method','trial','budget']).any()
assert np.all(np.diff(q.pivot(index=['instance','method','trial'],columns='budget',values='best').to_numpy(),axis=1)<=1e-12)
rows=[];randomrows=[]
for g,n,a in OLD+NEW+list(fresh_data()):
    t=q[q.instance==n].copy();mn=a.min();span=a.max()-mn;cut=np.sort(a)[N//100-1]
    t['p_opt']=t.best==mn;t['p_top']=t.best<=cut;t['mean_regret']=t.best-mn;t['normalized_mean_regret']=t.mean_regret/span
    suite={'original':'prior structured','shifted':'prior structured','heldout':'heldout'}.get(g,g)
    t['suite']=suite
    z=t.groupby(['group','suite','instance','method','budget'])[['p_opt','p_top','mean_regret','normalized_mean_regret']].mean().reset_index()
    z['trials']=R;rows.append(z)
    if g=='fresh':
        ref=np.sort(a)
        for b in AB:
            reg=random_mean(ref-mn,b)
            randomrows.append(dict(group=g,suite=suite,instance=n,method='Random exact',budget=b,p_opt=random_hit(N,int(np.sum(a==mn)),b),p_top=random_hit(N,int(np.sum(a<=cut)),b),mean_regret=reg,normalized_mean_regret=reg/span,trials=0))
a=pd.concat(rows,ignore_index=True);a.to_csv(P/'f02b_results.csv',index=False)
archive=pd.read_csv(P/'f02a_results.csv')
r=a[(a.method=='F02A radius replay')&(a.group!='fresh')].merge(archive[archive.method=='F02A radius'],on=['instance','budget'],suffixes=('_r','_arch'),validate='one_to_one')
assert len(r)==200
for m in ['p_opt','p_top','mean_regret','normalized_mean_regret']:
    assert np.allclose(r[m+'_r'],r[m+'_arch'],rtol=1e-10,atol=1e-12)
archive=pd.read_csv(P/'all_results.csv')
metrics=['p_opt','p_top','normalized_mean_regret']
def suitegroups(x):
    for label in ['prior structured','heldout','fresh','stress','unstructured']:
        yield label,x[x.suite==label]
    yield 'stress unique',x[(x.suite=='stress')&(x.instance!='Step bowl')]
    yield 'structured old',x[x.suite.isin(['prior structured','heldout'])]
    yield 'structured combined',x[x.suite.isin(['prior structured','heldout','fresh'])]
    yield 'all',x
def summaries(z):
    ss=[]
    for group,t in suitegroups(z):
        s=t.groupby(['method','budget'])[metrics].mean().reset_index()
        s['suite']=group;s['landscapes']=t.instance.nunique();ss.append(s)
    return pd.concat(ss,ignore_index=True)
comp_raw=pd.concat([a,pd.DataFrame(randomrows),archive[archive.method.isin(['STPF','DE','CMA-ES grid','Random exact','Hill climbing'])]],ignore_index=True)
comp_raw.to_csv(P/'comparison_results.csv',index=False)
# Do not include F01 or HC in combined 35/48 suite when missing prospective cases.
comp=summaries(comp_raw);comp=comp[~(comp.suite.isin(['structured combined','all'])&comp.method.isin(['STPF','Hill climbing']))]
comp.to_csv(P/'comparison_summary.csv',index=False)
rng=np.random.default_rng(2812026);boot=[]
contrasts=[('F02B Q-compass','F02A radius replay'),('F02B G-lattice','F02A radius replay'),
           ('F02B Q-lattice','F02A radius replay'),('F02B Q-lattice+peak','F02A radius replay'),
           ('F02B Q-lattice','F02B G-lattice'),('F02B Q-lattice+peak','F02B Q-lattice'),
           ('F02B Q-lattice+peak','CMA-ES grid'),('F02B Q-lattice+peak','DE')]
for suite,t in suitegroups(comp_raw):
    for b in AB:
        for metric in metrics:
            p=t[t.budget==b].pivot(index='instance',columns='method',values=metric)
            for m,ref in contrasts:
                ds=(p[m]-p[ref]).dropna().to_numpy()
                if not len(ds):continue
                samples=ds[rng.integers(len(ds),size=(10000,len(ds)))].mean(1)
                boot.append((suite,b,metric,m,ref,len(ds),ds.mean(),*np.quantile(samples,[.025,.975]),(ds>0).sum(),(ds==0).sum(),(ds<0).sum()))
pd.DataFrame(boot,columns=['suite','budget','metric','method','reference','landscapes','delta','lo','hi','positive','tie','negative']).to_csv(P/'paired_landscape_bootstrap.csv',index=False)
d['suite']=d.group.replace({'original':'prior structured','shifted':'prior structured'});ds=[]
for suite,t in suitegroups(d):
    u=t.groupby(['instance','method']).mean(numeric_only=True).groupby('method').mean(numeric_only=True)
    u['suite']=suite;ds.append(u.reset_index())
diag=pd.concat(ds,ignore_index=True);diag.to_csv(P/'diagnostics_summary.csv',index=False)
methods=['F02A radius replay','F02B Q-compass','F02B G-lattice','F02B Q-lattice','F02B Q-lattice+peak','CMA-ES grid','DE','Random exact']
colors=['#40505e','#e39530','#ce5a80','#167c66','#216bc0','#5e4390','#a3455a','#999999']
fig,axes=plt.subplots(1,2,figsize=(11.5,4.8),sharey=True)
for ax,suite in zip(axes,['structured old','fresh']):
    for i,m in enumerate(methods):
        k=comp[(comp.suite==suite)&(comp.method==m)].sort_values('budget')
        ax.plot(k.budget,100*k.p_opt,marker='o',ms=3.6,color=colors[i],label=m,lw=1.7,ls='--' if i>=5 else '-')
    ax.set_xscale('log');ax.set_xticks(AB,labels=AB);ax.set_ylim(0,100);ax.grid(alpha=.2);ax.set_xlabel('Distinct objective evaluations');ax.set_title('27 F01 structured landscapes' if suite=='structured old' else '8 prospective F02B landscapes')
axes[0].set_ylabel('Exact grid optimum hits (%)')
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False)
fig.tight_layout(rect=(0,.14,1,1));fig.savefig(P/'benchmark_comparison.png',dpi=170)
print('All old F02A radius metrics match archive; verified scoring and counts.')
print(comp[(comp.budget==500)&(comp.suite.isin(['prior structured','heldout','fresh','stress unique','unstructured','structured old','structured combined']))].to_string(index=False))
cols=['method','cpu_ms','model_attempt','model_accepted','model_too_few','model_condition','model_residual','model_fork_proposed','model_peak_proposed','model_paid','model_improved','model_new_best']
print(diag[diag.suite=='structured combined'][cols].to_string(index=False))
