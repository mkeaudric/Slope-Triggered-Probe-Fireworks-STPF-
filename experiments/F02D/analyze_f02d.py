"""Score paid evaluations only. Baselines for old landscapes from archived F02B;
new baselines are independently rerun. All STPF variants paired by seed."""
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from benchmark_f02d import DATA,PREVIOUS,METHODS
from extension import AB,N,R,random_hit,random_mean
P=Path(__file__).resolve().parent
q=pd.read_csv(P/'f02d_trials.csv.gz',float_precision='round_trip')
d=pd.read_csv(P/'f02d_diagnostics.csv.gz')
f=pd.read_csv(P/'prospective_comparators.csv.gz',float_precision='round_trip')
assert len(q)==57*5*R*5 and len(d)==57*5*R and len(f)==9*2*R*5
assert not q.duplicated(['instance','trial','method','budget']).any()
q=pd.concat([q,f],ignore_index=True)
def suite_label(g):
    return {'original':'prior structured','shifted':'prior structured'}.get(g,g)
rows=[]
for g,n,a in DATA:
    t=q[q.instance==n].copy();mn=a.min();span=a.max()-mn;cut=np.sort(a)[N//100-1]
    t['p_opt']=t.best==mn;t['p_top']=t.best<=cut;t['mean_regret']=t.best-mn;t['normalized_mean_regret']=t.mean_regret/span
    t['suite']=suite_label(g)
    s=t.groupby(['group','suite','instance','method','budget'])[['p_opt','p_top','mean_regret','normalized_mean_regret']].mean().reset_index()
    s['trials']=R;rows.append(s)
    if g.startswith('prospective'):
        refs=[]
        for b in AB:
            reg=random_mean(np.sort(a)-mn,b)
            refs.append(dict(group=g,suite=suite_label(g),instance=n,method='Random exact',budget=b,
                         p_opt=random_hit(N,int(np.sum(a==mn)),b),p_top=random_hit(N,int(np.sum(a<=cut)),b),
                         mean_regret=reg,normalized_mean_regret=reg/span,trials=0))
        rows.append(pd.DataFrame(refs))
arch=pd.read_csv(P/'archive_comparison_results.csv')
a=pd.concat(rows+[arch[arch.method.isin(['CMA-ES grid','DE','Random exact'])]],ignore_index=True)
assert not a.duplicated(['instance','method','budget']).any()
assert len(a)==57*8*5
ref=arch[arch.method=='F02B Q-lattice+peak'].set_index(['instance','budget']).sort_index()
r=a[(a.method=='F02C')&~a.group.str.startswith('prospective')].set_index(['instance','budget']).sort_index()
assert ref.index.equals(r.index)
for m in ['p_opt','p_top','mean_regret','normalized_mean_regret']:
    assert np.allclose(ref[m],r[m],rtol=1e-10,atol=1e-12)
a.to_csv(P/'f02d_results.csv',index=False)
def groups(t):
    for label in ['prior structured','heldout','fresh','prospective','stress','unstructured','prospective control']:
        yield label,t[t.suite==label]
    yield 'structured old',t[t.suite.isin(['prior structured','heldout','fresh'])]
    yield 'structured combined',t[t.suite.isin(['prior structured','heldout','fresh','prospective'])]
    yield 'stress unique',t[(t.suite=='stress')&(t.instance!='Step bowl')]
    yield 'controls combined',t[t.suite.isin(['unstructured','prospective control'])]
    yield 'all',t
metrics=['p_opt','p_top','normalized_mean_regret']
summary=[];boot=[]
rng=np.random.default_rng(402042)
for suite,t in groups(a):
    s=t.groupby(['method','budget'])[metrics].mean().reset_index()
    s['suite']=suite;s['landscapes']=t.instance.nunique();summary.append(s)
    for b in AB:
        for metric in metrics:
            piv=t[t.budget==b].pivot(index='instance',columns='method',values=metric)
            for method in list(METHODS)[1:]:
                for comparator in ['F02C','CMA-ES grid','DE']:
                    ds=(piv[method]-piv[comparator]).to_numpy()
                    assert np.isfinite(ds).all()
                    sims=ds[rng.integers(len(ds),size=(10000,len(ds)))].mean(axis=1)
                    boot.append((suite,b,metric,method,comparator,len(ds),ds.mean(),*np.quantile(sims,[.025,.975]),(ds>0).sum(),(ds==0).sum(),(ds<0).sum()))
summary=pd.concat(summary,ignore_index=True);summary.to_csv(P/'comparison_summary.csv',index=False)
bt=pd.DataFrame(boot,columns=['suite','budget','metric','method','reference','landscapes','delta','lo','hi','positive','tie','negative'])
bt.to_csv(P/'paired_landscape_bootstrap.csv',index=False)
d['suite']=d.group.map(suite_label)
diags=[]
for suite,t in groups(d):
    s=t.groupby('method').mean(numeric_only=True)
    # A ratio of totals, not a mean of unstable per-run proportions.
    g=t.groupby('method').sum(numeric_only=True)
    for pref in ('share','relay','transport','consensus'):
        s[f'{pref}_accept_rate']=g[f'{pref}_paid']/g[f'{pref}_attempt'].replace(0,np.nan)
        s[f'{pref}_anchor_rate']=g[f'{pref}_improved_anchor']/g[f'{pref}_paid'].replace(0,np.nan)
        s[f'{pref}_best_rate']=g[f'{pref}_new_best']/g[f'{pref}_paid'].replace(0,np.nan)
    s['random_best_rate']=g.random_new_best/(g.global_queries-g.share_paid).replace(0,np.nan)
    s.loc['F02C','random_best_rate']=np.nan # disabled mode did not instrument random wins
    s['suite']=suite;diags.append(s.reset_index())
diag=pd.concat(diags,ignore_index=True)
diag.to_csv(P/'diagnostics_summary.csv',index=False)
# Descriptive per-trial matched outcomes at 500. Same seed, not independent within landscape.
exact={n:float(a.min()) for _,n,a in DATA}
r=q[q.budget==500].copy();r['hit']=r.best==r.instance.map(exact)
p=r[r.method.isin(METHODS)].pivot(index=['instance','trial'],columns='method',values='hit')
paired=[]
for m in list(METHODS)[1:]:
    for n,t in p.groupby(level=0):
        paired.append(dict(instance=n,method=m,win=int((t[m]&~t.F02C).sum()),loss=int((~t[m]&t.F02C).sum()),both=int((t[m]&t.F02C).sum()),neither=int((~t[m]&~t.F02C).sum())))
pd.DataFrame(paired).to_csv(P/'paired_exact_hits.csv',index=False)
# Chart
fig,axes=plt.subplots(1,2,figsize=(12,4.8),sharey=True)
colors=['#45576a','#bd6519','#168473','#2876ce','#a343a7','#674392','#b33645','#999999']
for ax,suite,title in zip(axes,['structured old','prospective'],['35 previously studied structured landscapes','8 prospective structured landscapes']):
    for i,m in enumerate([*METHODS,'CMA-ES grid','DE','Random exact']):
        u=summary[(summary.suite==suite)&(summary.method==m)].sort_values('budget')
        ax.plot(u.budget,100*u.p_opt,label=m,lw=1.8,marker='o',ms=3,color=colors[i],ls='--' if i>=5 else '-')
    ax.set_xscale('log');ax.set_xticks(AB,labels=AB);ax.set_ylim(0,100);ax.grid(alpha=.2);ax.set_xlabel('Distinct objective evaluations');ax.set_title(title)
axes[0].set_ylabel('Exact grid optimum hits (%)')
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False)
fig.tight_layout(rect=(0,.14,1,1));fig.savefig(P/'benchmark_comparison.png',dpi=180)
print(summary[(summary.budget==500)&summary.suite.isin(['structured old','prospective','structured combined','stress unique','controls combined'])].to_string(index=False))
print('\nPAIRED BOOTSTRAP (exact hit, 500)\n',bt[(bt.budget==500)&(bt.metric=='p_opt')&bt.suite.isin(['structured combined','prospective'])].to_string(index=False))
cols=['method','cpu_ms','share_attempt','share_paid','share_fallback','share_anchor_rate','share_best_rate','random_best_rate','relay_accept_rate','transport_accept_rate','consensus_accept_rate']
print('\nMECHANISM\n',diag[diag.suite=='structured combined'][cols].to_string(index=False))
print('\nINDIVIDUAL\n',a[(a.budget==500)&a.suite.isin(['prospective','heldout','fresh'])].pivot(index='instance',columns='method',values='p_opt').to_string())
