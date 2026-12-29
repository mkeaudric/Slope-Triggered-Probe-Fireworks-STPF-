from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from benchmark_f02e import DATA,NEW_METHODS,PREV_METHODS
from extension import AB,N,R,random_hit,random_mean
P=Path(__file__).resolve().parent
q=pd.read_csv(P/'f02e_trials.csv.gz',float_precision='round_trip')
d=pd.read_csv(P/'f02e_diagnostics.csv.gz')
f=pd.read_csv(P/'fresh_comparators.csv.gz',float_precision='round_trip')
assert len(q)==(66*3+9*5)*R*5 and len(d)==(66*3+9*5)*R and len(f)==9*2*R*5
q=pd.concat([q,f],ignore_index=True)
assert not q.duplicated(['instance','trial','method','budget']).any()
def label(g):return {'original':'prior structured','shifted':'prior structured'}.get(g,g)
rows=[]
for g,n,a in DATA:
    t=q[q.instance==n].copy();mn=a.min();span=a.max()-mn;cut=np.sort(a)[N//100-1]
    t['p_opt']=t.best==mn;t['p_top']=t.best<=cut;t['mean_regret']=t.best-mn;t['normalized_mean_regret']=t.mean_regret/span
    t['suite']=label(g)
    s=t.groupby(['group','suite','instance','method','budget'])[['p_opt','p_top','mean_regret','normalized_mean_regret']].mean().reset_index()
    s['trials']=R;rows.append(s)
    if g.startswith('fresh_e'):
        for b in AB:
            reg=random_mean(np.sort(a)-mn,b)
            rows.append(pd.DataFrame([dict(group=g,suite=label(g),instance=n,method='Random exact',budget=b,p_opt=random_hit(N,int(np.sum(a==mn)),b),p_top=random_hit(N,int(np.sum(a<=cut)),b),mean_regret=reg,normalized_mean_regret=reg/span,trials=0)]))
archive=pd.read_csv(P/'archive_f02d_results.csv')
a=pd.concat(rows+[archive],ignore_index=True)
assert not a.duplicated(['instance','method','budget']).any()
assert len(a)==66*11*5
a.to_csv(P/'f02e_results.csv',index=False)
def groups(t):
    structured=['prior structured','heldout','fresh','prospective','fresh_e']
    for s in structured+['stress','unstructured','prospective control','fresh_e control']:
        yield s,t[t.suite==s]
    yield 'structured prior 43',t[t.suite.isin(structured[:-1])]
    yield 'structured combined',t[t.suite.isin(structured)]
    yield 'stress unique',t[(t.suite=='stress')&(t.instance!='Step bowl')]
    yield 'controls combined',t[t.suite.isin(['unstructured','prospective control','fresh_e control'])]
    yield 'all',t
metrics=['p_opt','p_top','normalized_mean_regret'];summary=[];boot=[]
rng=np.random.default_rng(402053)
for suite,t in groups(a):
    s=t.groupby(['method','budget'])[metrics].mean().reset_index();s['suite']=suite;s['landscapes']=t.instance.nunique();summary.append(s)
    for b in AB:
        for metric in metrics:
            piv=t[t.budget==b].pivot(index='instance',columns='method',values=metric)
            for m in NEW_METHODS:
                for ref in ['F02C','F02D relay','F02D transport','F02D consensus','F02D hybrid','CMA-ES grid','DE']:
                    ds=(piv[m]-piv[ref]).to_numpy()
                    sim=ds[rng.integers(len(ds),size=(10000,len(ds)))].mean(axis=1)
                    boot.append((suite,b,metric,m,ref,len(ds),ds.mean(),*np.quantile(sim,[.025,.975]),(ds>0).sum(),(ds==0).sum(),(ds<0).sum()))
s=pd.concat(summary,ignore_index=True);s.to_csv(P/'comparison_summary.csv',index=False)
bt=pd.DataFrame(boot,columns=['suite','budget','metric','method','reference','landscapes','delta','lo','hi','positive','tie','negative'])
bt.to_csv(P/'paired_landscape_bootstrap.csv',index=False)
d['suite']=d.group.map(label)
di=[]
for suite,t in groups(d):
    means=t.groupby('method').mean(numeric_only=True)
    totals=t.groupby('method').sum(numeric_only=True)
    for mode in ('share','relay','transport','consensus'):
        means[mode+'_accept_rate']=totals[mode+'_paid']/totals[mode+'_attempt'].replace(0,np.nan)
        means[mode+'_best_rate']=totals[mode+'_new_best']/totals[mode+'_paid'].replace(0,np.nan)
    means['suite']=suite;di.append(means.reset_index())
diag=pd.concat(di,ignore_index=True);diag.to_csv(P/'diagnostics_summary.csv',index=False)
# Fair within-stage CPU comparison includes previous policies on the new suite only.
p=d[d.group=='fresh_e'].pivot(index=['instance','trial'],columns='method',values='cpu_ms')
timing=pd.DataFrame({'mean_ms':p.mean(),'median_ms':p.median(),'ratio_mean_to_F02C':p.mean()/p.F02C.mean(),'median_paired_ratio':p.div(p.F02C,axis=0).median()})
timing.to_csv(P/'fresh_timing.csv')
# Matched STPF trial outcomes using original same seed checkpoints.
oldq=pd.read_csv(P/'archive_f02d_trials.csv.gz',float_precision='round_trip')
allq=pd.concat([q,oldq],ignore_index=True)
assert not allq.duplicated(['instance','trial','method','budget']).any()
at=allq[allq.budget==500].copy();at['hit']=at.best==at.instance.map({n:v.min() for _,n,v in DATA})
piv=at[at.method.isin({**NEW_METHODS,**PREV_METHODS})].pivot(index=['instance','trial'],columns='method',values='hit')
pairs=[]
for m in NEW_METHODS:
    for ref in PREV_METHODS:
        for n,t in piv.groupby(level=0):
            pairs.append(dict(instance=n,method=m,reference=ref,win=int((t[m]&~t[ref]).sum()),loss=int((~t[m]&t[ref]).sum()),both=int((t[m]&t[ref]).sum()),neither=int((~t[m]&~t[ref]).sum())))
pd.DataFrame(pairs).to_csv(P/'paired_exact_hits.csv',index=False)
# Curves: compare all new policies to preselected old relay/transport and external baselines.
methods=['F02C','F02D relay','F02D transport','F02E phase','F02E gated','F02E credit','CMA-ES grid','DE']
colors=['#45576a','#bd6519','#168473','#2876ce','#a343a7','#a83243','#674392','#999999']
fig,axs=plt.subplots(1,2,figsize=(11.5,4.6),sharey=True)
for ax,suite,title in zip(axs,['structured prior 43','fresh_e'],['43 previously studied structured landscapes','8 prospective structured landscapes']):
    for i,m in enumerate(methods):
        u=s[(s.suite==suite)&(s.method==m)].sort_values('budget')
        ax.plot(u.budget,100*u.p_opt,lw=1.8,label=m,marker='o',ms=3,color=colors[i],ls='--' if i>=6 else '-')
    ax.set_xscale('log');ax.set_xticks(AB,labels=AB);ax.set_ylim(0,100);ax.grid(alpha=.2);ax.set_xlabel('Distinct objective evaluations');ax.set_title(title,fontsize=10)
axs[0].set_ylabel('Exact grid optimum hits (%)')
fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False)
fig.tight_layout(rect=(0,.14,1,1));fig.savefig(P/'benchmark_comparison.png',dpi=180);fig.savefig(P/'benchmark_comparison.pdf')
print(s[(s.budget==500)&s.suite.isin(['structured prior 43','fresh_e','structured combined','stress unique','controls combined'])].to_string(index=False))
print('\nIntervals vs previous\n',bt[(bt.budget==500)&(bt.metric=='p_opt')&bt.suite.isin(['structured combined','fresh_e'])].to_string(index=False))
print('\nTIMING\n',timing.to_string())
print('\nCombined checkpoints\n',s[s.suite=='structured combined'].pivot(index='method',columns='budget',values='p_opt').to_string())
cols=['method','share_attempt','share_paid','share_fallback','substituted','consensus_cooldown','stagnant_slots','credit_updates','relay_paid','transport_paid','consensus_paid']
print('\nMechanisms\n',diag[diag.suite=='structured combined'][cols].to_string(index=False))
