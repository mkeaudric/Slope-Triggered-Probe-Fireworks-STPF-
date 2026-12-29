"""Verify extension outputs; build tables, figures and descriptive landscape bootstrap."""
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from extension import OLD,NEW,AB,N,R
P=Path(__file__).resolve().parent
PAPER=P.parent.parent / "paper"
A=pd.read_csv(P/'combined_f01.csv');E=pd.read_csv(P/'extension_results.csv')
T=pd.read_csv(P/'extension_trials.csv.gz',float_precision='round_trip')
# 40 FWA/CMA runs per method; 10 heldouts get 7 baseline/reference methods.
assert len(E)==(40*4+10*8)*5 and len(T)==(40*4+10*7)*R*5
assert not T.duplicated(['instance','method','budget','trial']).any()
wide=T.pivot(index=['instance','method','trial'],columns='budget',values='best')
assert wide.shape==((40*4+10*7)*R,5) and np.all(np.diff(wide.to_numpy(),axis=1)<=1e-12)
for g,n,a in OLD+NEW:
    mn=a.min();cut=np.sort(a)[N//100-1]
    q=T[T.instance==n]
    ag=q.assign(regret=q.best-mn,hit=q.best<=cut,opt=q.best==mn).groupby(['method','budget']).agg(mean_regret=('regret','mean'),p_top=('hit','mean'),p_opt=('opt','mean'),trials=('trial','size')).reset_index()
    mr=ag.merge(E[E.instance==n],on=['method','budget'],suffixes=('_test','_result'),validate='one_to_one')
    for m in ['mean_regret','p_top','p_opt','trials']:assert np.allclose(mr[m+'_test'],mr[m+'_result'],rtol=1e-10,atol=1e-12)
E['suite']=E.group.replace({'original':'prior structured','shifted':'prior structured'})
Z=pd.concat([A,E],ignore_index=True)
assert len(Z)==2400 and not Z.duplicated(['instance','method','budget']).any()
assert (Z.groupby(['instance','method']).size()==5).all()
Z.to_csv(P/'all_results.csv',index=False)
metrics=['p_top','p_opt','normalized_mean_regret']
s=Z.groupby(['suite','method','budget'])[metrics].mean().reset_index()
h=Z[(Z.suite=='stress')&(Z.instance!='Step bowl')].groupby(['method','budget'])[metrics].mean().reset_index();h['suite']='stress unique'
s=pd.concat([s,h],ignore_index=True);s.to_csv(P/'all_summary.csv',index=False)
# Conditional descriptive landscape bootstrap. No p-values/general population claims.
rng=np.random.default_rng(10394);out=[]
for suite in ['prior structured','heldout','stress unique','unstructured']:
    q=Z[Z.suite==suite] if suite!='stress unique' else Z[(Z.suite=='stress')&(Z.instance!='Step bowl')]
    for b in AB:
        for metric in metrics:
            w=q[q.budget==b].pivot(index='instance',columns='method',values=metric)
            for method in w.columns:
                if method=='STPF':continue
                ds=(w.STPF-w[method]).to_numpy();boot=ds[rng.integers(len(ds),size=(10000,len(ds)))].mean(1);lo,hi=np.quantile(boot,[.025,.975])
                out.append((suite,b,metric,method,len(ds),ds.mean(),lo,hi,int((ds>0).sum()),int((ds==0).sum()),int((ds<0).sum())))
pd.DataFrame(out,columns=['suite','budget','metric','comparator','n_landscapes','mean_diff','q025','q975','positive','tie','negative']).to_csv(P/'bootstrap.csv',index=False)
# table macros formatted in paper order
methods=['STPF','STPF no steep fork','STPF single spark','Adaptive directional','Hill climbing','DE','PSO','FWA grid','FWA floor grid','FWA guided grid','CMA-ES grid','Random exact']
label={'STPF':'STPF','STPF no steep fork':'STPF (no fork)','STPF single spark':'STPF (single spark)','Adaptive directional':'Adaptive directional','Hill climbing':'Hill climbing','DE':'DE','PSO':'PSO','FWA grid':'FWA-grid','FWA floor grid':'FWA-grid-floor','FWA guided grid':'FWA-grid-guide','CMA-ES grid':'CMA-ES-grid','Random exact':'Random (exact)'}
def tab(suite,filename):
    q=s[s.suite==suite].set_index(['method','budget']);lines=[]
    for m in methods:
        vals=[100*q.loc[(m,b),'p_opt'] for b in AB]
        v=[100*q.loc[(m,b),'p_top'] for b in [100,500]]
        reg=q.loc[(m,500),'normalized_mean_regret']
        lines.append(label[m]+' & '+' & '.join([f'{x:.2f}' for x in vals+v]+[f'{reg:.5f}'])+r' \\')
    (PAPER/filename).write_text('\n'.join(lines)+'\n\\bottomrule\n')
tab('prior structured','table_prior.tex');tab('heldout','table_new.tex');tab('stress unique','table_stress.tex')
def track(m):
    return s[(s.suite=='prior structured')&(s.method==m)].sort_values('budget')
# Graph all principal optimizers, use markers and legible line styles; ablations table separately.
plot_methods=['STPF','Hill climbing','DE','PSO','FWA grid','FWA floor grid','FWA guided grid','CMA-ES grid','Random exact']
colors=['#007d64','#8a349b','#235cc2','#c14d80','#ac6900','#cc9a30','#9e531f','#233f62','#747474']
markers=['o','s','^','D','v','P','X','<','x']
fig,axes=plt.subplots(1,2,figsize=(11.3,4.3),sharey=True)
for ax,suite in zip(axes,['prior structured','heldout']):
    for m,c,mk in zip(plot_methods,colors,markers):
        q=s[(s.suite==suite)&(s.method==m)].sort_values('budget')
        ax.plot(q.budget,100*q.p_opt,marker=mk,label=label[m],lw=1.8 if m=='STPF' else 1.25,ms=4,color=c)
    ax.set_title('17 prior structured landscapes' if suite=='prior structured' else '10 additional landscapes')
    ax.set_xscale('log');ax.set_xticks(AB,labels=list(map(str,AB)));ax.set_ylim(0,100);ax.grid(alpha=.2);ax.set_xlabel('Objective evaluations')
axes[0].set_ylabel('Exact grid optimum hit rate (%)')
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=5,frameon=False,fontsize=9)
fig.tight_layout(rect=[0,.13,1,1]);fig.savefig(PAPER/'figures/hit_curves.pdf',bbox_inches='tight')
# per-case optimum hits on held-out landscapes: numbers table for paper.
q=Z[(Z.suite=='heldout')&(Z.budget==500)].pivot(index='instance',columns='method',values='p_opt')
select=['STPF','DE','Hill climbing','FWA floor grid','FWA guided grid','CMA-ES grid']
lines=[]
for idx,row in q.iterrows():
    lines.append(idx+' & '+' & '.join(f'{100*row[m]:.1f}' for m in select)+r' \\')
(PAPER/'table_cases.tex').write_text('\n'.join(lines)+'\n\\bottomrule\n')
print('Verified extension trial counts, scores and aggregates; combined rows',len(Z))
print(s[s.budget.isin([100,500])].to_string(index=False))
