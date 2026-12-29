"""Visualize one actual STPF run; landscape colors are offline visualization only."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from e04 import all_data
from fireworks import optimize
BASE=Path(__file__).resolve().parent
group,name,a=next((g,n,a) for g,n,a in all_data() if n=='Ackley')
hist,opt=optimize(100,lambda z:-a[z],500,seed=103000,trace=True)
(BASE/'trace.json').write_text(json.dumps(dict(landscape=name,seed=103000,events=opt.trace,stats=opt.stats),indent=2,default=lambda v:v.item()))
fig,axes=plt.subplots(1,3,figsize=(13,4.3),sharex=True,sharey=True)
for ax,b in zip(axes,[50,100,500]):
    ax.imshow(-a.reshape(100,100),origin='lower',cmap='viridis',alpha=.85,extent=[-.5,99.5,-.5,99.5])
    for e in opt.trace:
        if e['t']>b:break
        if e['event']=='query':
            z=e['point'];x,y=z%100,z//100
            if e['kind'] in ('momentum','uphill') and e['origin'] is not None:
                o=e['origin'];ax.annotate('',(x,y),(o%100,o//100),arrowprops=dict(arrowstyle='->',lw=.9,color='#ff8c42' if e['kind']=='uphill' else '#6dd5ff',alpha=.8))
            else:ax.scatter(x,y,s=4,c='white',alpha=.55,linewidths=0)
        elif e['event']=='burst':
            z=e['point'];ax.scatter(z%100,z//100,s=37,marker='*',c='#ffde59',edgecolors='#171717',linewidths=.3)
    bestid=opt.ids[np.argmax(opt.fs[:b])]
    ax.scatter(bestid%100,bestid//100,marker='x',c='#f72585',s=75,linewidths=2)
    ax.set_title(f'{b} evaluations | best loss={-hist[b-1]:.4g}')
    ax.set_xlabel('x');ax.set_aspect('equal')
axes[0].set_ylabel('y')
fig.suptitle('Actual probe trace: Ackley (cyan momentum, orange ascent, yellow peak fan, pink incumbent)')
fig.tight_layout()
fig.savefig(BASE/'trace.png',dpi=180)
