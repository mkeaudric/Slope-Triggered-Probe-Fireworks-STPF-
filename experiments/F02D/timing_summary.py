from pathlib import Path
import numpy as np,pandas as pd
P=Path(__file__).resolve().parent
d=pd.read_csv(P/'f02d_diagnostics.csv.gz')
out=[]
for subset,t in [('all',d),('old structured',d[d.group.isin(['original','shifted','heldout','fresh'])]),
                 ('prospective structured',d[d.group=='prospective']),
                 ('structured combined',d[d.group.isin(['original','shifted','heldout','fresh','prospective'])])]:
    p=t.pivot(index=['instance','trial'],columns='method',values='cpu_ms')
    for m in p.columns:
        ratio=p[m]/p.F02C
        out.append(dict(suite=subset,method=m,trials=len(p),mean_ms=p[m].mean(),median_ms=p[m].median(),
                        median_ratio=ratio.median(),p10_ratio=ratio.quantile(.1),p90_ratio=ratio.quantile(.9),
                        ratio_mean_ms=p[m].mean()/p.F02C.mean()))
pd.DataFrame(out).to_csv(P/'timing_summary.csv',index=False)
print(pd.DataFrame(out).query("suite=='structured combined'").to_string(index=False))
