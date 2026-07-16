import sys, time; sys.path.insert(0,'/Users/ascentai/Desktop/code/study/practice2/src')
sys.path.insert(0,'/Users/ascentai/Desktop/code/study/practice2')
import numpy as np, pandas as pd
import members as M
from metric import CAPACITY_KWH, group_metric
from scratch_extra import build_extra, GROUPS

extra = build_extra('train')
base = M.feats('train')

def X_with(groupkeys):
    cols=[]; [cols.extend(GROUPS[g]) for g in groupkeys]
    return base.copy().join(extra[cols].reindex(base.index))

def bi_groups(preds, vs, ve, groups):
    """bias-invariant total over a subset of groups (sweeps uniform k)."""
    ks = np.arange(0.80,1.251,0.01); best=(-1,1.0)
    for k in ks:
        nm=[]; fi=[]
        for g in groups:
            p=preds[g]; p=p[(p.index>=vs)&(p.index<=ve)]
            p=(p*k).rolling(3,center=True,min_periods=1).mean().clip(lower=M.FLOORS[g]*CAPACITY_KWH[g],upper=CAPACITY_KWH[g])
            y=M.labels[g].dropna().reindex(p.index).dropna()
            a,b,_=group_metric(y.values,p.reindex(y.index).values,CAPACITY_KWH[g])
            nm.append(a); fi.append(b)
        t=0.5*(1-np.mean(nm))+0.5*np.mean(fi)
        if t>best[0]: best=(t,round(float(k),3))
    return best

# ---- 2024 full confirmation of winner with more seeds ----
VS24,VE24='2024-01-01 01:00:00','2025-01-01 00:00:00'
SEEDS=(42,7,13,21,99)
t0=time.time()
p_base24=M.turbine('2024-01-01 01:00:00',VS24,VE24,params={'n_jobs':4},seeds=SEEDS)
p_win24 =M.turbine('2024-01-01 01:00:00',VS24,VE24,params={'n_jobs':4},seeds=SEEDS,X=X_with(['G4_500','G5_stab']))
print("2024 5seed turbine  ", M.bias_invariant_score(p_base24), flush=True)
print("2024 5seed G4+G5    ", M.bias_invariant_score(p_win24), "[%.0fs]"%(time.time()-t0), flush=True)

# ---- 2023 g1g2 robustness (exploration seeds) ----
VS23,VE23='2023-01-01 01:00:00','2024-01-01 00:00:00'
TE23='2023-01-01 01:00:00'
G12=['kpx_group_1','kpx_group_2']
p_base23=M.turbine(TE23,VS23,VE23,params={'n_jobs':4})
p_win23 =M.turbine(TE23,VS23,VE23,params={'n_jobs':4},X=X_with(['G4_500','G5_stab']))
print("2023 g1g2 turbine   ", bi_groups(p_base23,VS23,VE23,G12), flush=True)
print("2023 g1g2 G4+G5     ", bi_groups(p_win23,VS23,VE23,G12), flush=True)
# also full-3group 2023 for reference
print("2023 all3 turbine   ", M.bias_invariant_score(p_base23,VS23,VE23), flush=True)
print("2023 all3 G4+G5     ", M.bias_invariant_score(p_win23,VS23,VE23), "[%.0fs]"%(time.time()-t0), flush=True)
