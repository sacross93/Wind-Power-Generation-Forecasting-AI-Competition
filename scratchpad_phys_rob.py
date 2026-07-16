"""2023-g1g2 robustness for physics pipeline + chosen blend.
Rebuild with train_end=2023-01-01, val 2023, score g1/g2 via bi_groups. Recipe A g1g2 = 0.64885.
"""
import sys, time
sys.path.insert(0,'/Users/ascentai/Desktop/code/study/practice2')
sys.path.insert(0,'/Users/ascentai/Desktop/code/study/practice2/src')
import numpy as np, pandas as pd
import members as M
from scratch_combine import turbine_combo, X_g4g5, bi_groups
from scratch_extra import build_extra
from scratch_physics import physics_pipeline
t0=time.time()
base=M.feats('train'); extra=build_extra('train'); X=X_g4g5(base,extra)
VS23,VE23='2023-01-01 01:00:00','2024-01-01 00:00:00'
TE23='2023-01-01 01:00:00'
G12=['kpx_group_1','kpx_group_2']
SEEDS=(42,7,13)

pA=turbine_combo(TE23,VS23,VE23,params={'objective':'quantile','alpha':0.70,'n_jobs':4},seeds=SEEDS,X=X,clip=1.2,tau=210)
biA=bi_groups(pA,VS23,VE23,G12)
print(f"A recipeA 2023-g1g2 bi={biA[0]:.5f} @k={biA[1]}",flush=True)

import os
MODE=os.environ.get("PHYS_MODE","model")
DENS=os.environ.get("PHYS_DENS","0")=="1"
WBLEND=float(os.environ.get("PHYS_WBLEND","0"))
pP,_=physics_pipeline(TE23,VS23,VE23,X,seeds=SEEDS,mode=MODE,density=DENS,params={'n_jobs':4})
biP=bi_groups(pP,VS23,VE23,G12)
print(f"P physics({MODE},dens={DENS}) 2023-g1g2 bi={biP[0]:.5f} @k={biP[1]} d={biP[0]-biA[0]:+.5f}",flush=True)
if WBLEND>0:
    bl={g:(1-WBLEND)*pA[g]+WBLEND*pP[g] for g in G12}
    biB=bi_groups(bl,VS23,VE23,G12)
    print(f"blend A+{WBLEND:.2f}*P 2023-g1g2 bi={biB[0]:.5f} @k={biB[1]} d={biB[0]-biA[0]:+.5f}",flush=True)
print("done",round(time.time()-t0),flush=True)
