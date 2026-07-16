import sys, time
sys.path.insert(0,'/Users/ascentai/Desktop/code/study/practice2')
sys.path.insert(0,'/Users/ascentai/Desktop/code/study/practice2/src')
import numpy as np, pandas as pd
import members as M
from scratch_combine import turbine_combo, X_g4g5
from scratch_extra import build_extra
from scratch_physics import physics_pipeline
t0=time.time()
base=M.feats('train'); extra=build_extra('train'); X=X_g4g5(base,extra)
VS,VE,TE='2024-01-01 01:00:00','2025-01-01 00:00:00','2024-01-01 01:00:00'
SEEDS=(42,7,13)

pA = turbine_combo(TE,VS,VE, params={'objective':'quantile','alpha':0.70,'n_jobs':4}, seeds=SEEDS, X=X, clip=1.2, tau=210)
biA=M.bias_invariant_score(pA)
print(f"A recipeA                          bi={biA[0]:.5f} @k={biA[1]} 1-nMAE={biA[2]:.5f} FICR={biA[3]:.5f}",flush=True)

configs=[
 ("P1 2stage model-curve l1",    dict(mode="model",  density=False, params={'n_jobs':4})),
 ("P2 2stage turbine-curve l1",  dict(mode="turbine",density=False, params={'n_jobs':4})),
 ("P3 2stage model-curve dens",  dict(mode="model",  density=True,  params={'n_jobs':4})),
]
res={}
for name,kw in configs:
    p,wp=physics_pipeline(TE,VS,VE,X,seeds=SEEDS,**kw)
    bi=M.bias_invariant_score(p)
    res[name]=(p,bi)
    print(f"{name:34s} bi={bi[0]:.5f} @k={bi[1]} 1-nMAE={bi[2]:.5f} FICR={bi[3]:.5f} d={bi[0]-biA[0]:+.5f} [{time.time()-t0:.0f}s]",flush=True)

# blends of best physics member with A
pP1=res["P1 2stage model-curve l1"][0]
for w in [0.15,0.25,0.35,0.5]:
    bl={g: (1-w)*pA[g]+w*pP1[g] for g in M.TARGET_COLS}
    bi=M.bias_invariant_score(bl)
    print(f"blend A+{w:.2f}*P1                    bi={bi[0]:.5f} @k={bi[1]} d={bi[0]-biA[0]:+.5f}",flush=True)
print("done",round(time.time()-t0),flush=True)
