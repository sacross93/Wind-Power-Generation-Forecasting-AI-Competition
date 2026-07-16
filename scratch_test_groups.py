import sys,time
sys.path.insert(0,'/Users/ascentai/Desktop/code/study/practice2')
sys.path.insert(0,'/Users/ascentai/Desktop/code/study/practice2/src')
import members as M
from scratch_combine import turbine_combo, X_g4g5, base_tr, extra_tr
from scratch_extra2 import build_extra2, GROUPS2
import pandas as pd

t0=time.time()
X0=X_g4g5(base_tr,extra_tr)                 # G4+G5 baseline (recipe A features)
e2=build_extra2('train')
VS,VE='2024-01-01 01:00:00','2025-01-01 00:00:00'; TE='2024-01-01 01:00:00'
QP={'objective':'quantile','alpha':0.70,'n_jobs':4}
SEEDS=(42,7,13)
A_BASE=0.65094

def run(name,X):
    p=turbine_combo(TE,VS,VE,params=QP,seeds=SEEDS,X=X,clip=1.2,tau=210)
    bi=M.bias_invariant_score(p)
    print(f"{name:16s} bi2024={bi[0]:.5f} @k={bi[1]} (1-nMAE={bi[2]:.5f} FICR={bi[3]:.5f}) d={bi[0]-A_BASE:+.5f} [{time.time()-t0:.0f}s]",flush=True)
    return bi[0]

which=sys.argv[1] if len(sys.argv)>1 else 'all'
if which in ('all','A'):
    run("A(G4G5)", X0)
for gname,cols in GROUPS2.items():
    if which in ('all',gname):
        Xg=X0.join(e2[cols].reindex(X0.index))
        run(gname, Xg)
print("done",flush=True)
