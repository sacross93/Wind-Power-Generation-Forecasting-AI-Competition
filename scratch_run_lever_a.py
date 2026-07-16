import sys, time
sys.path.insert(0,'/Users/ascentai/Desktop/code/study/practice2')
sys.path.insert(0,'/Users/ascentai/Desktop/code/study/practice2/src')
import numpy as np, pandas as pd
import members as M
from scratch_combine import turbine_combo, X_g4g5, bi_groups
from scratch_extra import build_extra, GROUPS
from scratch_lever_feats import build_lever, LGROUPS

t0=time.time()
def log(m): print(m, flush=True)

base=M.feats('train'); extra=build_extra('train'); lev=build_lever('train')
XA=X_g4g5(base,extra)
log(f"XA cols={XA.shape[1]} lever cols={lev.shape[1]} [{time.time()-t0:.0f}s]")

VS,VE,TE='2024-01-01 01:00:00','2025-01-01 00:00:00','2024-01-01 01:00:00'
QP={'objective':'quantile','alpha':0.70,'n_jobs':4}
SEEDS=(42,7,13)
D0=0.65094

def add(X, cols): return X.copy().join(lev[cols].reindex(X.index))

def run24(name, X):
    p=turbine_combo(TE,VS,VE,params=QP,seeds=SEEDS,X=X,clip=1.2,tau=210)
    bi=M.bias_invariant_score(p)
    log(f"[24] {name:28s} bi={bi[0]:.5f} @k={bi[1]} (1-nMAE={bi[2]:.5f} FICR={bi[3]:.5f}) d={bi[0]-D0:+.5f} [{time.time()-t0:.0f}s]")
    return bi[0]

# baseline reproduce
run24("A (reproduce)", XA)

# each group
res={}
for g,cols in LGROUPS.items():
    res[g]=run24(f"A+{g}", add(XA,cols))

log("=== group deltas vs A ===")
for g,v in sorted(res.items(), key=lambda kv:-kv[1]):
    log(f"  {g:8s} {v:.5f}  d={v-D0:+.5f}")
log("done")
