import sys, time
sys.path.insert(0,'/Users/ascentai/Desktop/code/study/practice2')
sys.path.insert(0,'/Users/ascentai/Desktop/code/study/practice2/src')
import members as M
from scratch_combine import turbine_combo, X_g4g5, bi_groups
from scratch_extra import build_extra, GROUPS
t0=time.time()
base=M.feats('train'); extra=build_extra('train'); X=X_g4g5(base,extra)
VS,VE,TE='2024-01-01 01:00:00','2025-01-01 00:00:00','2024-01-01 01:00:00'
A = turbine_combo(TE,VS,VE, params={'objective':'quantile','alpha':0.70,'n_jobs':4}, seeds=(42,7,13), X=X, clip=1.2, tau=210)
biA = M.bias_invariant_score(A)
print("recipeA 2024 bias-inv:", biA, "elapsed", round(time.time()-t0), flush=True)
