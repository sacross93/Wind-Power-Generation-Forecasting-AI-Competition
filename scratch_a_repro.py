import sys,time
sys.path.insert(0,'/Users/ascentai/Desktop/code/study/practice2')
sys.path.insert(0,'/Users/ascentai/Desktop/code/study/practice2/src')
import members as M
from scratch_combine import turbine_combo, X_g4g5, bi_groups, base_tr, extra_tr
t0=time.time()
X=X_g4g5(base_tr,extra_tr)
print("X cols:",X.shape,"build",time.time()-t0,flush=True)
VS,VE='2024-01-01 01:00:00','2025-01-01 00:00:00'; TE='2024-01-01 01:00:00'
QP={'objective':'quantile','alpha':0.70,'n_jobs':4}
A=turbine_combo(TE,VS,VE,params=QP,seeds=(42,7,13),X=X,clip=1.2,tau=210)
biA=M.bias_invariant_score(A)
print("A 2024:",biA,"t=",time.time()-t0,flush=True)
