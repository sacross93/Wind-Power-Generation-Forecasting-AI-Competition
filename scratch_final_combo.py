import sys, time
sys.path.insert(0,'/Users/ascentai/Desktop/code/study/practice2')
sys.path.insert(0,'/Users/ascentai/Desktop/code/study/practice2/src')
import numpy as np, pandas as pd
import members as M
from scratch_combine import (turbine_combo, bi_groups, X_g4g5, base_tr, extra_tr,
                             QP, VS24, VE24, TE24, VS23, VE23, TE23, G12)
from scratch_ldaps_grid import build_ldaps_grid

SEEDS=(42,7,13)
t0=time.time()

# F1ptr_funnel = the ONLY both-gate-positive config across all 4 levers
PTR_FUNNEL = ['ldg_argmax_x','ldg_argmax_y','ldg_argmax_h',
              'ldg_p90_minus_mean','ldg_max_minus_mean','ldg_cv']

gf = build_ldaps_grid('train', families=('F1',))[PTR_FUNNEL]
XA = X_g4g5(base_tr, extra_tr)
XC = XA.join(gf.reindex(XA.index))
print(f"XA cols={XA.shape[1]}  XC cols={XC.shape[1]}  build={time.time()-t0:.0f}s", flush=True)

# ---- 2024 fold B ----
pA24 = turbine_combo(TE24,VS24,VE24,params=QP,seeds=SEEDS,X=XA,clip=1.2,tau=210)
biA24 = M.bias_invariant_score(pA24)
print(f"[2024] A         bi={biA24[0]:.5f} @k={biA24[1]} (1-nMAE={biA24[2]:.5f} FICR={biA24[3]:.5f}) [{time.time()-t0:.0f}s]", flush=True)

pC24 = turbine_combo(TE24,VS24,VE24,params=QP,seeds=SEEDS,X=XC,clip=1.2,tau=210)
biC24 = M.bias_invariant_score(pC24)
print(f"[2024] A+ptrfun  bi={biC24[0]:.5f} @k={biC24[1]} (1-nMAE={biC24[2]:.5f} FICR={biC24[3]:.5f}) d_vsA={biC24[0]-biA24[0]:+.5f} [{time.time()-t0:.0f}s]", flush=True)

# ---- 2023-g1g2 ----
pA23 = turbine_combo(TE23,VS23,VE23,params=QP,seeds=SEEDS,X=XA,clip=1.2,tau=210)
gA23 = bi_groups(pA23, VS23, VE23, G12)
print(f"[2023g1g2] A         bi={gA23[0]:.5f} @k={gA23[1]} (1-nMAE={gA23[2]:.5f} FICR={gA23[3]:.5f}) [{time.time()-t0:.0f}s]", flush=True)

pC23 = turbine_combo(TE23,VS23,VE23,params=QP,seeds=SEEDS,X=XC,clip=1.2,tau=210)
gC23 = bi_groups(pC23, VS23, VE23, G12)
print(f"[2023g1g2] A+ptrfun  bi={gC23[0]:.5f} @k={gC23[1]} (1-nMAE={gC23[2]:.5f} FICR={gC23[3]:.5f}) d_vsA={gC23[0]-gA23[0]:+.5f} [{time.time()-t0:.0f}s]", flush=True)

print("SUMMARY", flush=True)
print(f"  2024:     A={biA24[0]:.5f}  A+ptrfun={biC24[0]:.5f}  d={biC24[0]-biA24[0]:+.5f}", flush=True)
print(f"  2023g1g2: A={gA23[0]:.5f}  A+ptrfun={gC23[0]:.5f}  d={gC23[0]-gA23[0]:+.5f}", flush=True)
print("done", flush=True)
