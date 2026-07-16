import sys, time
sys.path.insert(0,'/Users/ascentai/Desktop/code/study/practice2/src')
sys.path.insert(0,'/Users/ascentai/Desktop/code/study/practice2')
import numpy as np, pandas as pd
import members as M
from scratch_combine import (turbine_combo, bi_groups, X_g4g5, base_tr, extra_tr,
                             QP, PL, VS23, VE23, TE23, G12)

SEEDS=(42,7,13)
X23 = X_g4g5(base_tr, extra_tr)
t0=time.time()

# turbine base (l1, step, clip1.2)
pb = M.turbine(TE23, VS23, VE23, params=PL, seeds=SEEDS)
bg = bi_groups(pb, VS23, VE23, G12)
print(f"[2023 g1g2] turbine base            = {bg[0]:.5f} @k={bg[1]} (1-nMAE={bg[2]:.5f} FICR={bg[3]:.5f}) [{time.time()-t0:.0f}s]", flush=True)
ba3 = M.bias_invariant_score(pb, VS23, VE23)
print(f"[2023 all3] turbine base            = {ba3[0]:.5f} @k={ba3[1]}", flush=True)

# recipe A: quantile0.70 + G4G5 + exp210 (clip1.2)
pA = turbine_combo(TE23, VS23, VE23, params=QP, seeds=SEEDS, X=X23, clip=1.2, tau=210)
ag = bi_groups(pA, VS23, VE23, G12)
print(f"[2023 g1g2] A q0.70+G4G5+exp210     = {ag[0]:.5f} @k={ag[1]} (1-nMAE={ag[2]:.5f} FICR={ag[3]:.5f}) d={ag[0]-bg[0]:+.5f} [{time.time()-t0:.0f}s]", flush=True)
aa3 = M.bias_invariant_score(pA, VS23, VE23)
print(f"[2023 all3] A q0.70+G4G5+exp210     = {aa3[0]:.5f} @k={aa3[1]} d={aa3[0]-ba3[0]:+.5f}", flush=True)
print("done", flush=True)
