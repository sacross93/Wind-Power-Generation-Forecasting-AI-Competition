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
QP={'objective':'quantile','alpha':0.70,'n_jobs':4}; SEEDS=(42,7,13)
D0_24=0.65094; D0_23g12=0.64885
G12=['kpx_group_1','kpx_group_2']

CLD_LD=['ld_hcc','ld_mcc']; CLD_GF=['gf_lcc','gf_mcc','gf_hcc']; CLD_ALL=CLD_LD+CLD_GF

def add(cols): return XA.copy().join(lev[cols].reindex(XA.index)) if cols else XA

def t24(name, cols):
    p=turbine_combo('2024-01-01 01:00:00','2024-01-01 01:00:00','2025-01-01 00:00:00',
                    params=QP,seeds=SEEDS,X=add(cols),clip=1.2,tau=210)
    b=M.bias_invariant_score(p)
    log(f"[24]      {name:16s} bi={b[0]:.5f} d={b[0]-D0_24:+.5f} [{time.time()-t0:.0f}s]")

def t23(name, cols):
    p=turbine_combo('2023-01-01 01:00:00','2023-01-01 01:00:00','2024-01-01 00:00:00',
                    params=QP,seeds=SEEDS,X=add(cols),clip=1.2,tau=210)
    b=bi_groups(p,'2023-01-01 01:00:00','2024-01-01 00:00:00',G12)
    log(f"[23-g1g2] {name:16s} bi={b[0]:.5f} @k={b[1]} d={b[0]-D0_23g12:+.5f} [{time.time()-t0:.0f}s]")

log("--- 2024 CLD decomposition ---")
t24("CLD_ld", CLD_LD)
t24("CLD_gf", CLD_GF)
log("--- 2023-g1g2 robustness ---")
t23("A", None)
t23("CLD_all", CLD_ALL)
t23("CLD_ld", CLD_LD)
t23("CLD_gf", CLD_GF)
log("done")
