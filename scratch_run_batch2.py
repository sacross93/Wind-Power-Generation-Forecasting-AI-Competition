import scratch_lever as L
from scratch_lever import log
import numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression
A24=0.65094; A23=0.64885
PL={'objective':'l1','n_jobs':4}

# ---- ROBUSTNESS: A(tau210) and winner tau240 on 2023 g1g2 ----
log("=== ROBUSTNESS 2023-g1g2 ===")
def rob(name,**kw):
    r=L.build(L.TE23,L.VS23,L.VE23,**kw)
    b=L.bi_groups(r['preds'],L.VS23,L.VE23,L.G12)
    log(f"[23-g1g2] {name:34s} bi={b[0]:.5f} @k={b[1]} dvsA={b[0]-A23:+.5f} [{__import__('time').time()-L.t0:.0f}s]")
    return b[0]
rob("A tau210", params=L.QP,clip=1.2,tau=210)
rob("tau240", params=L.QP,clip=1.2,tau=240)

# also 2024 confirm of tau240 (already 0.65233) skip; add tau260 2024
log("=== tau fine 2024 ===")
for tau in [260]:
    r=L.build(L.TE24,L.VS24,L.VE24,params=L.QP,clip=1.2,tau=tau)
    L.rep(f"tau={tau}",r,A24)

# ---- LEVER 3: log1p target ----
log("=== LEVER 3: log1p (tau210 & tau240) ===")
for tau in [210,240]:
    r=L.build(L.TE24,L.VS24,L.VE24,params=L.QP,clip=1.2,tau=tau,logt=True)
    L.rep(f"log1p tau={tau}",r,A24)

# ---- LEVER 4: isotonic (tau240) ----
log("=== LEVER 4: isotonic (tau240) ===")
rT=L.build(L.TE24,L.VS24,L.VE24,params=L.QP,clip=1.2,tau=240,return_train=True)
iso={}
for g in L.TARGET_COLS:
    xp=rT['train_pred'][g]; y=L.M.labels[g].dropna().reindex(xp.index).dropna()
    ir=IsotonicRegression(out_of_bounds='clip').fit(xp.reindex(y.index).values,y.values)
    vp=rT['preds'][g]; iso[g]=pd.Series(ir.predict(vp.values),index=vp.index).clip(0,L.CAPACITY_KWH[g])
b=L.bi(iso); log(f"[24] {'isotonic tau240':34s} bi={b[0]:.5f} @k={b[1]} d={b[0]-A24:+.5f}")

# ---- LEVER 2: monotone under l1 (quantile unsupported) ----
log("=== LEVER 2: monotone (forced l1) ===")
r=L.build(L.TE24,L.VS24,L.VE24,params=PL,clip=1.2,tau=240)  # l1 no-mono ref
l1ref=L.rep("l1 tau240 (mono ref)",r,A24)
r=L.build(L.TE24,L.VS24,L.VE24,params=PL,clip=1.2,tau=240,mono=L.HUB_PRIMARY)
L.rep("l1 mono primary tau240",r,A24)
r=L.build(L.TE24,L.VS24,L.VE24,params=PL,clip=1.2,tau=240,mono=L.HUB_PRIMARY+L.GRID_WS)
L.rep("l1 mono prim+grid tau240",r,A24)

log("=== BATCH2 DONE ===")
