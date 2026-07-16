import scratch_lever as L
from scratch_lever import log
import numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression

A=0.65094

# ---------- LEVER 1: tau sweep ----------
log("=== LEVER 1: tau (clip1.2, q0.70) ===")
tau_res={}
for tau in [150,180,210,240,300,400,None]:
    r=L.build(L.TE24,L.VS24,L.VE24,params=L.QP,clip=1.2,tau=tau)
    tau_res[tau]=L.rep(f"tau={tau}", r)

# ---------- LEVER 5: clip sweep at tau=210 ----------
log("=== LEVER 5: clip (tau=210) ===")
clip_res={}
for c in [1.0,1.1,1.15,1.2]:
    r=L.build(L.TE24,L.VS24,L.VE24,params=L.QP,clip=c,tau=210)
    clip_res[c]=L.rep(f"clip={c}", r)

# ---------- LEVER 2: monotone constraint ----------
log("=== LEVER 2: monotone (tau=210 clip1.2) ===")
r=L.build(L.TE24,L.VS24,L.VE24,params=L.QP,clip=1.2,tau=210,mono=L.HUB_PRIMARY)
mp=L.rep("mono primary", r)
r=L.build(L.TE24,L.VS24,L.VE24,params=L.QP,clip=1.2,tau=210,mono=L.HUB_PRIMARY+L.GRID_WS)
mpg=L.rep("mono primary+grid", r)

# ---------- LEVER 3: log1p target ----------
log("=== LEVER 3: log1p target (tau=210 clip1.2) ===")
r=L.build(L.TE24,L.VS24,L.VE24,params=L.QP,clip=1.2,tau=210,logt=True)
lt=L.rep("log1p target", r)

# ---------- LEVER 4: isotonic post-calibration ----------
log("=== LEVER 4: isotonic per-group (tau=210 clip1.2) ===")
rA=L.build(L.TE24,L.VS24,L.VE24,params=L.QP,clip=1.2,tau=210,return_train=True)
iso_preds={}
for g in L.TARGET_COLS:
    xp=rA['train_pred'][g]
    y=L.M.labels[g].dropna().reindex(xp.index).dropna()
    xp2=xp.reindex(y.index)
    ir=IsotonicRegression(out_of_bounds='clip').fit(xp2.values,y.values)
    vp=rA['preds'][g]
    iso_preds[g]=pd.Series(ir.predict(vp.values),index=vp.index).clip(0,L.CAPACITY_KWH[g])
b=L.bi(iso_preds)
log(f"[24] {'isotonic':36s} bi={b[0]:.5f} @k={b[1]} d={b[0]-A:+.5f}")

log("=== SWEEP DONE ===")
