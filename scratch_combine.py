import sys, time
sys.path.insert(0,'/Users/ascentai/Desktop/code/study/practice2/src')
sys.path.insert(0,'/Users/ascentai/Desktop/code/study/practice2')
import numpy as np, pandas as pd
import lightgbm as lgb
import members as M
from metric import CAPACITY_KWH, TARGET_COLS, group_metric
from scratch_extra import build_extra, GROUPS

# ---------- flexible turbine builder (copy of M.turbine w/ clip + weight knobs) ----------
def turbine_combo(train_end, val_start, val_end, params=None, seeds=(42,7,13),
                  split="train", with_fa=False, X=None, clip=1.2, tau=None):
    X = X if X is not None else M.feats(split)
    fa = M.group_wind_features(split) if with_fa else None
    TURB = M._turb_energy()
    GT = {0: range(0,6), 1: range(6,12), 2: range(12,17)}
    rows = []
    for tid, (gidx, cap, energy) in TURB.items():
        e = energy.dropna()
        Xg = X.join(fa[TARGET_COLS[gidx]].reindex(X.index)) if with_fa else X
        idx = Xg.index.intersection(e.index)
        if len(idx) == 0:
            continue
        Xr = Xg.loc[idx].copy(); Xr["unit_id"] = tid; Xr["group_id"] = gidx
        if tau is None:
            w = pd.Series(np.where(idx < "2023-01-01", 0.5, 1.0), index=idx)
        else:
            age = (pd.Timestamp(train_end) - pd.DatetimeIndex(idx)).days.astype(float)
            w = pd.Series(np.exp(-age/float(tau)), index=idx)
        rows.append((Xr, (e.loc[idx]/cap).clip(0, clip), w, pd.Series(idx, index=idx)))
    Xpt, ypt, wpt, t_s = (pd.concat(z) for z in zip(*rows))
    trt = (t_s < train_end).values
    models = [lgb.LGBMRegressor(**{**M.LGB_BASE, **(params or {})}, random_state=sd)
              .fit(Xpt[trt], ypt[trt], sample_weight=wpt[trt],
                   categorical_feature=["unit_id","group_id"]) for sd in seeds]
    out = {}
    for gi, g in enumerate(TARGET_COLS):
        Xg = X.join(fa[g].reindex(X.index)) if with_fa else X
        vp = Xg.index[(Xg.index >= val_start) & (Xg.index <= val_end)]
        s = pd.Series(0.0, index=vp)
        for tid in GT[gi]:
            cap = TURB[tid][1]
            Xv = Xg.loc[vp].copy(); Xv["unit_id"] = tid; Xv["group_id"] = gi
            pr = np.mean([m.predict(Xv) for m in models], axis=0)
            s = s.add(pd.Series(np.clip(pr, 0, clip)*cap, index=vp), fill_value=0)
        out[g] = s.clip(0, CAPACITY_KWH[g])
    return out

# ---------- bias-invariant over a subset of groups ----------
def bi_groups(preds, vs, ve, groups):
    ks = np.arange(0.80,1.251,0.01); best=(-1,1.0,0,0)
    for k in ks:
        nm=[]; fi=[]
        for g in groups:
            p=preds[g]; p=p[(p.index>=vs)&(p.index<=ve)]
            p=(p*k).rolling(3,center=True,min_periods=1).mean().clip(
                lower=M.FLOORS[g]*CAPACITY_KWH[g], upper=CAPACITY_KWH[g])
            y=M.labels[g].dropna().reindex(p.index).dropna()
            a,b,_=group_metric(y.values,p.reindex(y.index).values,CAPACITY_KWH[g])
            nm.append(a); fi.append(b)
        t=0.5*(1-np.mean(nm))+0.5*np.mean(fi)
        if t>best[0]: best=(t,round(float(k),3),1-np.mean(nm),np.mean(fi))
    return best

# ---------- feature builders ----------
extra_tr = build_extra('train')
base_tr  = M.feats('train')
G4G5 = GROUPS['G4_500'] + GROUPS['G5_stab']
def X_g4g5(base, extra):
    return base.copy().join(extra[G4G5].reindex(base.index))

VS24,VE24 = '2024-01-01 01:00:00','2025-01-01 00:00:00'
TE24 = '2024-01-01 01:00:00'
VS23,VE23 = '2023-01-01 01:00:00','2024-01-01 00:00:00'
TE23 = '2023-01-01 01:00:00'
G12 = ['kpx_group_1','kpx_group_2']

QP = {'objective':'quantile','alpha':0.70,'n_jobs':4}
PL = {'n_jobs':4}  # plain l1

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv)>1 else 'all'
    SEEDS = (42,7,13)
    X24 = X_g4g5(base_tr, extra_tr)
    t0=time.time()

    def report24(name, preds):
        bi = M.bias_invariant_score(preds)
        print(f"[2024] {name:32s} biFoldB={bi[0]:.5f} @k={bi[1]} (1-nMAE={bi[2]:.5f} FICR={bi[3]:.5f}) d={bi[0]-0.64119:+.5f} [{time.time()-t0:.0f}s]", flush=True)
        return bi

    if which in ('all','base'):
        report24("turbine base (l1,clip1.2,step)", M.turbine(TE24,VS24,VE24,params=PL,seeds=SEEDS))

    if which in ('all','A'):
        # A: quantile0.70 + G4G5 + exp tau210 (clip 1.2)
        pA = turbine_combo(TE24,VS24,VE24,params=QP,seeds=SEEDS,X=X24,clip=1.2,tau=210)
        report24("A q0.70+G4G5+exp210(clip1.2)", pA)

    if which in ('all','B'):
        # B: same but clip 1.0 (test stacking)
        pB = turbine_combo(TE24,VS24,VE24,params=QP,seeds=SEEDS,X=X24,clip=1.0,tau=210)
        report24("B q0.70+G4G5+exp210+clip1.0", pB)

    if which in ('all','C'):
        # C: quantile0.70 + G4G5 + clip1.0 (step weight, no exp)
        pC = turbine_combo(TE24,VS24,VE24,params=QP,seeds=SEEDS,X=X24,clip=1.0,tau=None)
        report24("C q0.70+G4G5+clip1.0(step)", pC)

    if which in ('all','D'):
        # D: quantile0.70 + G4G5 only (step, clip1.2) - isolate obj+feats
        pD = turbine_combo(TE24,VS24,VE24,params=QP,seeds=SEEDS,X=X24,clip=1.2,tau=None)
        report24("D q0.70+G4G5(step,clip1.2)", pD)

    print("done", flush=True)
