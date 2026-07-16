"""SCADA-based two-stage physics MCP pipeline.
Stage 1: empirical per-turbine / per-model power curve  measured_ws(hourly) -> measured energy(hourly)
Stage 2: LightGBM forecast features -> SCADA measured hub wind (per-group mean hourly)
Inference: forecast -> predicted wind -> Stage-1 curve -> group energy.
"""
import sys, time
sys.path.insert(0,'/Users/ascentai/Desktop/code/study/practice2')
sys.path.insert(0,'/Users/ascentai/Desktop/code/study/practice2/src')
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.isotonic import IsotonicRegression
import members as M
from metric import CAPACITY_KWH, TARGET_COLS, group_metric
from features import ROOT

# turbine specs: (tid) -> (gidx, src, wtg_i, cap_hourly, pmax_10m)
SPECS = ([(0,"vestas",i,3600.0,600.0) for i in range(1,7)]
        + [(1,"vestas",i,3600.0,600.0) for i in range(7,13)]
        + [(2,"unison",i,4200.0,700.0) for i in range(1,6)])
GT = {0: range(0,6), 1: range(6,12), 2: range(12,17)}

def load_scada():
    v = pd.read_csv(f"{ROOT}/train/scada_vestas_train.csv", encoding="utf-8-sig",
                    parse_dates=["kst_dtm"]).set_index("kst_dtm")
    u = pd.read_csv(f"{ROOT}/train/scada_unison_train.csv", encoding="utf-8-sig",
                    parse_dates=["kst_dtm"]).set_index("kst_dtm")
    return v, u

_SCADA_CACHE = None
def scada_hourly():
    """Per turbine: hourly mean measured ws, hourly energy (sum of 6 10-min, count>=6)."""
    global _SCADA_CACHE
    if _SCADA_CACHE is not None:
        return _SCADA_CACHE
    v, u = load_scada()
    turb = {}
    for tid,(gidx,src,i,cap,pmax) in enumerate(SPECS):
        df = v if src=="vestas" else u
        ws = df[f"{src}_wtg{i:02d}_ws"].where(lambda s:(s>=0)&(s<=40))
        p  = df[f"{src}_wtg{i:02d}_power_kw10m"].where(lambda s:(s>=0)&(s<=pmax*1.05))
        wsh = ws.resample("h",label="right",closed="right").mean()
        ph  = p.resample("h",label="right",closed="right").agg(["sum","count"])
        eh  = ph["sum"].where(ph["count"]>=6)
        turb[tid] = dict(gidx=gidx, src=src, cap=cap, ws=wsh, energy=eh)
    _SCADA_CACHE = turb
    return turb

# ---------------- Stage 1: power curves ----------------
def fit_isotonic(ws, energy, cap):
    m = ws.notna() & energy.notna()
    x = ws[m].values; y = energy[m].values.clip(0, cap)
    ir = IsotonicRegression(y_min=0, y_max=cap, increasing=True, out_of_bounds="clip")
    ir.fit(x, y)
    return ir

def build_curves(train_end, mode="model", density=False, air=None):
    """mode: 'model' (one curve per src, per-turbine energy) or 'turbine' (per tid).
    density: if True fit on density-corrected wind v*(rho/rho_ref)^(1/3)."""
    turb = scada_hourly()
    def corr(ws_series):
        if not density: return ws_series
        rho = air.reindex(ws_series.index)
        ref = air.median()
        return ws_series * (rho/ref)**(1/3.0)
    if mode=="turbine":
        curves = {}
        for tid,d in turb.items():
            ws=d["ws"]; en=d["energy"]
            tr = ws.index < train_end
            curves[tid]=fit_isotonic(corr(ws)[tr], en[tr], d["cap"])
        return curves
    else:  # per model: pool all turbines of that src
        by_src={}
        for src in ("vestas","unison"):
            xs=[]; ys=[]; cap=None
            for tid,d in turb.items():
                if d["src"]!=src: continue
                cap=d["cap"]
                tr=d["ws"].index<train_end
                w=corr(d["ws"])[tr]; e=d["energy"][tr]
                m=w.notna()&e.notna()
                xs.append(w[m].values); ys.append(e[m].values)
            X=np.concatenate(xs) if xs else np.array([]); Y=np.concatenate(ys) if ys else np.array([])
            if len(X)==0:
                by_src[src]=None; continue
            ir=IsotonicRegression(y_min=0,y_max=cap,increasing=True,out_of_bounds="clip")
            ir.fit(X,Y.clip(0,cap))
            by_src[src]=ir
        return by_src

# ---------------- Stage 2: forecast -> measured group wind ----------------
def group_wind_target():
    """Per group: mean over member turbines of hourly-mean measured ws."""
    turb=scada_hourly()
    out={}
    for gi in range(3):
        cols=[turb[t]["ws"] for t in GT[gi]]
        out[gi]=pd.concat(cols,axis=1).mean(axis=1)
    return out

def physics_pipeline(train_end, val_start, val_end, X, seeds=(42,7,13),
                     mode="model", density=False, params=None, wind_clip=None):
    gw = group_wind_target()
    air = X["air_density"] if density and "air_density" in X.columns else None
    curves = build_curves(train_end, mode=mode, density=density, air=air)
    turb = scada_hourly()
    p = {**(M.LGB_BASE), **(params or {})}
    out={}
    wind_pred={}
    for gi,g in enumerate(TARGET_COLS):
        y=gw[gi].dropna()
        idx=X.index.intersection(y.index)
        tr=idx[idx<train_end]
        if len(tr)==0:
            continue
        # stage 2 model: forecast -> measured group wind
        models=[lgb.LGBMRegressor(**p, random_state=s).fit(X.loc[tr], y.loc[tr]) for s in seeds]
        vp=X.index[(X.index>=val_start)&(X.index<=val_end)]
        wpred=np.mean([m.predict(X.loc[vp]) for m in models],axis=0)
        if wind_clip: wpred=np.clip(wpred,0,wind_clip)
        wpred=pd.Series(wpred,index=vp)
        wind_pred[g]=wpred
        # density correct predicted wind at inference
        if density:
            rho=air.reindex(vp); ref=air.median()
            wpred_c=wpred*(rho/ref)**(1/3.0)
        else:
            wpred_c=wpred
        # stage 1: apply curve, sum over turbines
        s=pd.Series(0.0,index=vp)
        for tid in GT[gi]:
            if mode=="turbine":
                ir=curves[tid]
            else:
                ir=curves[turb[tid]["src"]]
            e=pd.Series(ir.predict(wpred_c.values),index=vp)
            s=s.add(e,fill_value=0)
        out[g]=s.clip(0,CAPACITY_KWH[g])
    return out, wind_pred
