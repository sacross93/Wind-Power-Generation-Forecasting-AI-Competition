import sys, time
sys.path.insert(0,'/Users/ascentai/Desktop/code/study/practice2')
sys.path.insert(0,'/Users/ascentai/Desktop/code/study/practice2/src')
import numpy as np, pandas as pd
import lightgbm as lgb
import members as M
from metric import CAPACITY_KWH, TARGET_COLS, group_metric
from scratch_extra import build_extra, GROUPS
from sklearn.isotonic import IsotonicRegression

t0=time.time()
def log(m): print(m, flush=True)

# ---- build features once ----
base_tr  = M.feats('train')
extra_tr = build_extra('train')
G4G5 = GROUPS['G4_500'] + GROUPS['G5_stab']
def X_g4g5(base, extra):
    return base.copy().join(extra[G4G5].reindex(base.index))
X = X_g4g5(base_tr, extra_tr)
log(f"features built cols={X.shape[1]} [{time.time()-t0:.0f}s]")

VS24,VE24 = '2024-01-01 01:00:00','2025-01-01 00:00:00'; TE24='2024-01-01 01:00:00'
VS23,VE23 = '2023-01-01 01:00:00','2024-01-01 00:00:00'; TE23='2023-01-01 01:00:00'
G12=['kpx_group_1','kpx_group_2']
QP={'objective':'quantile','alpha':0.70,'n_jobs':4}
SEEDS=(42,7,13)

TURB = M._turb_energy()
GT = {0: range(0,6), 1: range(6,12), 2: range(12,17)}

# candidate hub-wind feature sets for monotone constraint
FULL_COLS = list(X.columns) + ['unit_id','group_id']
HUB_PRIMARY = ['ld_ws117','ld_ws117_cu','ld_ws50max','ld_ws50max_sq','ld_ws50max_cu',
               'gf_ws850','gf_ws850_cu','rho_v3']
GRID_WS = [c for c in X.columns if c.startswith('ld_ws50max_g') or c.startswith('gf_ws850_g')]

def make_mono(cols_pos):
    return [1 if c in set(cols_pos) else 0 for c in FULL_COLS]

def build(train_end, val_start, val_end, params=None, seeds=SEEDS, clip=1.2, tau=210,
          mono=None, logt=False, return_train=False):
    """flexible turbine builder. mono=list of col names for +1 constraint. logt=log1p target."""
    rows=[]
    for tid,(gidx,cap,energy) in TURB.items():
        e=energy.dropna()
        idx=X.index.intersection(e.index)
        if len(idx)==0: continue
        Xr=X.loc[idx].copy(); Xr['unit_id']=tid; Xr['group_id']=gidx
        cf=(e.loc[idx]/cap).clip(0,clip)
        if tau is None:
            w=pd.Series(np.where(idx<'2023-01-01',0.5,1.0),index=idx)
        else:
            age=(pd.Timestamp(train_end)-pd.DatetimeIndex(idx)).days.astype(float)
            w=pd.Series(np.exp(-age/float(tau)),index=idx)
        rows.append((Xr,cf,w,pd.Series(idx,index=idx)))
    Xpt,ypt,wpt,t_s=(pd.concat(z) for z in zip(*rows))
    trt=(t_s<train_end).values
    ytr = np.log1p(ypt[trt]) if logt else ypt[trt]
    pp={**M.LGB_BASE,**(params or {})}
    if mono is not None:
        pp['monotone_constraints']=make_mono(mono)
        if pp.get('objective')=='quantile':
            pp['objective']='l1'  # quantile+monotone unsupported in this lgbm
    models=[lgb.LGBMRegressor(**pp,random_state=sd).fit(
        Xpt[trt],ytr,sample_weight=wpt[trt],
        categorical_feature=['unit_id','group_id']) for sd in seeds]
    # per-group val preds (sum of turbine cf*cap)
    out={}
    # also collect per-group train cf preds & actuals for isotonic
    train_cf_pred={g:[] for g in TARGET_COLS}; train_cf_act={g:[] for g in TARGET_COLS}
    for gi,g in enumerate(TARGET_COLS):
        vp=X.index[(X.index>=val_start)&(X.index<=val_end)]
        s=pd.Series(0.0,index=vp)
        for tid in GT[gi]:
            cap=TURB[tid][1]
            Xv=X.loc[vp].copy(); Xv['unit_id']=tid; Xv['group_id']=gi
            pr=np.mean([m.predict(Xv) for m in models],axis=0)
            if logt: pr=np.expm1(pr)
            s=s.add(pd.Series(np.clip(pr,0,clip)*cap,index=vp),fill_value=0)
        out[g]=s.clip(0,CAPACITY_KWH[g])
    res={'preds':out,'models':models}
    if return_train:
        # group-level train cf pred vs actual using labels (group energy)
        for gi,g in enumerate(TARGET_COLS):
            tp=X.index[X.index<train_end]
            s=pd.Series(0.0,index=tp)
            for tid in GT[gi]:
                cap=TURB[tid][1]
                Xv=X.loc[tp].copy(); Xv['unit_id']=tid; Xv['group_id']=gi
                pr=np.mean([m.predict(Xv) for m in models],axis=0)
                if logt: pr=np.expm1(pr)
                s=s.add(pd.Series(np.clip(pr,0,clip)*cap,index=tp),fill_value=0)
            res.setdefault('train_pred',{})[g]=s.clip(0,CAPACITY_KWH[g])
    return res

def bi(preds, vs=VS24, ve=VE24):
    return M.bias_invariant_score(preds, vs, ve)

def bi_groups(preds, vs, ve, groups):
    ks=np.arange(0.80,1.251,0.01); best=(-1,1.0,0,0)
    for k in ks:
        nm=[];fi=[]
        for g in groups:
            p=preds[g]; p=p[(p.index>=vs)&(p.index<=ve)]
            p=(p*k).rolling(3,center=True,min_periods=1).mean().clip(
                lower=M.FLOORS[g]*CAPACITY_KWH[g],upper=CAPACITY_KWH[g])
            y=M.labels[g].dropna().reindex(p.index).dropna()
            a,b,_=group_metric(y.values,p.reindex(y.index).values,CAPACITY_KWH[g])
            nm.append(a);fi.append(b)
        t=0.5*(1-np.mean(nm))+0.5*np.mean(fi)
        if t>best[0]: best=(t,round(float(k),3),1-np.mean(nm),np.mean(fi))
    return best

def rep(name, r, d0=0.65094):
    b=bi(r['preds'])
    log(f"[24] {name:36s} bi={b[0]:.5f} @k={b[1]} (1-nMAE={b[2]:.5f} FICR={b[3]:.5f}) d={b[0]-d0:+.5f} [{time.time()-t0:.0f}s]")
    return b[0]
