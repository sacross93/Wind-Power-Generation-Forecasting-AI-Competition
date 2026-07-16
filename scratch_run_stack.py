import sys, time
sys.path.insert(0,'/Users/ascentai/Desktop/code/study/practice2')
sys.path.insert(0,'/Users/ascentai/Desktop/code/study/practice2/src')
import numpy as np, pandas as pd
import lightgbm as lgb
import members as M
from metric import CAPACITY_KWH, TARGET_COLS, group_metric
from scratch_combine import turbine_combo, X_g4g5, bi_groups
from scratch_extra import build_extra, GROUPS
from sklearn.linear_model import Ridge

t0=time.time()
def log(m): print(m, flush=True)

base=M.feats('train'); extra=build_extra('train')
XA=X_g4g5(base,extra)
log(f"XA cols={XA.shape[1]} [{time.time()-t0:.0f}s]")

QP={'objective':'quantile','alpha':0.70,'n_jobs':4}
PL={'n_jobs':4}
SEEDS=(42,7,13)
D0=0.65094

def bi(preds, vs, ve):
    return M.bias_invariant_score(preds, vs, ve)

# safe group_direct that skips groups with empty pre-train_end training (e.g. g3 before 2023)
from metric import CAPACITY_KWH as CAP
def group_direct_safe(train_end, vs, ve, with_fa=True):
    fa=M.group_wind_features('train') if with_fa else None
    out={}
    for g in TARGET_COLS:
        y=M.labels[g].dropna()
        Xg=XA.join(fa[g].reindex(XA.index)) if with_fa else XA
        idx=Xg.index.intersection(y.index)
        tr=idx[idx<train_end]
        if len(tr)==0: continue
        vp=Xg.index[(Xg.index>=vs)&(Xg.index<=ve)]
        pr=M._fit_predict(Xg.loc[tr], y.loc[tr]/CAP[g], Xg.loc[vp], PL, SEEDS)
        out[g]=pd.Series(np.clip(pr,0,1.15)*CAP[g], index=vp)
    return out

# ---- diverse members. each returns dict group->energy Series over [vs,ve] ----
def members_at(train_end, vs, ve):
    m1=turbine_combo(train_end,vs,ve,params=QP,seeds=SEEDS,X=XA,clip=1.2,tau=210)   # recipe A
    m2=group_direct_safe(train_end,vs,ve,with_fa=True)                              # group-direct+FA (l1)
    m3=M.pooled(train_end,vs,ve,params=QP,seeds=SEEDS,X=XA)                          # pooled quantile
    return {'turbA':m1,'gdFA':m2,'pooled':m3}

# fold for meta-training: members trained on <2023 predict 2023
log("building 2023 OOF members...")
M23=members_at('2023-01-01 01:00:00','2023-01-01 01:00:00','2024-01-01 00:00:00')
log(f"2023 members done [{time.time()-t0:.0f}s]")
# fold for final: members trained on <2024 predict 2024
log("building 2024 members...")
M24=members_at('2024-01-01 01:00:00','2024-01-01 01:00:00','2025-01-01 00:00:00')
log(f"2024 members done [{time.time()-t0:.0f}s]")

NAMES=['turbA','gdFA','pooled']

# report each single member on 2024
log("=== single members on 2024 (bias-inv) ===")
single={}
for n in NAMES:
    b=bi(M24[n],'2024-01-01 01:00:00','2025-01-01 00:00:00')
    single[n]=b[0]
    log(f"  {n:8s} bi={b[0]:.5f} @k={b[1]} d={b[0]-D0:+.5f}")

# simple equal blend & best-pair blends
def blendp(members, w):
    return {g: sum(wi*m[g] for wi,m in zip(w,members)) for g in TARGET_COLS}
eq=blendp([M24[n] for n in NAMES],[1/3,1/3,1/3])
b=bi(eq,'2024-01-01 01:00:00','2025-01-01 00:00:00')
log(f"  equal-blend bi={b[0]:.5f} @k={b[1]} d={b[0]-D0:+.5f}")

# grid-search simple convex blend weights (on 2023 to avoid tuning on 2024)
def stack_df(MM, vs, ve, groups=TARGET_COLS):
    # returns X (rows= group x time) of member cf, y actual cf, plus index info
    rows_x=[]; rows_y=[]; meta_extra=[]
    for g in groups:
        gi=TARGET_COLS.index(g)
        idx=MM[NAMES[0]][g].index
        idx=idx[(idx>=vs)&(idx<=ve)]
        y=M.labels[g].reindex(idx)/CAPACITY_KWH[g]
        feat={n: (MM[n][g].reindex(idx)/CAPACITY_KWH[g]).values for n in NAMES}
        df=pd.DataFrame(feat, index=idx)
        df['gid']=gi
        df['hour']=idx.hour
        rows_x.append(df); rows_y.append(y)
    X=pd.concat(rows_x); Y=pd.concat(rows_y)
    m=Y.notna().values
    return X[m], Y[m]

G12=['kpx_group_1','kpx_group_2']
X23,Y23=stack_df(M23,'2023-01-01 01:00:00','2024-01-01 00:00:00',groups=G12)
X24,Y24=stack_df(M24,'2024-01-01 01:00:00','2025-01-01 00:00:00')

# simple convex blend weight search on 2023 (bias-inv proxy: just fit shape). We select
# weights minimizing 2023 nMAE after optimal k, then apply to 2024.
def apply_weights(MM, w, groups=TARGET_COLS):
    return {g: sum(wi*MM[n][g] for wi,n in zip(w,NAMES)) for g in groups}

def score_bi_2023(w):
    p=apply_weights(M23,w,groups=G12)
    return bi_groups(p,'2023-01-01 01:00:00','2024-01-01 00:00:00',G12)[0]

best=(-1,None)
grid=np.arange(0,1.01,0.1)
for wa in grid:
    for wb in grid:
        wc=1-wa-wb
        if wc<-1e-9 or wc>1+1e-9: continue
        s=score_bi_2023((wa,wb,wc))
        if s>best[0]: best=(s,(round(wa,2),round(wb,2),round(wc,2)))
log(f"=== best convex blend on 2023: w={best[1]} (2023 bi={best[0]:.5f}) ===")
pblend24=apply_weights(M24,best[1])
b=bi(pblend24,'2024-01-01 01:00:00','2025-01-01 00:00:00')
log(f"  convex-blend(2023-tuned) on 2024 bi={b[0]:.5f} @k={b[1]} d={b[0]-D0:+.5f}")

# ---- ridge meta trained on 2023 OOF ----
FEATS_META=[['turbA','gdFA','pooled'],
            ['turbA','gdFA','pooled','hour'],
            ['turbA','gdFA','pooled','gid']]
for fm in FEATS_META:
    for alpha in [0.1,1.0,10.0]:
        r=Ridge(alpha=alpha,fit_intercept=True).fit(X23[fm], Y23)
        pr=r.predict(X24[fm])
        # reconstruct group preds
        out={}
        pr_s=pd.Series(pr, index=X24.index)
        for gi,g in enumerate(TARGET_COLS):
            sub=X24[X24['gid']==gi]
            out[g]=(pr_s.loc[sub.index].clip(0,1.15)*CAPACITY_KWH[g])
        b=bi(out,'2024-01-01 01:00:00','2025-01-01 00:00:00')
        log(f"  ridge feats={'+'.join(fm):28s} a={alpha:<4} bi={b[0]:.5f} @k={b[1]} d={b[0]-D0:+.5f} coef={np.round(r.coef_,3)}")

# ---- shallow LGBM meta on 2023 OOF ----
for fm in [['turbA','gdFA','pooled'],['turbA','gdFA','pooled','hour','gid']]:
    mdl=lgb.LGBMRegressor(objective='l1',n_estimators=200,learning_rate=0.05,num_leaves=15,
                          min_child_samples=80,subsample=0.8,colsample_bytree=0.9,verbose=-1,
                          n_jobs=4,random_state=42).fit(X23[fm],Y23)
    pr=pd.Series(mdl.predict(X24[fm]),index=X24.index)
    out={}
    for gi,g in enumerate(TARGET_COLS):
        sub=X24[X24['gid']==gi]
        out[g]=(pr.loc[sub.index].clip(0,1.15)*CAPACITY_KWH[g])
    b=bi(out,'2024-01-01 01:00:00','2025-01-01 00:00:00')
    log(f"  lgbm-meta feats={'+'.join(fm):24s} bi={b[0]:.5f} @k={b[1]} d={b[0]-D0:+.5f}")

log("done")
