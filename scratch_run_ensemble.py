import sys, time, itertools
sys.path.insert(0,'/Users/ascentai/Desktop/code/study/practice2')
sys.path.insert(0,'/Users/ascentai/Desktop/code/study/practice2/src')
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.ensemble import HistGradientBoostingRegressor
import members as M
from metric import CAPACITY_KWH, TARGET_COLS, group_metric
from scratch_combine import turbine_combo, X_g4g5, bi_groups
from scratch_extra import build_extra, GROUPS

t0=time.time()
def log(*a): print(*a, f"[{time.time()-t0:.0f}s]", flush=True)

SEEDS=(42,7,13)
QP={'objective':'quantile','alpha':0.70,'n_jobs':4}
QPP={'objective':'quantile','alpha':0.70,'num_leaves':31,'min_child_samples':150,'n_jobs':4}

VS24,VE24='2024-01-01 01:00:00','2025-01-01 00:00:00'; TE24='2024-01-01 01:00:00'
VS23,VE23='2023-01-01 01:00:00','2024-01-01 00:00:00'; TE23='2023-01-01 01:00:00'
G12=['kpx_group_1','kpx_group_2']

base=M.feats('train'); extra=build_extra('train'); X=X_g4g5(base,extra)
log("features built")

# ---- HGB per-group member (loss=absolute_error), G4/G5 included in X ----
def hgb_member(train_end, val_start, val_end, X=X, seeds=SEEDS):
    out={}
    for g in TARGET_COLS:
        y=M.labels[g].dropna()
        idx=X.index.intersection(y.index)
        tr=idx[idx<train_end]
        vp=X.index[(X.index>=val_start)&(X.index<=val_end)]
        preds=[]
        for s in seeds:
            m=HistGradientBoostingRegressor(loss='absolute_error', learning_rate=0.05,
                max_iter=700, max_leaf_nodes=63, min_samples_leaf=40, random_state=s)
            m.fit(X.loc[tr], (y.loc[tr]/CAPACITY_KWH[g]).values)
            preds.append(m.predict(X.loc[vp]))
        pr=np.mean(preds,axis=0)
        out[g]=pd.Series(np.clip(pr,0,1.15)*CAPACITY_KWH[g], index=vp)
    return out

def build_members(train_end, vs, ve):
    A  = turbine_combo(train_end,vs,ve, params=QP, seeds=SEEDS, X=X, clip=1.2, tau=210)
    GD = M.group_direct(train_end,vs,ve, params=QP, seeds=SEEDS, with_fa=True, X=X)
    PL = M.pooled(train_end,vs,ve, params=QPP, seeds=SEEDS, with_fa=True, X=X)
    HG = hgb_member(train_end,vs,ve, X=X)
    return {'A':A,'GD':GD,'PL':PL,'HG':HG}

# ---- 2024 members + solo scores ----
mem=build_members(TE24,VS24,VE24)
log("2024 members built")
names=['A','GD','PL','HG']
solo={}
for n in names:
    bi=M.bias_invariant_score(mem[n])
    solo[n]=bi
    log(f"SOLO 2024 {n:4s} biFoldB={bi[0]:.5f} @k={bi[1]} (1-nMAE={bi[2]:.5f} FICR={bi[3]:.5f})")

A2024=solo['A'][0]
log(f"Recipe A 2024 baseline = {A2024:.5f}")

# ---- convex weight search (0.05 step) over 4 members ----
grid=[i/20 for i in range(21)]
results=[]
for combo in itertools.product(grid, repeat=4):
    if abs(sum(combo)-1.0)>1e-9: continue
    w=combo
    bl=M.blend([mem[n] for n in names], w)
    bi=M.bias_invariant_score(bl)
    results.append((bi[0], w, bi))
results.sort(reverse=True)
log(f"searched {len(results)} convex blends")
print("TOP 15 blends (2024):", flush=True)
for sc,w,bi in results[:15]:
    print(f"  w(A,GD,PL,HG)={tuple(round(x,2) for x in w)} biFoldB={sc:.5f} @k={bi[1]} d_vsA={sc-A2024:+.5f}", flush=True)

# candidate winners = blends beating A on 2024, prefer diversity (not pure A)
beaters=[(sc,w,bi) for sc,w,bi in results if sc>A2024+1e-9 and w!=(1.0,0,0,0)]
log(f"{len(beaters)} blends beat A on 2024")

# ---- 2023 robustness gate ----
# Recipe A alone on 2023-g1g2 for reference
memb23=build_members(TE23,VS23,VE23)
log("2023 members built")
A23=bi_groups(memb23['A'], VS23, VE23, G12)
log(f"Recipe A 2023-g1g2 = {A23[0]:.5f} @k={A23[1]}  (target 0.64885)")

# also report solo 2023-g1g2 for each member
for n in names:
    b=bi_groups(memb23[n], VS23, VE23, G12)
    log(f"SOLO 2023-g1g2 {n:4s} = {b[0]:.5f} @k={b[1]}")

# test top beaters on 2023 gate
print("=== 2023 gate for top 2024 beaters ===", flush=True)
gate_pass=[]
tested=set()
for sc,w,bi in beaters[:40]:
    if w in tested: continue
    tested.add(w)
    bl23=M.blend([memb23[n] for n in names], w)
    g23=bi_groups(bl23, VS23, VE23, G12)
    ok = (sc>A2024+1e-9) and (g23[0]>A23[0]+1e-9)
    if ok: gate_pass.append((sc,g23[0],w,bi))
    print(f"  w={tuple(round(x,2) for x in w)} 2024={sc:.5f}(d{sc-A2024:+.5f}) 2023g1g2={g23[0]:.5f}(d{g23[0]-A23[0]:+.5f}) {'PASS' if ok else 'fail'}", flush=True)

print("=== GATE PASSERS (beat A on BOTH) ===", flush=True)
gate_pass.sort(key=lambda r:-(r[0]+r[1]))
for sc,g,w,bi in gate_pass:
    print(f"  w(A,GD,PL,HG)={tuple(round(x,2) for x in w)} 2024={sc:.5f} 2023g1g2={g:.5f}", flush=True)
if not gate_pass:
    print("  NONE - recommend single-model A", flush=True)
log("done")
