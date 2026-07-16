"""Round-2 recovery: per-group alpha + robust ensemble diversity (dual gate 2024 & 2023-g1g2).

Recipe A = turbine q0.70 + G4G5 + exp tau210, clip1.2. 2024 bias-inv 0.65094, 2023-g1g2 0.64885.
"""
import sys, time
sys.path.insert(0, "/Users/ascentai/Desktop/code/study/practice2")
sys.path.insert(0, "/Users/ascentai/Desktop/code/study/practice2/src")
import numpy as np, pandas as pd
import members as M
from metric import CAPACITY_KWH, TARGET_COLS, group_metric
from scratch_combine import turbine_combo, X_g4g5, bi_groups
from scratch_extra import build_extra

base_tr = M.feats("train"); extra_tr = build_extra("train")
X = X_g4g5(base_tr, extra_tr)
VS, VE, TE = "2024-01-01 01:00:00", "2025-01-01 00:00:00", "2024-01-01 01:00:00"
VS3, VE3, TE3 = "2023-01-01 01:00:00", "2024-01-01 00:00:00", "2023-01-01 01:00:00"
G12 = ["kpx_group_1", "kpx_group_2"]
QP = lambda a: {"objective": "quantile", "alpha": a, "n_jobs": 5}
S = (42, 7, 13)
t0 = time.time()


def per_group_bi(preds, vs=VS, ve=VE, groups=TARGET_COLS):
    """각 그룹 독립 최적 k에서의 총점 평균 (per-group 캘리브레이션 반영)."""
    ks = np.arange(0.80, 1.251, 0.01)
    tot = []
    detail = {}
    for g in groups:
        best = (-1, 1.0)
        for k in ks:
            p = preds[g]; p = p[(p.index >= vs) & (p.index <= ve)]
            p = (p * k).rolling(3, center=True, min_periods=1).mean().clip(
                lower=M.FLOORS[g] * CAPACITY_KWH[g], upper=CAPACITY_KWH[g])
            y = M.labels[g].dropna().reindex(p.index).dropna()
            a, b, _ = group_metric(y.values, p.reindex(y.index).values, CAPACITY_KWH[g])
            s = 0.5 * (1 - a) + 0.5 * b
            if s > best[0]:
                best = (s, round(float(k), 3))
        detail[g] = best
        tot.append(best[0])
    return float(np.mean(tot)), detail


print("== PER-GROUP ALPHA ==", flush=True)
runs24 = {}
for a in (0.62, 0.66, 0.70, 0.74):
    runs24[a] = turbine_combo(TE, VS, VE, params=QP(a), seeds=S, X=X, clip=1.2, tau=210)
    pg, det = per_group_bi(runs24[a])
    print(f"  alpha={a}: per-group-bi(all3)={pg:.5f}  detail={ {g:det[g] for g in TARGET_COLS} }", flush=True)

# best alpha per group (by each group's own contribution)
best_a = {}
for g in TARGET_COLS:
    scores = {a: per_group_bi(runs24[a], groups=[g])[0] for a in runs24}
    best_a[g] = max(scores, key=scores.get)
print(f"  best alpha per group: {best_a}", flush=True)
mixed = {g: runs24[best_a[g]][g] for g in TARGET_COLS}
bi_single = M.bias_invariant_score(mixed)
pg_mixed, _ = per_group_bi(mixed)
print(f"  MIXED per-group-alpha: single-k bi={bi_single[0]:.5f}@k{bi_single[1]}  per-group-bi={pg_mixed:.5f}", flush=True)

# robustness of mixed (2023 g1g2). g3 alpha irrelevant for g1g2.
print("  [2023-g1g2 robustness of per-group-alpha vs A]", flush=True)
a_g12 = best_a["kpx_group_1"]  # assume g1/g2 share; if differ, test both
for a in sorted(set([best_a["kpx_group_1"], best_a["kpx_group_2"], 0.70])):
    p23 = turbine_combo(TE3, VS3, VE3, params=QP(a), seeds=S, X=X, clip=1.2, tau=210)
    r = bi_groups(p23, VS3, VE3, G12)
    print(f"    alpha={a}: 2023-g1g2 bi={r[0]:.5f}@k{r[1]}  (A=0.64885)", flush=True)

print(f"\n== ROBUST DIVERSITY ==  [{time.time()-t0:.0f}s]", flush=True)
A = runs24[0.70]
gd = M.group_direct(TE, VS, VE, params=QP(0.70), seeds=(42, 7), with_fa=True, X=X)
pl = M.pooled(TE, VS, VE, params={**QP(0.70), "num_leaves": 31, "min_child_samples": 150}, seeds=(42, 7), with_fa=True, X=X)
for nm, p in [("A_turbine", A), ("group_direct+FA+q70", gd), ("pooled+FA+q70", pl)]:
    bi = M.bias_invariant_score(p)
    print(f"  solo {nm:22s} bi24={bi[0]:.5f}@k{bi[1]}", flush=True)

best = (M.bias_invariant_score(A)[0], (1, 0, 0))
grid = [(wa, wg, round(1 - wa - wg, 2)) for wa in np.arange(0.5, 1.01, 0.1) for wg in np.arange(0, 0.51, 0.1) if wa + wg <= 1.0]
for wa, wg, wp in grid:
    bl = M.blend([A, gd, pl], [wa, wg, wp])
    s = M.bias_invariant_score(bl)[0]
    if s > best[0]:
        best = (s, (round(wa, 2), round(wg, 2), round(wp, 2)))
print(f"  BEST blend 2024: {best[1]} -> bi24={best[0]:.5f} (A=0.65094)", flush=True)

if best[0] > 0.65094 + 1e-4:
    wa, wg, wp = best[1]
    A3 = turbine_combo(TE3, VS3, VE3, params=QP(0.70), seeds=S, X=X, clip=1.2, tau=210)
    gd3 = M.group_direct(TE3, VS3, VE3, params=QP(0.70), seeds=(42, 7), with_fa=True, X=X)
    pl3 = M.pooled(TE3, VS3, VE3, params={**QP(0.70), "num_leaves": 31, "min_child_samples": 150}, seeds=(42, 7), with_fa=True, X=X)
    bl3 = M.blend([A3, gd3, pl3], [wa, wg, wp])
    r = bi_groups(bl3, VS3, VE3, G12)
    rA = bi_groups(A3, VS3, VE3, G12)
    print(f"  [2023-g1g2] blend={r[0]:.5f} vs A={rA[0]:.5f}  -> {'PASS' if r[0]>rA[0] else 'FAIL gate'}", flush=True)
else:
    print("  blend does not beat A on 2024; single-model A stands.", flush=True)
print(f"done [{time.time()-t0:.0f}s]", flush=True)
