"""후속 실험 — E5/E6 결과에서 나온 두 가지 의문 검증.

  E7. quantile alpha를 0.6보다 더 올리면? (0.65, 0.70)
      E4에서 0.55->0.60 개선 추세. 단 nMAE 악화 리스크 확인 필요.
  E8. 구간(5-bin) 캘리브레이션은 전이 실패로 기각했다.
      더 순한 "그룹별 전역 배율 1개"라면 전이되는가?
      - g1/g2: 2023 적합 -> 2024 검증
      - g3: 2024H1 적합 -> 2024H2 검증
"""

import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from features import ROOT, build_final_features, load_labels
from metric import CAPACITY_KWH, TARGET_COLS, group_metric

VAL_START = "2024-01-01 01:00:00"
SEEDS = (42, 7, 2026, 555, 91)
results = {}

print("피처 생성 중...")
X_all = build_final_features("train")
labels = load_labels()


def build_pooled(w2022=0.5):
    rows = []
    for gi, g in enumerate(TARGET_COLS):
        y = labels[g].dropna()
        idx = X_all.index.intersection(y.index)
        Xg = X_all.loc[idx].copy()
        Xg["group_id"] = gi
        rows.append((Xg, y.loc[idx] / CAPACITY_KWH[g],
                     pd.Series(np.where(idx < "2023-01-01", w2022, 1.0), index=idx),
                     pd.Series(gi, index=idx), pd.Series(idx, index=idx)))
    return tuple(pd.concat(x) for x in zip(*rows))


Xp, yp, wp, gp, tp = build_pooled()


def run(alpha, val_start=VAL_START, seeds=SEEDS):
    params = dict(objective="quantile", alpha=alpha, n_estimators=800, learning_rate=0.05,
                  num_leaves=63, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
                  min_child_samples=40, verbose=-1)
    tr = tp < val_start
    va = ~tr
    pv = np.mean([lgb.LGBMRegressor(**params, random_state=sd)
                  .fit(Xp[tr], yp[tr], sample_weight=wp[tr], categorical_feature=["group_id"])
                  .predict(Xp[va]) for sd in seeds], axis=0)
    preds = {}
    for gi, g in enumerate(TARGET_COLS):
        m = (gp[va] == gi).values
        preds[g] = pd.Series(np.clip(pv[m] * CAPACITY_KWH[g], 0, CAPACITY_KWH[g]), index=tp[va][m])
    return preds


def score_preds(preds, tag):
    nmaes, ficrs, det = [], [], {}
    for g in TARGET_COLS:
        y = labels[g].dropna().reindex(preds[g].index).dropna()
        p = preds[g].reindex(y.index)
        nmae, ficr, _ = group_metric(y.values, p.values, CAPACITY_KWH[g])
        nmaes.append(nmae); ficrs.append(ficr)
        det[g] = {"nmae": round(float(nmae), 4), "ficr": round(float(ficr), 4)}
    s = 0.5 * (1 - np.mean(nmaes)) + 0.5 * np.mean(ficrs)
    print(f"  [{tag}] 총점={s:.4f} (1-NMAE={1-np.mean(nmaes):.4f}, FICR={np.mean(ficrs):.4f}) "
          + " ".join(f"{g[-1]}:{d['nmae']:.3f}/{d['ficr']:.3f}" for g, d in det.items()))
    results[tag] = {"score": round(float(s), 4), "by_group": det}
    return s


print("\n[E7] quantile alpha 확장 탐색 (5시드)")
preds_by_alpha = {}
for alpha in [0.60, 0.65, 0.70]:
    preds_by_alpha[alpha] = run(alpha)
    score_preds(preds_by_alpha[alpha], f"E7_alpha_{alpha}")

best_alpha = max(preds_by_alpha, key=lambda a: results[f"E7_alpha_{a}"]["score"])
print(f"  -> 최적 alpha = {best_alpha}")

print("\n[E8] 전역 배율 보정 전이 검증 (최적 alpha 기준)")
# g1/g2: 2022학습 -> 2023 예측으로 배율 적합
preds23 = run(best_alpha, val_start="2023-01-01 01:00:00", seeds=SEEDS)
GRID = np.arange(0.95, 1.16, 0.01)


def fit_global_mult(p, y, cap):
    best = (1.0, -1)
    for m in GRID:
        nmae, ficr, _ = group_metric(y.values, np.clip(p.values * m, 0, cap), cap)
        s = 0.5 * (1 - nmae) + 0.5 * ficr
        if s > best[1]:
            best = (float(m), s)
    return best[0]


mults = {}
for g in ["kpx_group_1", "kpx_group_2"]:
    cap = CAPACITY_KWH[g]
    p23 = preds23[g][preds23[g].index < "2024-01-01"]
    y23 = labels[g].dropna().reindex(p23.index).dropna()
    mults[g] = fit_global_mult(p23.reindex(y23.index), y23, cap)
g = "kpx_group_3"
p24 = preds_by_alpha[best_alpha][g]
y24 = labels[g].dropna().reindex(p24.index).dropna()
h1 = y24.index < "2024-07-01"
mults[g] = fit_global_mult(p24.reindex(y24.index)[h1], y24[h1], CAPACITY_KWH[g])
print(f"  적합된 배율: { {k: round(v,3) for k,v in mults.items()} }")

# 2024 전이 평가 (g3는 H2만으로 별도 확인)
preds_cal = {g: np.clip(preds_by_alpha[best_alpha][g] * mults[g], 0, CAPACITY_KWH[g]) for g in TARGET_COLS}
score_preds(preds_cal, "E8_global_mult")
g = "kpx_group_3"
h2 = ~h1
n0 = group_metric(y24[h2].values, p24.reindex(y24.index)[h2].values, CAPACITY_KWH[g])
n1 = group_metric(y24[h2].values, np.clip(p24.reindex(y24.index)[h2].values * mults[g], 0, CAPACITY_KWH[g]), CAPACITY_KWH[g])
print(f"  g3 H1적합->H2전이: nMAE {n0[0]:.4f}->{n1[0]:.4f}, FICR {n0[1]:.4f}->{n1[1]:.4f}")
results["E8_g3_transfer"] = {"nmae_before": round(float(n0[0]), 4), "nmae_after": round(float(n1[0]), 4),
                             "ficr_before": round(float(n0[1]), 4), "ficr_after": round(float(n1[1]), 4)}

results["best_alpha"] = best_alpha
results["global_mults"] = {k: round(v, 4) for k, v in mults.items()}
with open(f"{ROOT}/output/results/experiments_followup.json", "w") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print("\nsaved -> output/results/experiments_followup.json")
