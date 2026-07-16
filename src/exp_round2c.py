"""2라운드 후처리 실험 (R9~R10) — 재학습 없는 순수 후처리 검증.

R9. 예측 하한(floor): 평가 산식의 구조적 성질 이용.
    실측 < 0.1c 시간은 평가 제외 -> 평가되는 모든 시나리오에서 실측 >= 0.1c.
    따라서 예측 q < 0.1c 를 0.1c로 올리면 |q-Y|가 모든 평가 케이스에서 감소 (무손실).
    하한을 0.1c보다 더 올리면? (조건부 중앙값은 더 높을 수 있음) -> 그리드 탐색 + 이중 폴드 전이.

R10. 3h 중심 이동평균 스무딩: NWP 타이밍 오차 완화용. 분산 축소 vs 램프 뭉갬 트레이드오프 검증.

베이스: 2b 승자 구성의 폴드 예측을 재생성해 후처리만 비교.
"""

import json
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

from features import ROOT, build_features_v2, load_labels
from metric import CAPACITY_KWH, TARGET_COLS, group_metric

SEEDS = (42, 7, 2026)
FOLDS = [("A", "2023-01-01 01:00:00", "2024-01-01 01:00:00"),
         ("B", "2024-01-01 01:00:00", "2026-01-01 01:00:00")]
labels = load_labels()
results = {}

USE_INTERACTIONS = "--no-inter" not in sys.argv
USE_CF_WEIGHT = "--no-cfw" not in sys.argv

BASE = dict(objective="quantile", alpha=0.8, n_estimators=800, learning_rate=0.05,
            num_leaves=63, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
            min_child_samples=40, verbose=-1)

print(f"베이스 구성: 상호작용={USE_INTERACTIONS}, cf가중={USE_CF_WEIGHT}")
X = build_features_v2("train")
if USE_INTERACTIONS:
    for ws, sn, cs in [("ld_ws50max", "ld_wd_sin", "ld_wd_cos"),
                       ("ld_ws117", "ld_wd_sin", "ld_wd_cos"),
                       ("gf_ws850", "gf_wd850_sin", "gf_wd850_cos")]:
        X[f"{ws}_x_sin"] = X[ws] * X[sn]
        X[f"{ws}_x_cos"] = X[ws] * X[cs]

rows = []
for gi, g in enumerate(TARGET_COLS):
    y = labels[g].dropna()
    idx = X.index.intersection(y.index)
    Xg = X.loc[idx].copy()
    Xg["group_id"] = gi
    w = np.where(idx < "2023-01-01", 0.5, 1.0)
    if USE_CF_WEIGHT:
        w = w * (0.3 + (y.loc[idx] / CAPACITY_KWH[g]).values)
    rows.append((Xg, y.loc[idx] / CAPACITY_KWH[g], pd.Series(w, index=idx),
                 pd.Series(gi, index=idx), pd.Series(idx, index=idx)))
Xp, yp, wp, gp, tp = (pd.concat(x) for x in zip(*rows))

fold_preds = {}
for f, s, e in FOLDS:
    tr = tp < s
    va = (tp >= s) & (tp < e)
    pv = np.mean([lgb.LGBMRegressor(**BASE, random_state=sd)
                  .fit(Xp[tr], yp[tr], sample_weight=wp[tr], categorical_feature=["group_id"])
                  .predict(Xp[va]) for sd in SEEDS], axis=0)
    fold_preds[f] = {}
    for gi, g in enumerate(TARGET_COLS):
        m = (gp[va] == gi).values
        fold_preds[f][g] = pd.Series(np.clip(pv[m] * CAPACITY_KWH[g], 0, CAPACITY_KWH[g]),
                                     index=tp[va][m])


def eval_dual(tag, preds_by_fold):
    ss = {}
    for f, preds in preds_by_fold.items():
        nmaes, ficrs = [], []
        for g in TARGET_COLS:
            y = labels[g].dropna().reindex(preds[g].index).dropna()
            if len(y) == 0:
                continue
            nmae, ficr, _ = group_metric(y.values, preds[g].reindex(y.index).values, CAPACITY_KWH[g])
            nmaes.append(nmae); ficrs.append(ficr)
        s = 0.5 * (1 - np.mean(nmaes)) + 0.5 * np.mean(ficrs)
        ss[f] = round(float(s), 4)
    avg = np.mean(list(ss.values()))
    print(f"  [{tag}] foldA={ss['A']:.4f} foldB={ss['B']:.4f} 평균={avg:.4f}")
    results[tag] = {**ss, "avg": round(float(avg), 4)}
    return avg


print("\n기준 (후처리 없음):")
eval_dual("P0_base", fold_preds)

print("\n[R9] 예측 하한 floor 탐색 (x 설비용량):")
for floor in [0.10, 0.12, 0.14, 0.16]:
    fp = {f: {g: fold_preds[f][g].clip(lower=floor * CAPACITY_KWH[g]) for g in TARGET_COLS}
          for f in fold_preds}
    eval_dual(f"P_floor_{floor}", fp)

print("\n[R10] 3h 중심 이동평균 스무딩:")
fp = {f: {g: pd.Series(fold_preds[f][g].rolling(3, center=True, min_periods=1).mean(),
                       index=fold_preds[f][g].index).clip(0, CAPACITY_KWH[g])
          for g in TARGET_COLS} for f in fold_preds}
eval_dual("P_smooth3", fp)

print("\n[R9+R10] floor(최적) + 스무딩 결합:")
best_floor = max([0.10, 0.12, 0.14, 0.16], key=lambda fl: results[f"P_floor_{fl}"]["avg"])
fp = {f: {g: fold_preds[f][g].rolling(3, center=True, min_periods=1).mean()
          .clip(lower=best_floor * CAPACITY_KWH[g], upper=CAPACITY_KWH[g]) for g in TARGET_COLS}
      for f in fold_preds}
eval_dual(f"P_smooth_floor_{best_floor}", fp)

with open(f"{ROOT}/output/results/experiments_round2c.json", "w") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print("\nsaved -> output/results/experiments_round2c.json")
