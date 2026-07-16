"""2라운드 후속 (R5~R8) — R4 기각 후 방향 전환.

R4 실패 원인 분석: 분위수 스택이 조건부 분산을 과소예측(트리 분위수의 전형적 문제)
-> 최적화기가 "6% 밴드를 맞힐 수 있다"고 과신하고 중앙값 근처를 선택 -> FICR 급락.
분포 보정(dispersion calibration)은 파라미터 추가 + 전이 리스크라 폐기하고,
"경험적으로 검증되는 단순한 장치"로 회귀:

  R5. v2 + 풍속x풍향 상호작용 피처 (EDA ⑦: 같은 풍속에서 서북서 cf 0.45 vs 동 0.24)
  R6. FICR 정합적 가중 학습: FICR은 실측 발전량 가중이므로
      학습 가중치를 (0.3 + cf)로 — 고출력 시간의 오차에 더 큰 벌점
  R7. α 블렌드: {0.7, 0.8, 0.9} 예측 평균 (단일 α 선택의 분산 축소)
  R8. R5 + R6 결합 (독립 개선이면 합산 기대)
모든 평가는 이중 폴드(A: 2023, B: 2024), 그룹별 상세 출력.
"""

import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from features import ROOT, build_features_v2, load_labels
from metric import CAPACITY_KWH, TARGET_COLS, group_metric

SEEDS = (42, 7, 2026)
FOLDS = [("A", "2023-01-01 01:00:00", "2024-01-01 01:00:00"),
         ("B", "2024-01-01 01:00:00", "2026-01-01 01:00:00")]
results = {}
labels = load_labels()

BASE = dict(objective="quantile", alpha=0.8, n_estimators=800, learning_rate=0.05,
            num_leaves=63, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
            min_child_samples=40, verbose=-1)

print("v2 피처 생성...")
X_v2 = build_features_v2("train")

# R5: 풍속x풍향 상호작용
X_v2i = X_v2.copy()
for ws, sn, cs in [("ld_ws50max", "ld_wd_sin", "ld_wd_cos"),
                   ("ld_ws117", "ld_wd_sin", "ld_wd_cos"),
                   ("gf_ws850", "gf_wd850_sin", "gf_wd850_cos")]:
    X_v2i[f"{ws}_x_sin"] = X_v2i[ws] * X_v2i[sn]
    X_v2i[f"{ws}_x_cos"] = X_v2i[ws] * X_v2i[cs]
print(f"v2: {X_v2.shape[1]}, v2+상호작용: {X_v2i.shape[1]}개")


def make_pooled(X_all, cf_weight=False):
    rows = []
    for gi, g in enumerate(TARGET_COLS):
        y = labels[g].dropna()
        idx = X_all.index.intersection(y.index)
        Xg = X_all.loc[idx].copy()
        Xg["group_id"] = gi
        w = np.where(idx < "2023-01-01", 0.5, 1.0)
        if cf_weight:
            w = w * (0.3 + (y.loc[idx] / CAPACITY_KWH[g]).values)
        rows.append((Xg, y.loc[idx] / CAPACITY_KWH[g], pd.Series(w, index=idx),
                     pd.Series(gi, index=idx), pd.Series(idx, index=idx)))
    return tuple(pd.concat(x) for x in zip(*rows))


def fold_predict(pooled, params, val_start, val_end, seeds=SEEDS):
    Xp, yp, wp, gp, tp = pooled
    tr = tp < val_start
    va = (tp >= val_start) & (tp < val_end)
    pv = np.mean([lgb.LGBMRegressor(**params, random_state=sd)
                  .fit(Xp[tr], yp[tr], sample_weight=wp[tr], categorical_feature=["group_id"])
                  .predict(Xp[va]) for sd in seeds], axis=0)
    preds = {}
    for gi, g in enumerate(TARGET_COLS):
        m = (gp[va] == gi).values
        preds[g] = pd.Series(np.clip(pv[m] * CAPACITY_KWH[g], 0, CAPACITY_KWH[g]), index=tp[va][m])
    return preds


def eval_dual(tag, preds_by_fold, show_groups=True):
    ss = {}
    for f, preds in preds_by_fold.items():
        nmaes, ficrs, det = [], [], {}
        for g in TARGET_COLS:
            y = labels[g].dropna().reindex(preds[g].index).dropna()
            if len(y) == 0:
                continue
            nmae, ficr, _ = group_metric(y.values, preds[g].reindex(y.index).values, CAPACITY_KWH[g])
            nmaes.append(nmae); ficrs.append(ficr)
            det[g] = f"{nmae:.3f}/{ficr:.3f}"
        s = 0.5 * (1 - np.mean(nmaes)) + 0.5 * np.mean(ficrs)
        ss[f] = {"score": round(float(s), 4), "one_minus_nmae": round(float(1 - np.mean(nmaes)), 4),
                 "ficr": round(float(np.mean(ficrs)), 4), "by_group": det}
    avg = np.mean([v["score"] for v in ss.values()])
    print(f"  [{tag}] foldA={ss['A']['score']:.4f} foldB={ss['B']['score']:.4f} 평균={avg:.4f}")
    if show_groups:
        print(f"        B 그룹별 nMAE/FICR: {ss['B']['by_group']}")
    results[tag] = {**ss, "avg": round(float(avg), 4)}
    return avg


pooled_v2 = make_pooled(X_v2)
pooled_v2i = make_pooled(X_v2i)
pooled_v2_w = make_pooled(X_v2, cf_weight=True)
pooled_v2i_w = make_pooled(X_v2i, cf_weight=True)

print("\n[R5] v2 + 풍속x풍향 상호작용")
eval_dual("R5_interactions", {f: fold_predict(pooled_v2i, BASE, s, e) for f, s, e in FOLDS})

print("\n[R6] v2 + 출력(cf) 가중 학습")
eval_dual("R6_cf_weight", {f: fold_predict(pooled_v2_w, BASE, s, e) for f, s, e in FOLDS})

print("\n[R7] α 블렌드 {0.7, 0.8, 0.9} (v2)")
preds_r7 = {}
for f, s, e in FOLDS:
    acc = None
    for a in [0.7, 0.8, 0.9]:
        p = fold_predict(pooled_v2, {**BASE, "alpha": a}, s, e)
        acc = p if acc is None else {g: acc[g] + p[g] for g in TARGET_COLS}
    preds_r7[f] = {g: acc[g] / 3 for g in TARGET_COLS}
eval_dual("R7_alpha_blend", preds_r7)

print("\n[R8] 상호작용 + cf 가중 결합")
eval_dual("R8_combo", {f: fold_predict(pooled_v2i_w, BASE, s, e) for f, s, e in FOLDS})

with open(f"{ROOT}/output/results/experiments_round2b.json", "w") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print("\nsaved -> output/results/experiments_round2b.json")
