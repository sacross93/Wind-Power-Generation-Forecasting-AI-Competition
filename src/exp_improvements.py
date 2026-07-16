"""개선 실험 사다리 — docs/03 진단(P1~P5)에 대한 처방을 하나씩 검증.

모든 실험은 "2022~2023 학습 → 2024 홀드아웃"을 공식 산식으로 평가하여 비교한다.

  E0. 베이스라인 (기록된 값 참조)
  E1. 최종 피처셋 (격자별 풍속 + 물리 파생 + 이웃시간)          <- P4, P5
  E2. E1 + 그룹 통합 모델 (이용률 타깃 + 그룹 id 피처)          <- P3
  E3. E2 + recency 가중치 (2022년 샘플 가중 0.5)               <- P3(H3)
  E4. quantile objective 탐색 (alpha 0.50/0.55/0.60)           <- P1
  E5. 시드 앙상블 (5 seeds)                                     <- P2
  E6. 출력 구간별 캘리브레이션 (2023에 적합 -> 2024 전이 검증)   <- P1, P2
"""

import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from features import ROOT, build_final_features, load_labels
from metric import CAPACITY_KWH, TARGET_COLS, group_metric

VAL_START = "2024-01-01 01:00:00"
results = {}

print("최종 피처 생성 중...")
X_all = build_final_features("train")
labels = load_labels()
print(f"피처 수: {X_all.shape[1]}")

BASE_PARAMS = dict(objective="l1", n_estimators=800, learning_rate=0.05, num_leaves=63,
                   subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
                   min_child_samples=40, random_state=42, verbose=-1)


def eval_preds(pred_by_group, tag):
    """2024 홀드아웃 공식 평가."""
    nmaes, ficrs, det = [], [], {}
    for g in TARGET_COLS:
        y = labels[g].dropna()
        p = pred_by_group[g].reindex(y.index).dropna()
        y = y.reindex(p.index)
        nmae, ficr, n = group_metric(y.values, p.values, CAPACITY_KWH[g])
        nmaes.append(nmae); ficrs.append(ficr)
        det[g] = {"nmae": round(float(nmae), 4), "ficr": round(float(ficr), 4)}
    score = 0.5 * (1 - np.mean(nmaes)) + 0.5 * np.mean(ficrs)
    print(f"  [{tag}] 총점={score:.4f} (1-NMAE={1-np.mean(nmaes):.4f}, FICR={np.mean(ficrs):.4f}) "
          + " ".join(f"{g[-1]}:{d['nmae']:.3f}/{d['ficr']:.3f}" for g, d in det.items()))
    results[tag] = {"score": round(float(score), 4), "one_minus_nmae": round(float(1 - np.mean(nmaes)), 4),
                    "ficr": round(float(np.mean(ficrs)), 4), "by_group": det}
    return score


# ---------------------------------------------------------------- E1: 그룹별 + 최종 피처
def run_per_group(params, seeds=(42,), val_start=VAL_START, train_start=None):
    preds = {}
    for g in TARGET_COLS:
        y = labels[g].dropna()
        idx = X_all.index.intersection(y.index)
        X, yg = X_all.loc[idx], y.loc[idx]
        tr = idx < val_start
        if train_start:
            tr &= idx >= train_start
        va = idx >= val_start
        ps = []
        for sd in seeds:
            m = lgb.LGBMRegressor(**{**params, "random_state": sd})
            m.fit(X[tr], yg[tr])
            ps.append(m.predict(X[va]))
        preds[g] = pd.Series(np.clip(np.mean(ps, axis=0), 0, CAPACITY_KWH[g]), index=idx[va])
    return preds


print("\n[E1] 최종 피처셋 + 그룹별 모델")
preds_e1 = run_per_group(BASE_PARAMS)
eval_preds(preds_e1, "E1_final_features")


# ---------------------------------------------------------------- E2: 통합 모델
def build_pooled(weights_2022=1.0):
    """(time x group) 스택. 타깃 = 이용률(cf). 그룹 id는 categorical."""
    rows_X, rows_y, rows_w, rows_g, rows_t = [], [], [], [], []
    for gi, g in enumerate(TARGET_COLS):
        y = labels[g].dropna()
        idx = X_all.index.intersection(y.index)
        Xg = X_all.loc[idx].copy()
        Xg["group_id"] = gi
        rows_X.append(Xg)
        rows_y.append(y.loc[idx] / CAPACITY_KWH[g])
        w = np.where(idx < "2023-01-01", weights_2022, 1.0)
        rows_w.append(pd.Series(w, index=idx))
        rows_g.append(pd.Series(gi, index=idx))
        rows_t.append(pd.Series(idx, index=idx))
    return (pd.concat(rows_X), pd.concat(rows_y), pd.concat(rows_w),
            pd.concat(rows_g), pd.concat(rows_t))


def run_pooled(params, seeds=(42,), weights_2022=1.0, val_start=VAL_START):
    Xp, yp, wp, gp, tp = build_pooled(weights_2022)
    tr = tp < val_start
    va = ~tr
    preds_stack = []
    for sd in seeds:
        m = lgb.LGBMRegressor(**{**params, "random_state": sd})
        m.fit(Xp[tr], yp[tr], sample_weight=wp[tr],
              categorical_feature=["group_id"])
        preds_stack.append(m.predict(Xp[va]))
    pv = np.mean(preds_stack, axis=0)
    preds = {}
    for gi, g in enumerate(TARGET_COLS):
        mask = (gp[va] == gi).values
        preds[g] = pd.Series(np.clip(pv[mask] * CAPACITY_KWH[g], 0, CAPACITY_KWH[g]),
                             index=tp[va][mask])
    return preds


print("\n[E2] 그룹 통합 모델 (cf 타깃 + group_id)")
preds_e2 = run_pooled(BASE_PARAMS)
eval_preds(preds_e2, "E2_pooled")

print("\n[E3] E2 + recency 가중 (2022 가중 0.5)")
preds_e3 = run_pooled(BASE_PARAMS, weights_2022=0.5)
eval_preds(preds_e3, "E3_recency")

# ---------------------------------------------------------------- E4: quantile
for alpha in [0.55, 0.60]:
    print(f"\n[E4] quantile alpha={alpha} (통합 모델)")
    qp = {**BASE_PARAMS, "objective": "quantile", "alpha": alpha}
    preds_q = run_pooled(qp, weights_2022=0.5)
    eval_preds(preds_q, f"E4_quantile_{alpha}")

# ---------------------------------------------------------------- E5: 시드 앙상블
print("\n[E5] 최선 구성 + 5시드 앙상블")
SEEDS = (42, 7, 2026, 555, 91)
best_obj_tag = max((k for k in results if k.startswith(("E2", "E3", "E4"))), key=lambda k: results[k]["score"])
print(f"  (E2~E4 중 최고: {best_obj_tag})")
if "quantile" in best_obj_tag:
    alpha = float(best_obj_tag.split("_")[-1])
    best_params = {**BASE_PARAMS, "objective": "quantile", "alpha": alpha}
else:
    best_params = BASE_PARAMS
preds_e5 = run_pooled(best_params, seeds=SEEDS, weights_2022=0.5)
eval_preds(preds_e5, "E5_seed_ensemble")


# ---------------------------------------------------------------- E6: 캘리브레이션
def fit_calibration(preds, y_actual, cap, mults=np.arange(1.0, 1.35, 0.025)):
    """예측 이용률 구간별 곱셈 보정계수를 공식 점수 기준 greedy 탐색."""
    bins = [0, 0.2, 0.4, 0.6, 0.8, 1.01]
    p = preds.copy()
    best_m = []
    for b in range(len(bins) - 1):
        lo, hi = bins[b], bins[b + 1]
        mask = (p / cap >= lo) & (p / cap < hi)
        best = (1.0, -1)
        for m in mults:
            p_try = p.copy()
            p_try[mask] = np.clip(p_try[mask] * m, 0, cap)
            nmae, ficr, _ = group_metric(y_actual.values, p_try.values, cap)
            s = 0.5 * (1 - nmae) + 0.5 * ficr
            if s > best[1]:
                best = (float(m), s)
        p[mask] = np.clip(p[mask] * best[0], 0, cap)
        best_m.append(best[0])
    return best_m, p


def apply_calibration(preds, cap, best_m):
    bins = [0, 0.2, 0.4, 0.6, 0.8, 1.01]
    p = preds.copy()
    for b, m in enumerate(best_m):
        mask = (p / cap >= bins[b]) & (p / cap < bins[b + 1])
        p[mask] = np.clip(p[mask] * m, 0, cap)
    return p


print("\n[E6] 캘리브레이션 전이 검증: 2023에 적합 -> 2024에 적용")
# 1) 2022 학습 -> 2023 예측 (g3는 2023 상반기 -> 하반기로 대체)
preds_2023 = run_pooled(best_params, seeds=SEEDS, weights_2022=1.0, val_start="2023-01-01 01:00:00")
calib = {}
for g in TARGET_COLS:
    cap = CAPACITY_KWH[g]
    y = labels[g].dropna()
    if g == "kpx_group_3":
        # g3는 2022 라벨이 없어 2023을 통째로 예측 불가 -> E5의 2024 상반기로 적합, 하반기로 검증
        p24 = preds_e5[g]
        y24 = y.reindex(p24.index)
        half = "2024-07-01"
        m_fit, _ = fit_calibration(p24[p24.index < half], y24[y24.index < half], cap)
        calib[g] = m_fit
        # 전이 확인 (하반기)
        p_c = apply_calibration(p24[p24.index >= half], cap, m_fit)
        n0 = group_metric(y24[y24.index >= half].values, p24[p24.index >= half].values, cap)
        n1 = group_metric(y24[y24.index >= half].values, p_c.values, cap)
        print(f"  {g} (2024H1적합->H2검증): nMAE {n0[0]:.4f}->{n1[0]:.4f}, FICR {n0[1]:.4f}->{n1[1]:.4f}, 계수={m_fit}")
    else:
        p23 = preds_2023[g][preds_2023[g].index < "2024-01-01"]
        y23 = y.reindex(p23.index).dropna()
        p23 = p23.reindex(y23.index)
        m_fit, _ = fit_calibration(p23, y23, cap)
        calib[g] = m_fit
        print(f"  {g}: 2023 적합 계수={m_fit}")

preds_e6 = {g: apply_calibration(preds_e5[g], CAPACITY_KWH[g], calib[g]) for g in TARGET_COLS}
eval_preds(preds_e6, "E6_calibrated")

with open(f"{ROOT}/output/results/experiments.json", "w") as f:
    json.dump({"experiments": results, "calibration": calib,
               "best_params_tag": best_obj_tag}, f, ensure_ascii=False, indent=2)
print("\nsaved -> output/results/experiments.json")
