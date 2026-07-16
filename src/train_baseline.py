"""베이스라인 모델 학습/검증.

설계 원칙 (docs/02 참고):
  - 의도적으로 단순하게: 격자 평균 피처 + 그룹별 독립 LightGBM + MAE objective
  - 검증: 시간순 분할 — 2022~2023 학습, 2024 검증 (EDA 인사이트: 연도 드리프트 존재)
  - 평가: 대회 공식 산식 (metric.py)
  - 산출물: 검증 예측(오차 분석용), 피처 중요도, 성능 json
"""

import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from features import ROOT, build_base_features, load_labels
from metric import CAPACITY_KWH, TARGET_COLS, group_metric, metric

VAL_START = "2024-01-01 01:00:00"

print("피처 생성 중...")
X_all = build_base_features("train")
labels = load_labels()

params = dict(
    objective="l1",           # MAE — NMAE와 정렬
    n_estimators=600,
    learning_rate=0.05,
    num_leaves=63,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    random_state=42,
    verbose=-1,
)

val_pred = {}
val_actual = {}
importances = {}

for g in TARGET_COLS:
    y = labels[g].dropna()
    idx = X_all.index.intersection(y.index)
    X, yg = X_all.loc[idx], y.loc[idx]

    tr = idx < VAL_START
    va = ~tr
    model = lgb.LGBMRegressor(**params)
    model.fit(X[tr], yg[tr])

    pred = np.clip(model.predict(X[va]), 0, CAPACITY_KWH[g])
    val_pred[g] = pd.Series(pred, index=idx[va])
    val_actual[g] = yg[va]
    importances[g] = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
    print(f"{g}: train {tr.sum()}행 / val {va.sum()}행")

# ---- 공식 평가 (2024 검증)
val_df = pd.DataFrame(val_actual)
pred_df = pd.DataFrame(val_pred).reindex(val_df.index)

print("\n=== 2024 홀드아웃 공식 평가 ===")
score, one_minus_nmae, ficr = metric(val_df, pred_df, verbose=True)
print(f"총점 = 0.5x(1-NMAE) + 0.5xFICR = 0.5x{one_minus_nmae:.4f} + 0.5x{ficr:.4f} = {score:.4f}")

# 그룹별 상세
detail = {}
for g in TARGET_COLS:
    nmae, fic, n = group_metric(val_df[g], pred_df[g], CAPACITY_KWH[g])
    detail[g] = {"nmae": round(float(nmae), 4), "ficr": round(float(fic), 4), "n_eval": n}

with open(f"{ROOT}/output/results/baseline_metrics.json", "w") as f:
    json.dump({"score": round(score, 4), "one_minus_nmae": round(one_minus_nmae, 4),
               "ficr": round(ficr, 4), "by_group": detail,
               "n_features": X_all.shape[1]}, f, ensure_ascii=False, indent=2)

# 오차 분석용 저장
out = val_df.copy()
for g in TARGET_COLS:
    out[f"{g}_pred"] = pred_df[g]
out.to_csv(f"{ROOT}/output/results/baseline_val_predictions.csv")

imp_df = pd.DataFrame(importances)
imp_df.to_csv(f"{ROOT}/output/results/baseline_feature_importance.csv")
print("\n피처 중요도 상위 10 (그룹1):")
print(importances["kpx_group_1"].head(10).to_string())
print("\nsaved -> output/results/baseline_*.{json,csv}")
