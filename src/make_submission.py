"""최종 제출 파일 생성.

final_recipe.json(train_final.py 산출)의 레시피로:
  1) 2022~2024 전체 학습 데이터로 통합 모델 5시드 재학습
  2) 2025 테스트 기간 예측
  3) [0, 설비용량] 클리핑 (캘리브레이션은 전이 실패로 기각 — docs/04)
  4) sample_submission 양식으로 저장
"""

import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from features import ROOT, build_final_features, load_labels
from metric import CAPACITY_KWH, TARGET_COLS

with open(f"{ROOT}/output/results/final_recipe.json") as f:
    recipe = json.load(f)

PARAMS = recipe["params"]
SEEDS = recipe["seeds"]
W2022 = recipe["w2022"]

print("피처 생성 중 (train/test)...")
X_train = build_final_features("train")
X_test = build_final_features("test")
labels = load_labels()

# 통합 학습 데이터 (전체 기간)
rows_X, rows_y, rows_w = [], [], []
for gi, g in enumerate(TARGET_COLS):
    y = labels[g].dropna()
    idx = X_train.index.intersection(y.index)
    Xg = X_train.loc[idx].copy()
    Xg["group_id"] = gi
    rows_X.append(Xg)
    rows_y.append(y.loc[idx] / CAPACITY_KWH[g])
    rows_w.append(pd.Series(np.where(idx < "2023-01-01", W2022, 1.0), index=idx))
Xp, yp, wp = pd.concat(rows_X), pd.concat(rows_y), pd.concat(rows_w)
print(f"학습 행수: {len(Xp)}, 피처 수: {Xp.shape[1]}")

# 테스트 예측 (그룹별로 group_id만 바꿔 3회 예측)
sub = pd.read_csv(f"{ROOT}/sample_submission.csv", encoding="utf-8-sig", parse_dates=["forecast_kst_dtm"])
pred_out = {}
models = []
print("5시드 학습 중...")
for sd in SEEDS:
    m = lgb.LGBMRegressor(**PARAMS, random_state=sd)
    m.fit(Xp, yp, sample_weight=wp, categorical_feature=["group_id"])
    models.append(m)

for gi, g in enumerate(TARGET_COLS):
    Xt = X_test.copy()
    Xt["group_id"] = gi
    Xt = Xt[Xp.columns]
    pv = np.mean([m.predict(Xt) for m in models], axis=0)
    pred_out[g] = pd.Series(np.clip(pv * CAPACITY_KWH[g], 0, CAPACITY_KWH[g]), index=X_test.index)

for g in TARGET_COLS:
    sub[g] = pred_out[g].reindex(sub["forecast_kst_dtm"]).values

assert sub[TARGET_COLS].isna().sum().sum() == 0, "결측 예측 존재!"
assert (sub[TARGET_COLS] >= 0).all().all()
for g in TARGET_COLS:
    assert (sub[g] <= CAPACITY_KWH[g]).all()

sub.to_csv(f"{ROOT}/output/submission.csv", index=False, encoding="utf-8-sig")
print(f"\n제출 파일 저장 -> output/submission.csv ({len(sub)}행)")
print("\n예측 요약 (이용률):")
for g in TARGET_COLS:
    cf = sub[g] / CAPACITY_KWH[g]
    print(f"  {g}: 평균 {cf.mean():.3f}, 최대 {cf.max():.3f}, 월별 평균 "
          + str({m: round(v, 2) for m, v in cf.groupby(sub['forecast_kst_dtm'].dt.month).mean().items()}))
