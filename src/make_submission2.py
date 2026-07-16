"""2라운드 최종 제출 파일 생성 (output/submission_v2.csv).

레시피 (exp_round2 시리즈의 이중 폴드 검증으로 확정, docs/06):
  - 피처: v2 (121) + 풍속x풍향 상호작용 (127) + group_id
  - 모델: 통합 LightGBM quantile, α 블렌드 {0.7, 0.8, 0.9} x 5시드
          (+ HistGB 블렌드는 exp_round2e 결과 best_base가 blend_*일 때만)
  - 가중: 2022년 0.5 (recency)
  - 후처리: 3h 중심 이동평균 -> 그룹별 floor(x용량) -> [floor, 용량] 클리핑
"""

import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from features import ROOT, build_features_v2, load_labels
from metric import CAPACITY_KWH, TARGET_COLS

SEEDS = (42, 7, 2026, 555, 91)
HGB_SEEDS = (42, 7, 2026)
ALPHAS = [0.7, 0.8, 0.9]
LGB_P = dict(objective="quantile", n_estimators=800, learning_rate=0.05, num_leaves=63,
             subsample=0.8, subsample_freq=1, colsample_bytree=0.7, min_child_samples=40, verbose=-1)

with open(f"{ROOT}/output/results/experiments_round2e.json") as f:
    r2e = json.load(f)
FLOORS = r2e["best_floors"]
BASE_TAG = r2e["best_base"]
W_LGB = float(BASE_TAG.replace("blend_lgb", "")) if BASE_TAG.startswith("blend") else 1.0
print(f"구성: base={BASE_TAG} (LGBM 가중 {W_LGB}), floors={FLOORS}")


def add_interactions(X):
    inter = {}
    for ws, sn, cs in [("ld_ws50max", "ld_wd_sin", "ld_wd_cos"), ("ld_ws117", "ld_wd_sin", "ld_wd_cos"),
                       ("gf_ws850", "gf_wd850_sin", "gf_wd850_cos")]:
        inter[f"{ws}_x_sin"] = X[ws] * X[sn]
        inter[f"{ws}_x_cos"] = X[ws] * X[cs]
    return pd.concat([X, pd.DataFrame(inter)], axis=1)


print("피처 생성 (train/test)...")
X_train = add_interactions(build_features_v2("train"))
X_test = add_interactions(build_features_v2("test"))
labels = load_labels()

rows_X, rows_y, rows_w = [], [], []
for gi, g in enumerate(TARGET_COLS):
    y = labels[g].dropna()
    idx = X_train.index.intersection(y.index)
    Xg = X_train.loc[idx].copy()
    Xg["group_id"] = gi
    rows_X.append(Xg)
    rows_y.append(y.loc[idx] / CAPACITY_KWH[g])
    rows_w.append(pd.Series(np.where(idx < "2023-01-01", 0.5, 1.0), index=idx))
Xp, yp, wp = pd.concat(rows_X), pd.concat(rows_y), pd.concat(rows_w)
print(f"학습 행수 {len(Xp)}, 피처 수 {Xp.shape[1]}")

# 테스트 예측: 그룹별 group_id 부여 후 α x 시드 평균
sub = pd.read_csv(f"{ROOT}/sample_submission.csv", encoding="utf-8-sig", parse_dates=["forecast_kst_dtm"])
pred_out = {}
for gi, g in enumerate(TARGET_COLS):
    Xt = X_test.copy()
    Xt["group_id"] = gi
    Xt = Xt[Xp.columns]
    acc = np.zeros(len(Xt))
    for a in ALPHAS:
        pv_l = np.mean([lgb.LGBMRegressor(**LGB_P, alpha=a, random_state=sd)
                        .fit(Xp, yp, sample_weight=wp, categorical_feature=["group_id"])
                        .predict(Xt) for sd in SEEDS], axis=0)
        if W_LGB < 1.0:
            pv_h = np.mean([HistGradientBoostingRegressor(
                loss="quantile", quantile=a, max_iter=500, learning_rate=0.06,
                max_leaf_nodes=63, min_samples_leaf=40, l2_regularization=1.0,
                categorical_features=[Xp.columns.get_loc("group_id")], random_state=sd)
                .fit(Xp, yp, sample_weight=wp).predict(Xt) for sd in HGB_SEEDS], axis=0)
            pv = W_LGB * pv_l + (1 - W_LGB) * pv_h
        else:
            pv = pv_l
        acc += pv
    p = pd.Series(np.clip(acc / len(ALPHAS) * CAPACITY_KWH[g], 0, CAPACITY_KWH[g]), index=X_test.index)
    # 후처리: 3h 스무딩 -> floor -> 클리핑
    p = p.rolling(3, center=True, min_periods=1).mean()
    p = p.clip(lower=FLOORS[g] * CAPACITY_KWH[g], upper=CAPACITY_KWH[g])
    pred_out[g] = p
    print(f"  {g} 완료 (평균 이용률 {float((p/CAPACITY_KWH[g]).mean()):.3f})")

for g in TARGET_COLS:
    sub[g] = pred_out[g].reindex(sub["forecast_kst_dtm"]).values

assert sub[TARGET_COLS].isna().sum().sum() == 0
for g in TARGET_COLS:
    assert (sub[g] >= FLOORS[g] * CAPACITY_KWH[g] - 1e-6).all() and (sub[g] <= CAPACITY_KWH[g]).all()

sub.to_csv(f"{ROOT}/output/submission_v2.csv", index=False, encoding="utf-8-sig")
print(f"\n저장 -> output/submission_v2.csv ({len(sub)}행)")
