"""최종 모델 학습/검증 + 최종 레시피 확정.

실험(E1~E8, docs/04)의 결론으로 확정한 레시피:
  - 피처: build_final_features (80개 — 격자별 풍속, 물리 파생, 이웃시간, 시간)
  - 모델: 그룹 통합 LightGBM (타깃 = 이용률 cf, group_id categorical)
  - objective: quantile alpha=0.8
      * MAE(중앙값) 학습의 고출력 수축 편향(docs/03 P1)을 분위수 상향으로 해소
      * alpha는 2024 홀드아웃과 "2022학습->2023검증" 양쪽에서 0.8이 최적 (연도 강건성 확인)
  - recency 가중: 2022년 샘플 0.5 (H3: 최신성 > 데이터 양)
  - 5시드 앙상블 (42, 7, 2026, 555, 91)
  - 후처리: [0, 설비용량] 클리핑만
      * 구간/전역 캘리브레이션은 E6/E8 전이 검증 실패로 기각
        (quantile이 이미 상향 보정을 내재화 — 외부 배율은 과보정)

이 스크립트는 2022~2023 학습 -> 2024 홀드아웃으로 최종 기대 성능을 산출하고
레시피를 output/results/final_recipe.json 에 저장한다.
제출 파일 생성은 make_submission.py 가 이 레시피를 읽어 수행.
"""

import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from features import ROOT, build_final_features, load_labels
from metric import CAPACITY_KWH, TARGET_COLS, group_metric

VAL_START = "2024-01-01 01:00:00"
SEEDS = (42, 7, 2026, 555, 91)
W2022 = 0.5
PARAMS = dict(objective="quantile", alpha=0.8, n_estimators=800, learning_rate=0.05,
              num_leaves=63, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
              min_child_samples=40, verbose=-1)

print("피처 생성 중...")
X_all = build_final_features("train")
labels = load_labels()

rows = []
for gi, g in enumerate(TARGET_COLS):
    y = labels[g].dropna()
    idx = X_all.index.intersection(y.index)
    Xg = X_all.loc[idx].copy()
    Xg["group_id"] = gi
    rows.append((Xg, y.loc[idx] / CAPACITY_KWH[g],
                 pd.Series(np.where(idx < "2023-01-01", W2022, 1.0), index=idx),
                 pd.Series(gi, index=idx), pd.Series(idx, index=idx)))
Xp, yp, wp, gp, tp = (pd.concat(x) for x in zip(*rows))
tr = tp < VAL_START
va = ~tr

print("2022-23 학습 -> 2024 홀드아웃 (5시드)...")
models = [lgb.LGBMRegressor(**PARAMS, random_state=sd)
          .fit(Xp[tr], yp[tr], sample_weight=wp[tr], categorical_feature=["group_id"])
          for sd in SEEDS]
pv = np.mean([m.predict(Xp[va]) for m in models], axis=0)

print("\n=== 최종 모델 2024 홀드아웃 공식 평가 ===")
nmaes, ficrs, det = [], [], {}
for gi, g in enumerate(TARGET_COLS):
    mk = (gp[va] == gi).values
    p = pd.Series(np.clip(pv[mk] * CAPACITY_KWH[g], 0, CAPACITY_KWH[g]), index=tp[va][mk])
    y = labels[g].dropna().reindex(p.index).dropna()
    nmae, ficr, n = group_metric(y.values, p.reindex(y.index).values, CAPACITY_KWH[g])
    nmaes.append(nmae); ficrs.append(ficr)
    det[g] = {"nmae": round(float(nmae), 4), "ficr": round(float(ficr), 4), "n_eval": n}
    print(f"  {g}: nMAE={nmae:.4f}  FICR={ficr:.4f}  (평가 대상 {n}시간)")

score = 0.5 * (1 - np.mean(nmaes)) + 0.5 * np.mean(ficrs)
print(f"총점 = 0.5x{1-np.mean(nmaes):.4f} + 0.5x{np.mean(ficrs):.4f} = {score:.4f}")

# 피처 중요도 (참고용)
imp = pd.Series(np.mean([m.feature_importances_ for m in models], axis=0),
                index=Xp.columns).sort_values(ascending=False)
imp.to_csv(f"{ROOT}/output/results/final_feature_importance.csv")
print("\n피처 중요도 상위 12:")
print(imp.head(12).round(0).to_string())

recipe = {
    "params": PARAMS,
    "seeds": list(SEEDS),
    "w2022": W2022,
    "postprocess": "clip [0, capacity] only (calibration rejected: E6/E8 transfer failure)",
    "holdout_2024": {"score": round(float(score), 4),
                     "one_minus_nmae": round(float(1 - np.mean(nmaes)), 4),
                     "ficr": round(float(np.mean(ficrs)), 4),
                     "by_group": det},
}
with open(f"{ROOT}/output/results/final_recipe.json", "w") as f:
    json.dump(recipe, f, ensure_ascii=False, indent=2)
print("\nsaved -> output/results/final_recipe.json")
