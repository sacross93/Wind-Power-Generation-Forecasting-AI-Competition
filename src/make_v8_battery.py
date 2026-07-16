"""v8 실험 배터리 — 하루 5회 제출로 각 요소의 LB 순효과 분리 측정.

원칙(docs/12): 한 번에 한 변수만. v8 기준으로 요소 하나씩 변경.
재학습 없이 저장된 예측(test_preds_v8_lgb.csv=제공데이터 LGB, test_preds_nn.csv=TRF)만 후처리.

  submission_v8         : 제공만+비클리닝, LGB0.8+TRF0.2, floor(.18/.16/.16), smooth3  [기준]
  submission_v8_lgbonly : TRF 제거 (LGB 100%)                    -> TRF의 LB 순효과
  submission_v8_nosmooth: 3h 스무딩 제거                          -> 스무딩의 LB 순효과
  submission_v8_floorlo : floor(.14/.14/.14)                     -> 낮은 floor
  submission_v8_floorhi : floor(.20/.18/.18)                     -> 높은 floor
"""

import numpy as np
import pandas as pd

from features import ROOT
from metric import CAPACITY_KWH, TARGET_COLS

lgb = pd.read_csv(f"{ROOT}/output/results/test_preds_v8_lgb.csv", index_col=0, parse_dates=True)
nn = pd.read_csv(f"{ROOT}/output/results/test_preds_nn.csv", index_col=0, parse_dates=True)
sample = pd.read_csv(f"{ROOT}/sample_submission.csv", encoding="utf-8-sig", parse_dates=["forecast_kst_dtm"])


def build(w_trf, floors, smooth):
    sub = sample.copy()
    for g in TARGET_COLS:
        p = (1 - w_trf) * lgb[f"lgb_{g}"] + w_trf * nn[f"trf_{g}"]
        if smooth:
            p = p.rolling(3, center=True, min_periods=1).mean()
        p = p.clip(lower=floors[g] * CAPACITY_KWH[g], upper=CAPACITY_KWH[g])
        sub[g] = p.reindex(sub["forecast_kst_dtm"]).values
    assert sub[TARGET_COLS].isna().sum().sum() == 0
    return sub


F_STD = {"kpx_group_1": 0.18, "kpx_group_2": 0.16, "kpx_group_3": 0.16}
F_LO = {"kpx_group_1": 0.14, "kpx_group_2": 0.14, "kpx_group_3": 0.14}
F_HI = {"kpx_group_1": 0.20, "kpx_group_2": 0.18, "kpx_group_3": 0.18}

variants = {
    "v8": (0.20, F_STD, True),
    "v8_lgbonly": (0.00, F_STD, True),
    "v8_nosmooth": (0.20, F_STD, False),
    "v8_floorlo": (0.20, F_LO, True),
    "v8_floorhi": (0.20, F_HI, True),
}
for name, (wt, fl, sm) in variants.items():
    sub = build(wt, fl, sm)
    sub.to_csv(f"{ROOT}/output/submission_{name}.csv", index=False, encoding="utf-8-sig")
    cf = {g: round(float((sub[g] / CAPACITY_KWH[g]).mean()), 3) for g in TARGET_COLS}
    print(f"submission_{name}.csv  이용률평균 {cf}")
