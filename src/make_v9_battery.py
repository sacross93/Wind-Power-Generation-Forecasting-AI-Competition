"""v9 규정준수 배터리 — 하루 5회 LB 제출로 후처리 요소 분리 측정.

기준 v9: 0.8*LGB(규정준수) + 0.2*TRF(규정준수), floor(.18/.16/.16), smooth3, 상단=용량.
워크플로 발견(docs/13, metric 관점): g2 상단 ceiling — g2 평가대상 실측 q99=0.969c라
pred>0.92c는 4원 밴드를 도달불가 영역에 낭비. g2만 상단 캡. 캡값은 LB로 결정(0.90 vs 0.92).

  v9            : 기준 (재현/확인)
  v9_g2cap92    : g2 상단 0.92c        -> g2 ceiling 효과
  v9_g2cap90    : g2 상단 0.90c        -> 캡값 A/B
  v9_floorlo    : floor(.14/.14/.14)   -> floor 방향(LB 직접 튜닝)
  v9_lgbonly    : TRF 제거             -> TRF의 LB 순효과
"""

import numpy as np
import pandas as pd

from features import ROOT
from metric import CAPACITY_KWH, TARGET_COLS

lgb = pd.read_csv(f"{ROOT}/output/results/test_preds_v9_lgb.csv", index_col=0, parse_dates=True)
nn = pd.read_csv(f"{ROOT}/output/results/test_preds_nn.csv", index_col=0, parse_dates=True)
sample = pd.read_csv(f"{ROOT}/sample_submission.csv", encoding="utf-8-sig", parse_dates=["forecast_kst_dtm"])


def build(w_trf, floors, ceils, smooth):
    sub = sample.copy()
    for g in TARGET_COLS:
        p = (1 - w_trf) * lgb[f"lgb_{g}"] + w_trf * nn[f"trf_{g}"]
        if smooth:
            p = p.rolling(3, center=True, min_periods=1).mean()
        p = p.clip(lower=floors[g] * CAPACITY_KWH[g], upper=ceils[g] * CAPACITY_KWH[g])
        sub[g] = p.reindex(sub["forecast_kst_dtm"]).values
    assert sub[TARGET_COLS].isna().sum().sum() == 0
    return sub


F_STD = {"kpx_group_1": 0.18, "kpx_group_2": 0.16, "kpx_group_3": 0.16}
F_LO = {"kpx_group_1": 0.14, "kpx_group_2": 0.14, "kpx_group_3": 0.14}
C_NONE = {g: 1.00 for g in TARGET_COLS}
C_G2_92 = {"kpx_group_1": 1.00, "kpx_group_2": 0.92, "kpx_group_3": 1.00}
C_G2_90 = {"kpx_group_1": 1.00, "kpx_group_2": 0.90, "kpx_group_3": 1.00}

variants = {
    "v9": (0.20, F_STD, C_NONE, True),
    "v9_g2cap92": (0.20, F_STD, C_G2_92, True),
    "v9_g2cap90": (0.20, F_STD, C_G2_90, True),
    "v9_floorlo": (0.20, F_LO, C_NONE, True),
    "v9_lgbonly": (0.00, F_STD, C_NONE, True),
}
for name, (wt, fl, cl, sm) in variants.items():
    sub = build(wt, fl, cl, sm)
    sub.to_csv(f"{ROOT}/output/submission_{name}.csv", index=False, encoding="utf-8-sig")
    cf = {g: round(float((sub[g] / CAPACITY_KWH[g]).mean()), 3) for g in TARGET_COLS}
    print(f"submission_{name}.csv  이용률평균 {cf}")
