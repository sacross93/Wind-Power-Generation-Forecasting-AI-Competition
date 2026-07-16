"""10차 제출 후보 — v9 LGB 예측의 LB 지향 후처리 재조정.

근거:
  - foldB에서 FA 포함 LGB 단독: 0.64598
  - TRF 블렌드 최적은 기존 0.20보다 낮은 0.15: 0.64701
  - floor는 기존(.18/.16/.16)이 최적
  - 그룹2 상단 cap 0.92가 FICR 개선: 0.64751

재학습 없이 `make_submission9.py`가 저장한 LGB 테스트 예측과 규정준수 TRF 예측을 재조합한다.
"""

import pandas as pd

from features import ROOT
from metric import CAPACITY_KWH, TARGET_COLS

W_TRF = 0.15
FLOORS = {"kpx_group_1": 0.18, "kpx_group_2": 0.16, "kpx_group_3": 0.16}
CAPS = {"kpx_group_1": 1.00, "kpx_group_2": 0.92, "kpx_group_3": 1.00}


def main():
    lgbp = pd.read_csv(f"{ROOT}/output/results/test_preds_v9_lgb.csv", index_col=0, parse_dates=True)
    nnp = pd.read_csv(f"{ROOT}/output/results/test_preds_nn.csv", index_col=0, parse_dates=True)
    sub = pd.read_csv(f"{ROOT}/sample_submission.csv", encoding="utf-8-sig", parse_dates=["forecast_kst_dtm"])

    for g in TARGET_COLS:
        p = (1.0 - W_TRF) * lgbp[f"lgb_{g}"] + W_TRF * nnp[f"trf_{g}"]
        p = p.rolling(3, center=True, min_periods=1).mean()
        p = p.clip(lower=FLOORS[g] * CAPACITY_KWH[g], upper=CAPS[g] * CAPACITY_KWH[g])
        sub[g] = p.reindex(sub["forecast_kst_dtm"]).values

    assert sub[TARGET_COLS].isna().sum().sum() == 0
    out = f"{ROOT}/output/submission_v10.csv"
    sub.to_csv(out, index=False, encoding="utf-8-sig")

    means = {g: round(float((sub[g] / CAPACITY_KWH[g]).mean()), 3) for g in TARGET_COLS}
    maxes = {g: round(float((sub[g] / CAPACITY_KWH[g]).max()), 3) for g in TARGET_COLS}
    print(f"saved -> {out}")
    print(f"capacity-factor mean: {means}")
    print(f"capacity-factor max: {maxes}")


if __name__ == "__main__":
    main()
