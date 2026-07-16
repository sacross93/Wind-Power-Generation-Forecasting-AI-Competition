"""3차 제출 3/3 — 블렌드 + 후처리 + 제출 파일 2종 생성 (numpy 전용).

  submission_v3a.csv : LGB만 (g1/g2=base, g3=ext) — 외부피처 효과 분리 측정용
  submission_v3b.csv : + NN 블렌드 (LGB 0.8, MLP 0.05, TRF 0.15) — 풀 조합
후처리: 3h 중심 이동평균 -> floor(g1 0.18c, g2/g3 0.16c) -> [floor, 용량] 클리핑
"""

import numpy as np
import pandas as pd

from features import ROOT
from metric import CAPACITY_KWH, TARGET_COLS

W = {"lgb": 0.8, "mlp": 0.05, "trf": 0.15}
FLOORS = {"kpx_group_1": 0.18, "kpx_group_2": 0.16, "kpx_group_3": 0.16}

lgbp = pd.read_csv(f"{ROOT}/output/results/test_preds_lgb.csv", index_col=0, parse_dates=True)
nnp = pd.read_csv(f"{ROOT}/output/results/test_preds_nn.csv", index_col=0, parse_dates=True)
sub = pd.read_csv(f"{ROOT}/sample_submission.csv", encoding="utf-8-sig", parse_dates=["forecast_kst_dtm"])
sample = sub.copy()


def postprocess(p, g):
    p = p.rolling(3, center=True, min_periods=1).mean()
    return p.clip(lower=FLOORS[g] * CAPACITY_KWH[g], upper=CAPACITY_KWH[g])


def lgb_col(g):
    return lgbp[("ext_" if g == "kpx_group_3" else "base_") + g]


for name, use_nn in [("v3a", False), ("v3b", True)]:
    out = sub.copy()
    for g in TARGET_COLS:
        p = lgb_col(g)
        if use_nn:
            p = W["lgb"] * p + W["mlp"] * nnp[f"mlp_{g}"] + W["trf"] * nnp[f"trf_{g}"]
        p = postprocess(p, g)
        out[g] = p.reindex(out["forecast_kst_dtm"]).values
    assert out[TARGET_COLS].isna().sum().sum() == 0
    assert (out["forecast_id"] == sample["forecast_id"]).all()
    out.to_csv(f"{ROOT}/output/submission_{name}.csv", index=False, encoding="utf-8-sig")
    cfm = {g: round(float((out[g] / CAPACITY_KWH[g]).mean()), 3) for g in TARGET_COLS}
    print(f"submission_{name}.csv 저장 (평균 이용률 {cfm})", flush=True)
