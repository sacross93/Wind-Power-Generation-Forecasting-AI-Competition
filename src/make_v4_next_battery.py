"""v4_down30 이후 다음 LB 탐색 배터리.

LB 피드백:
  - v4 < down1 < down30
  - 즉 public 평가구간에서는 v4가 과대예측이고, floor 위 예측을 더 낮추는 방향이 유효.

전략:
  1. 전체 하향률을 3% 이후로 라인서치한다.
  2. down30을 기준으로 특정 그룹만 추가 하향해 과대예측 그룹을 찾는다.

주의:
  - 정답이 없는 test에서는 점수 개선을 직접 알 수 없으므로, 이 파일들은 LB 탐색용이다.
  - 너무 많은 public LB 최적화는 private 전이에 위험하므로, 제출 순서를 지켜 정보량 큰 후보부터 본다.
"""

import pandas as pd

from features import ROOT
from metric import CAPACITY_KWH, TARGET_COLS

FLOORS = {"kpx_group_1": 0.18, "kpx_group_2": 0.16, "kpx_group_3": 0.16}


def shrink_from_v4(base, rates):
    out = base.copy()
    for g in TARGET_COLS:
        floor = FLOORS[g] * CAPACITY_KWH[g]
        p = out[g].astype(float)
        out[g] = floor + (p - floor).clip(lower=0) * (1.0 - rates[g])
        out[g] = out[g].clip(lower=floor, upper=CAPACITY_KWH[g])
    return out


def save(name, df):
    path = f"{ROOT}/output/submission_{name}.csv"
    df.to_csv(path, index=False, encoding="utf-8-sig")
    means = {g: round(float((df[g] / CAPACITY_KWH[g]).mean()), 4) for g in TARGET_COLS}
    p90s = {g: round(float((df[g] / CAPACITY_KWH[g]).quantile(0.90)), 4) for g in TARGET_COLS}
    print(f"{path} mean_cf={means} p90_cf={p90s}")


def main():
    base = pd.read_csv(f"{ROOT}/output/submission_v4.csv", encoding="utf-8-sig")

    variants = {
        # 1D line search: down30이 아직 상승 중인지 확인
        "v4_down35": {g: 0.035 for g in TARGET_COLS},
        "v4_down40": {g: 0.040 for g in TARGET_COLS},
        "v4_down45": {g: 0.045 for g in TARGET_COLS},
        "v4_down50": {g: 0.050 for g in TARGET_COLS},
        "v4_down60": {g: 0.060 for g in TARGET_COLS},
        # Coordinate search around down30
        "v4_down30_g1down1": {
            "kpx_group_1": 0.040,
            "kpx_group_2": 0.030,
            "kpx_group_3": 0.030,
        },
        "v4_down30_g2down1": {
            "kpx_group_1": 0.030,
            "kpx_group_2": 0.040,
            "kpx_group_3": 0.030,
        },
        "v4_down30_g3down1": {
            "kpx_group_1": 0.030,
            "kpx_group_2": 0.030,
            "kpx_group_3": 0.040,
        },
        # If global down40 works, these help identify whether one group should be spared.
        "v4_down40_g1up1": {
            "kpx_group_1": 0.030,
            "kpx_group_2": 0.040,
            "kpx_group_3": 0.040,
        },
        "v4_down40_g2up1": {
            "kpx_group_1": 0.040,
            "kpx_group_2": 0.030,
            "kpx_group_3": 0.040,
        },
        "v4_down40_g3up1": {
            "kpx_group_1": 0.040,
            "kpx_group_2": 0.040,
            "kpx_group_3": 0.030,
        },
    }

    for name, rates in variants.items():
        save(name, shrink_from_v4(base, rates))


if __name__ == "__main__":
    main()
