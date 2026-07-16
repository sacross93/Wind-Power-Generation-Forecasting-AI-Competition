"""v4_down2 주변 하향 보정 배터리.

사용자 LB 피드백:
  - v4 계열 중 `submission_v4_down2.csv`가 현재 최고
  - down1, g3down2 등 나머지는 악화

따라서 v4 완성 제출을 기준으로 전체 하향 강도를 2% 주변에서 미세 조정하고,
추가로 down2에서 특정 그룹만 더 낮춘 후보를 만든다.
"""

import pandas as pd

from features import ROOT
from metric import CAPACITY_KWH, TARGET_COLS

FLOORS = {"kpx_group_1": 0.18, "kpx_group_2": 0.16, "kpx_group_3": 0.16}


def shrink_from_v4(base, rates):
    out = base.copy()
    for g in TARGET_COLS:
        floor = FLOORS[g] * CAPACITY_KWH[g]
        rate = rates[g]
        p = out[g].astype(float)
        out[g] = floor + (p - floor).clip(lower=0) * (1.0 - rate)
        out[g] = out[g].clip(lower=floor, upper=CAPACITY_KWH[g])
    return out


def save(name, df):
    path = f"{ROOT}/output/submission_{name}.csv"
    df.to_csv(path, index=False, encoding="utf-8-sig")
    means = {g: round(float((df[g] / CAPACITY_KWH[g]).mean()), 4) for g in TARGET_COLS}
    print(f"{path} mean_cf={means}")


def main():
    base = pd.read_csv(f"{ROOT}/output/submission_v4.csv", encoding="utf-8-sig")

    variants = {
        # 전체 하향 강도 미세조정
        "v4_down15": {g: 0.015 for g in TARGET_COLS},
        "v4_down25": {g: 0.025 for g in TARGET_COLS},
        "v4_down30": {g: 0.030 for g in TARGET_COLS},
        # down2에서 한 그룹만 더 낮춤
        "v4_down2_g1down1": {
            "kpx_group_1": 0.030,
            "kpx_group_2": 0.020,
            "kpx_group_3": 0.020,
        },
        "v4_down2_g2down1": {
            "kpx_group_1": 0.020,
            "kpx_group_2": 0.030,
            "kpx_group_3": 0.020,
        },
        "v4_down2_g3down1": {
            "kpx_group_1": 0.020,
            "kpx_group_2": 0.020,
            "kpx_group_3": 0.030,
        },
        # g3 단독 down2가 악화였으므로, 반대로 g3는 덜 낮추고 g1/g2만 down2 유지
        "v4_down2_g3down1only": {
            "kpx_group_1": 0.020,
            "kpx_group_2": 0.020,
            "kpx_group_3": 0.010,
        },
    }

    for name, rates in variants.items():
        save(name, shrink_from_v4(base, rates))


if __name__ == "__main__":
    main()
