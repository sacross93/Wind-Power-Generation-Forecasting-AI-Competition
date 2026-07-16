"""v4 챔피언 주변 LB 배터리.

목적: 로컬 CV가 public LB를 반박당했으므로, 현재 최고 제출인 v4를 고정 기준으로
작은 후처리 변화만 한 번에 하나씩 확인한다.

생성물:
  submission_v4_down1.csv     : floor 위 구간을 1% 낮춤
  submission_v4_down2.csv     : floor 위 구간을 2% 낮춤
  submission_v4_g3down2.csv   : 그룹3만 floor 위 구간을 2% 낮춤
  submission_v4_floorlo.csv   : floor를 .14/.14/.14로 낮춤
  submission_v4_nosmooth_proxy.csv : 이미 smoothing이 적용된 v4라 역변환 불가. 보정 없음 복사 대신 생성하지 않음.

주의: v4 원 예측은 이미 후처리 완료본뿐이라 LGB/TRF/PHYS 성분을 다시 분해할 수 없다.
따라서 이 배터리는 모델 개선이 아니라 LB 방향성 진단용이다.
"""

import pandas as pd

from features import ROOT
from metric import CAPACITY_KWH, TARGET_COLS

F_STD = {"kpx_group_1": 0.18, "kpx_group_2": 0.16, "kpx_group_3": 0.16}
F_LO = {"kpx_group_1": 0.14, "kpx_group_2": 0.14, "kpx_group_3": 0.14}


def shrink_above_floor(base, rates, floors):
    out = base.copy()
    for g in TARGET_COLS:
        cap = CAPACITY_KWH[g]
        floor = floors[g] * cap
        rate = rates.get(g, 0.0)
        p = out[g].astype(float)
        out[g] = floor + (p - floor).clip(lower=0) * (1.0 - rate)
        out[g] = out[g].clip(lower=floor, upper=cap)
    return out


def lower_floor_only(base, floors):
    out = base.copy()
    for g in TARGET_COLS:
        out[g] = out[g].clip(lower=floors[g] * CAPACITY_KWH[g], upper=CAPACITY_KWH[g])
    return out


def save(name, df):
    path = f"{ROOT}/output/submission_{name}.csv"
    df.to_csv(path, index=False, encoding="utf-8-sig")
    cf = {g: round(float((df[g] / CAPACITY_KWH[g]).mean()), 4) for g in TARGET_COLS}
    print(f"{path}  mean_cf={cf}")


def main():
    base = pd.read_csv(f"{ROOT}/output/submission_v4.csv", encoding="utf-8-sig")

    save("v4_down1", shrink_above_floor(base, {g: 0.01 for g in TARGET_COLS}, F_STD))
    save("v4_down2", shrink_above_floor(base, {g: 0.02 for g in TARGET_COLS}, F_STD))
    save("v4_g3down2", shrink_above_floor(base, {"kpx_group_3": 0.02}, F_STD))
    save("v4_floorlo", lower_floor_only(base, F_LO))


if __name__ == "__main__":
    main()
