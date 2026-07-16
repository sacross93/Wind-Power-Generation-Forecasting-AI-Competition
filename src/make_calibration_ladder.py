"""v4 위 보정(calibration) 사다리.

진단 근거 (docs/15):
  - LB 확정: v4(0%) < down1(1%) < down2(2%) < down30(3%). 3%까지 단조 증가 → 최적은 >=3%.
  - 원인: 2025 예보풍이 학습연도보다 ~8-12% 강함(GFS·LDAPS 동시), 특히 겨울/봄(1·2·4월
    +30~58%). 볼록 파워커브에서 예측이 과대 팽창. 실제 출력은 그만큼 못 올라(봄 출력제어
    curtailment/예보 고편향 추정) → 하향 보정이 유효하되 소폭.

세 가지 함수형:
  A. 균일 하향(uniform): floor 위를 전 그룹 rate만큼 축소. down35~down90.  ← 최적점 이분탐색용.
  B. 계절 하향(seasonal): 겨울/봄(12·1·2·3·4월)만 더 축소, 여름/가을은 소폭.  ← 물리적 근거.
  C. 수준의존(level): 예측 상위(고출력)를 더 축소.  ← FICR: 고출력 과대예측이 밴드 이탈 주범.

주의: public LB 최적화의 private 전이 위험 때문에 후보는 소수·물리적 근거 위주로 제한.
"""
import numpy as np
import pandas as pd

from features import ROOT
from metric import CAPACITY_KWH, TARGET_COLS

FLOORS = {"kpx_group_1": 0.18, "kpx_group_2": 0.16, "kpx_group_3": 0.16}


def uniform(base, rate):
    out = base.copy()
    for g in TARGET_COLS:
        fl = FLOORS[g] * CAPACITY_KWH[g]
        p = out[g].astype(float)
        out[g] = (fl + (p - fl).clip(lower=0) * (1 - rate)).clip(fl, CAPACITY_KWH[g])
    return out


def seasonal(base, dtm, rate_cold, rate_warm, cold_months=(12, 1, 2, 3, 4)):
    """겨울/봄은 rate_cold, 그 외는 rate_warm 만큼 하향."""
    out = base.copy()
    month = pd.to_datetime(dtm).dt.month
    is_cold = month.isin(cold_months).to_numpy()
    for g in TARGET_COLS:
        fl = FLOORS[g] * CAPACITY_KWH[g]
        p = out[g].astype(float).to_numpy()
        r = np.where(is_cold, rate_cold, rate_warm)
        out[g] = np.clip(fl + np.clip(p - fl, 0, None) * (1 - r), fl, CAPACITY_KWH[g])
    return out


def level(base, rate_lo, rate_hi, cf_lo=0.35, cf_hi=0.65):
    """수준의존 하향: cf<=cf_lo → rate_lo, cf>=cf_hi → rate_hi, 사이 선형."""
    out = base.copy()
    for g in TARGET_COLS:
        cap = CAPACITY_KWH[g]
        fl = FLOORS[g] * cap
        p = out[g].astype(float).to_numpy()
        cf = p / cap
        frac = np.clip((cf - cf_lo) / (cf_hi - cf_lo), 0, 1)
        r = rate_lo + (rate_hi - rate_lo) * frac
        out[g] = np.clip(fl + np.clip(p - fl, 0, None) * (1 - r), fl, cap)
    return out


# 월별 2025 예보풍 팽창비(2025/학습평균, GFS ws100) — windshift_sim.py에서 계산.
WIND_RATIO = {1: 1.349, 2: 1.335, 3: 1.127, 4: 1.275, 5: 0.971, 6: 1.080,
              7: 0.916, 8: 0.950, 9: 0.997, 10: 0.900, 11: 1.027, 12: 0.911}
# 과대예측 초과분: max(0, ratio-1). Jan/Feb/Apr에 집중, Dec/여름은 0.
WIND_EXCESS = {m: max(0.0, r - 1.0) for m, r in WIND_RATIO.items()}


def mechanism(base, dtm, a, b):
    """rate(month) = a(균일 base, v4 lift 되돌림) + b*excess(month)(계절, 2025 풍속팽창 되돌림)."""
    out = base.copy()
    month = pd.to_datetime(dtm).dt.month
    rate_m = month.map(lambda m: a + b * WIND_EXCESS[m]).to_numpy()
    for g in TARGET_COLS:
        fl = FLOORS[g] * CAPACITY_KWH[g]
        p = out[g].astype(float).to_numpy()
        out[g] = np.clip(fl + np.clip(p - fl, 0, None) * (1 - rate_m), fl, CAPACITY_KWH[g])
    return out


def save(name, df):
    path = f"{ROOT}/output/submission_{name}.csv"
    df.to_csv(path, index=False, encoding="utf-8-sig")
    cf = {g: round(float((df[g] / CAPACITY_KWH[g]).mean()), 4) for g in TARGET_COLS}
    print(f"{name:28s} mean_cf={cf}")


def main():
    base = pd.read_csv(f"{ROOT}/output/submission_v4.csv", encoding="utf-8-sig")
    dtm = base["forecast_kst_dtm"]

    # A. 균일 사다리 (이분탐색용): 이미 있는 down35~60 외 확장
    for pct in [7.0, 8.0, 9.0, 10.0, 12.0]:
        save(f"v4_down{int(pct*10)}", uniform(base, pct / 100))

    # B. 계절 하향 (겨울/봄만 강하게). down30(3%)이 균일 최적이라면, 그 예산을 겨울/봄에 집중.
    save("v4_seasonal_c6w1", seasonal(base, dtm, 0.06, 0.01))
    save("v4_seasonal_c8w2", seasonal(base, dtm, 0.08, 0.02))
    save("v4_seasonal_c10w2", seasonal(base, dtm, 0.10, 0.02))

    # C. 수준의존 (고출력 강하게) — curtailment/포화로 고출력에서 과대예측이 더 크다는 가설.
    #   level_2_6: down50과 거의 같은 예산(g1cf 0.4404 vs 0.4416)이라 '형태'만 다른 정면비교.
    save("v4_level_2_6", level(base, 0.02, 0.06))    # 저2% 고6%, down50과 동예산 (핵심 테스트)
    save("v4_level_2_7", level(base, 0.02, 0.07))    # 저2% 고7%, 조금 더 공격적
    save("v4_level_3_8", level(base, 0.03, 0.08))    # 더 깊게(down60+ 예산)

    # D. 메커니즘 정합 계절보정 (핵심 후보): a=균일base, b=계절강도
    save("v4_mech_a2b10", mechanism(base, dtm, 0.02, 0.10))   # Jan~5.5% Apr~4.8% 여름~2%
    save("v4_mech_a2b15", mechanism(base, dtm, 0.02, 0.15))   # Jan~7.2% Apr~6.1% 여름~2%
    save("v4_mech_a3b15", mechanism(base, dtm, 0.03, 0.15))   # Jan~8.2% Apr~7.1% 여름~3%
    save("v4_mech_a0b15", mechanism(base, dtm, 0.00, 0.15))   # 순수 계절(여름 0%)
    save("v4_mech_a3b20", mechanism(base, dtm, 0.03, 0.20))   # 공격적
    # LB 데이터(uniform peak~4.7%, FICR는 여름 과대하향에서 손실) 반영: 여름 보호 + 겨울 강타
    save("v4_mech_a2b20", mechanism(base, dtm, 0.02, 0.20))   # 여름2% Jan~9% Feb~8.7% Apr~7.5%
    save("v4_mech_a1b20", mechanism(base, dtm, 0.01, 0.20))   # 여름1%(강보호) 겨울 강타
    save("v4_mech_a2b25", mechanism(base, dtm, 0.02, 0.25))   # 여름2% 겨울 최강

    # 참고: 기존 down30 재생성(확인용)
    save("v4_down30_check", uniform(base, 0.03))


if __name__ == "__main__":
    main()
