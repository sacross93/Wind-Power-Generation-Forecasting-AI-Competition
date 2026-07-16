"""대회 공식 평가 산식 구현.

총점(Score) = 0.5 x 평균 예측오차율(1-NMAE) + 0.5 x 정산금획득률(FICR)
- 실제 발전량이 설비용량의 10% 이상인 시간대만 평가
- NMAE: |예측-실제| / 그룹설비용량 의 평균 (그룹별 계산 후 3그룹 평균)
- FICR: 시간별 오차율 <=6% -> 4원/kWh, <=8% -> 3원/kWh, 초과 -> 0원
        획득 정산금 / 이론상 최대 정산금(전부 4원), 실제 발전량 가중
"""

import numpy as np

TARGET_COLS = ["kpx_group_1", "kpx_group_2", "kpx_group_3"]

CAPACITY_KWH = {
    "kpx_group_1": 21600,
    "kpx_group_2": 21600,
    "kpx_group_3": 21000,
}


def group_metric(actual, forecast, capacity):
    """단일 그룹에 대한 (nmae, ficr, n_valid) 계산. NaN 실측은 제외."""
    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)

    valid = (actual >= capacity * 0.10) & ~np.isnan(actual)
    actual = actual[valid]
    forecast = forecast[valid]

    error_rate = np.abs(forecast - actual) / capacity
    nmae = np.mean(error_rate)

    unit_price = np.select(
        [error_rate <= 0.06, error_rate <= 0.08],
        [4.0, 3.0],
        default=0.0,
    )
    ficr = np.sum(actual * unit_price) / np.sum(actual * 4.0)

    return nmae, ficr, int(valid.sum())


def metric(answer_df, pred_df, verbose=False):
    """대회 공식 metric. (total_score, one_minus_nmae, ficr) 반환."""
    group_nmae, group_ficr = [], []

    for col in TARGET_COLS:
        nmae, ficr, n = group_metric(
            answer_df[col].to_numpy(dtype=float),
            pred_df[col].to_numpy(dtype=float),
            CAPACITY_KWH[col],
        )
        group_nmae.append(nmae)
        group_ficr.append(ficr)
        if verbose:
            print(f"  {col}: nMAE={nmae:.4f}  FICR={ficr:.4f}  (평가 대상 {n}시간)")

    one_minus_nmae = 1 - np.mean(group_nmae)
    ficr = np.mean(group_ficr)
    total_score = 0.5 * one_minus_nmae + 0.5 * ficr
    return total_score, one_minus_nmae, ficr
