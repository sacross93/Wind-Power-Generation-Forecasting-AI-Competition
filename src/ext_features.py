"""외부 공개예보(ECMWF/ICON, Open-Meteo previous_day2, 규정준수) 피처.

external/ecmwf.csv, external/icon.csv 는 D-2 발령(예측기준 D-1 14:00 이전 공개) → 리키지 없음.
커버리지 2024-01~2026-01 (2022-23 없음 → NaN, LightGBM 네이티브 처리; 2025 test 전기간 존재).
"""
import numpy as np
import pandas as pd

ROOT = "/Users/ascentai/Desktop/code/study/practice2"


def load_external():
    ec = pd.read_csv(f"{ROOT}/external/ecmwf.csv", parse_dates=["kst_dtm"]).set_index("kst_dtm")
    ic = pd.read_csv(f"{ROOT}/external/icon.csv", parse_dates=["kst_dtm"]).set_index("kst_dtm")
    out = pd.DataFrame(index=ec.index.union(ic.index))
    # ECMWF (최고 스킬)
    out["ex_ec_ws100"] = ec["wind_speed_100m"]
    out["ex_ec_ws100_cu"] = ec["wind_speed_100m"] ** 3
    wd = np.deg2rad(ec["wind_direction_100m"])
    out["ex_ec_wd_sin"] = np.sin(wd); out["ex_ec_wd_cos"] = np.cos(wd)
    out["ex_ec_t2m"] = ec["temperature_2m"]
    # ICON (120m ≈ 허브 117m)
    out["ex_ic_ws120"] = ic["wind_speed_120m"]
    out["ex_ic_ws120_cu"] = ic["wind_speed_120m"] ** 3
    out["ex_ic_ws180"] = ic["wind_speed_180m"]
    out["ex_ic_gust"] = ic["wind_gusts_10m"]
    wdi = np.deg2rad(ic["wind_direction_120m"])
    out["ex_ic_wd_sin"] = np.sin(wdi); out["ex_ic_wd_cos"] = np.cos(wdi)
    out["ex_ic_shear_180_120"] = ic["wind_speed_180m"] - ic["wind_speed_120m"]
    # 다중모델 컨센서스/불일치 (예보 불확실성 프록시)
    out["ex_ec_ic_mean"] = (ec["wind_speed_100m"] + ic["wind_speed_120m"]) / 2
    out["ex_ec_ic_disagree"] = (ec["wind_speed_100m"] - ic["wind_speed_120m"]).abs()
    return out


EXT_COLS = ["ex_ec_ws100", "ex_ec_ws100_cu", "ex_ec_wd_sin", "ex_ec_wd_cos", "ex_ec_t2m",
            "ex_ic_ws120", "ex_ic_ws120_cu", "ex_ic_ws180", "ex_ic_gust",
            "ex_ic_wd_sin", "ex_ic_wd_cos", "ex_ic_shear_180_120",
            "ex_ec_ic_mean", "ex_ec_ic_disagree"]
