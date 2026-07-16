"""피처 엔지니어링 공통 모듈.

EDA(docs/01) 인사이트를 코드로 옮긴 것:
  ⑥ 파워커브 비선형    -> 풍속 2/3제곱 파생
  ⑦ 풍향 효과          -> 풍향 sin/cos
  ⑧ GFS 850hPa 우수    -> 상층풍 피처
  ⑨ 최근접≠최고 격자   -> (final) 격자별 풍속 개별 피처
  ⑩ LDAPS+GFS 상호보완 -> 두 소스 모두

레벨:
  build_base_features()  : 베이스라인용 — 격자 평균 요약 + 시간 피처 (의도적으로 단순)
  build_final_features() : 최종 모델용 — 격자별 풍속, 물리 파생, 시간 상호작용, 이웃시간 피처
"""

import numpy as np
import pandas as pd

ROOT = "/Users/ascentai/Desktop/code/study/practice2"


def _wind_cols_ldaps(df):
    out = pd.DataFrame(index=df.index)
    out["ld_ws10"] = np.hypot(df["heightAboveGround_10_10u"], df["heightAboveGround_10_10v"])
    u50 = (df["heightAboveGround_50_50MUmax"] + df["heightAboveGround_50_50MUmin"]) / 2
    v50 = (df["heightAboveGround_50_50MVmax"] + df["heightAboveGround_50_50MVmin"]) / 2
    out["ld_ws50"] = np.hypot(u50, v50)
    # 50m 최대 풍속 상한: U/V 성분 각각의 max/min 4조합 중 최대 벡터 크기.
    # (기존 hypot(Umax,Vmax)는 서로 다른 순간의 성분 극값을 합쳐 물리적 풍속이 아니었음 — docs/12)
    out["ld_ws50max"] = np.maximum.reduce([
        np.hypot(df["heightAboveGround_50_50MUmax"], df["heightAboveGround_50_50MVmax"]),
        np.hypot(df["heightAboveGround_50_50MUmax"], df["heightAboveGround_50_50MVmin"]),
        np.hypot(df["heightAboveGround_50_50MUmin"], df["heightAboveGround_50_50MVmax"]),
        np.hypot(df["heightAboveGround_50_50MUmin"], df["heightAboveGround_50_50MVmin"]),
    ])
    out["ld_u50"] = u50
    out["ld_v50"] = v50
    # 풍향 (바람이 불어오는 방향, 기상 관례)
    wd = (np.rad2deg(np.arctan2(-u50, -v50)) + 360) % 360
    out["ld_wd_sin"] = np.sin(np.deg2rad(wd))
    out["ld_wd_cos"] = np.cos(np.deg2rad(wd))
    out["ld_blws"] = np.hypot(df["heightAboveGround_5_XBLWS"], df["heightAboveGround_5_YBLWS"])
    return out


def _wind_cols_gfs(df):
    out = pd.DataFrame(index=df.index)
    out["gf_ws10"] = np.hypot(df["heightAboveGround_10_10u"], df["heightAboveGround_10_10v"])
    out["gf_ws80"] = np.hypot(df["heightAboveGround_80_u"], df["heightAboveGround_80_v"])
    out["gf_ws100"] = np.hypot(df["heightAboveGround_100_100u"], df["heightAboveGround_100_100v"])
    out["gf_ws850"] = np.hypot(df["isobaricInhPa_850_u"], df["isobaricInhPa_850_v"])
    out["gf_ws700"] = np.hypot(df["isobaricInhPa_700_u"], df["isobaricInhPa_700_v"])
    out["gf_gust"] = df["surface_0_gust"]
    u, v = df["heightAboveGround_100_100u"], df["heightAboveGround_100_100v"]
    wd = (np.rad2deg(np.arctan2(-u, -v)) + 360) % 360
    out["gf_wd_sin"] = np.sin(np.deg2rad(wd))
    out["gf_wd_cos"] = np.cos(np.deg2rad(wd))
    u8, v8 = df["isobaricInhPa_850_u"], df["isobaricInhPa_850_v"]
    wd8 = (np.rad2deg(np.arctan2(-u8, -v8)) + 360) % 360
    out["gf_wd850_sin"] = np.sin(np.deg2rad(wd8))
    out["gf_wd850_cos"] = np.cos(np.deg2rad(wd8))
    return out


def load_raw(split):
    """split: 'train' or 'test'"""
    ldaps = pd.read_csv(f"{ROOT}/{split}/ldaps_{split}.csv", encoding="utf-8-sig", parse_dates=["forecast_kst_dtm"])
    gfs = pd.read_csv(f"{ROOT}/{split}/gfs_{split}.csv", encoding="utf-8-sig", parse_dates=["forecast_kst_dtm"])
    return ldaps, gfs


def add_time_features(X):
    idx = X.index
    X["hour"] = idx.hour
    X["month"] = idx.month
    doy = idx.dayofyear
    X["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    X["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    X["hour_sin"] = np.sin(2 * np.pi * idx.hour / 24)
    X["hour_cos"] = np.cos(2 * np.pi * idx.hour / 24)
    return X


def build_base_features(split):
    """베이스라인: 격자 평균 요약 + 최소한의 기상/시간 피처."""
    ldaps, gfs = load_raw(split)

    ld = pd.concat([ldaps[["forecast_kst_dtm"]], _wind_cols_ldaps(ldaps),
                    ldaps[["heightAboveGround_2_t", "surface_0_sp", "etc_0_blh"]]], axis=1)
    ld_mean = ld.groupby("forecast_kst_dtm").mean()
    ld_mean.columns = [c if c.startswith("ld_") else f"ld_{c}" for c in ld_mean.columns]

    gf = pd.concat([gfs[["forecast_kst_dtm"]], _wind_cols_gfs(gfs),
                    gfs[["heightAboveGround_2_2t", "surface_0_prate"]]], axis=1)
    gf_mean = gf.groupby("forecast_kst_dtm").mean()
    gf_mean.columns = [c if c.startswith("gf_") else f"gf_{c}" for c in gf_mean.columns]

    X = ld_mean.join(gf_mean, how="outer")
    X = add_time_features(X)
    return X


def build_final_features(split, top_ld_grids=(13, 12, 7, 8, 16, 6), top_gf_grids=(1, 5, 2, 4)):
    """최종 모델용 피처.

    베이스라인 대비 추가 (docs/03 문제 분석에 근거):
      - 격자별 풍속 개별 피처 (인사이트 ⑨): LDAPS 상위 격자의 ws50max, GFS 상위 격자의 ws850
      - 풍속 비선형 파생 (인사이트 ⑥): ws^2, ws^3 (파워커브), 격자 간 표준편차 (예보 불확실성)
      - 공기밀도 근사 (P/T): 발전량 = 0.5·ρ·A·v³·Cp 이므로
      - 이웃 시간 피처: 예보 풍속의 ±1~3h lag/lead, 3h 이동평균/표준편차 (램프/시간 정렬 오차 흡수)
      - 시간 피처 확장
    """
    ldaps, gfs = load_raw(split)

    ld = pd.concat([ldaps[["forecast_kst_dtm", "grid_id"]], _wind_cols_ldaps(ldaps),
                    ldaps[["heightAboveGround_2_t", "surface_0_sp", "etc_0_blh",
                           "surface_0_avg_lsprate", "surface_0_snol"]]], axis=1)
    ld_mean = ld.drop(columns="grid_id").groupby("forecast_kst_dtm").mean()
    ld_mean.columns = [c if c.startswith("ld_") else f"ld_{c}" for c in ld_mean.columns]

    # 격자 간 풍속 분산 = 예보 불확실성 프록시
    ld_std = ld.groupby("forecast_kst_dtm")[["ld_ws50max", "ld_ws10"]].std()
    ld_std.columns = [f"{c}_gridstd" for c in ld_std.columns]

    # 상위 격자 개별 풍속
    ld_grid = ld[ld["grid_id"].isin(top_ld_grids)].pivot_table(
        index="forecast_kst_dtm", columns="grid_id", values=["ld_ws50max", "ld_ws10"])
    ld_grid.columns = [f"{v}_g{g}" for v, g in ld_grid.columns]

    gf = pd.concat([gfs[["forecast_kst_dtm", "grid_id"]], _wind_cols_gfs(gfs),
                    gfs[["heightAboveGround_2_2t", "surface_0_prate", "surface_0_sp",
                         "isobaricInhPa_850_t", "planetaryBoundaryLayer_0_VRATE"]]], axis=1)
    gf_mean = gf.drop(columns="grid_id").groupby("forecast_kst_dtm").mean()
    gf_mean.columns = [c if c.startswith("gf_") else f"gf_{c}" for c in gf_mean.columns]

    gf_grid = gf[gf["grid_id"].isin(top_gf_grids)].pivot_table(
        index="forecast_kst_dtm", columns="grid_id", values=["gf_ws850", "gf_ws100"])
    gf_grid.columns = [f"{v}_g{g}" for v, g in gf_grid.columns]

    X = ld_mean.join([ld_std, ld_grid, gf_mean, gf_grid], how="outer")

    # 물리 파생
    X["ld_ws50max_sq"] = X["ld_ws50max"] ** 2
    X["ld_ws50max_cu"] = X["ld_ws50max"] ** 3
    X["gf_ws850_cu"] = X["gf_ws850"] ** 3
    X["air_density"] = X["ld_surface_0_sp"] / (287.05 * X["ld_heightAboveGround_2_t"])
    X["rho_v3"] = X["air_density"] * X["ld_ws50max_cu"]
    # LDAPS-GFS 불일치 = 불확실성 프록시
    X["ws_disagree"] = X["ld_ws50max"] - X["gf_ws850"]

    # 이웃 시간 피처 (예보 시계열은 test에서도 전 기간 제공되므로 leakage 아님
    #  - 같은 발령(전날 09시) 예보 묶음 내에서의 시간 이동)
    for col in ["ld_ws50max", "gf_ws850"]:
        for lag in [1, 2, 3]:
            X[f"{col}_lag{lag}"] = X[col].shift(lag)
            X[f"{col}_lead{lag}"] = X[col].shift(-lag)
        X[f"{col}_roll3_mean"] = X[col].rolling(3, center=True, min_periods=1).mean()
        X[f"{col}_roll6_std"] = X[col].rolling(6, center=True, min_periods=2).std()
        X[f"{col}_ramp1h"] = X[col].diff()

    X = add_time_features(X)
    return X


def build_features_v2(split):
    """2라운드 피처 (docs/06).

    v1(build_final_features) 대비 추가 — private 점수 진단에 근거:
      - LDAPS 16격자 전체의 ws50max + GFS 9격자 전체의 ws850 (상위 격자 선별 폐지,
        선별 자체가 2024 상관 기준이라 과적합 소지)
      - 수직 시어(shear exponent)와 허브고도(117m) 외삽 풍속: 파워커브 입력의 물리적 근사
      - 난류/돌풍 폭: LDAPS 50m max-min 폭, GFS gust/지상풍 비
      - 착빙 프록시: 기온 0도 부근 x 고습도 (산악 겨울철 출력 손실)
      - 대기 안정도: GFS t850 - t2m (역전층이면 지상풍-허브풍 분리)
      - 발령 블록(같은 예보 발령의 24시간) 일 단위 집계: 그날의 바람 수준/변동성
      - 이웃시간 창 확대 (±6h 이동통계)
    """
    ldaps, gfs = load_raw(split)

    ld = pd.concat([ldaps[["forecast_kst_dtm", "grid_id"]], _wind_cols_ldaps(ldaps),
                    ldaps[["heightAboveGround_2_t", "heightAboveGround_2_dpt",
                           "heightAboveGround_2_r", "surface_0_sp", "etc_0_blh",
                           "surface_0_avg_lsprate", "surface_0_snol", "surface_0_SNOM",
                           "etc_0_lcc", "etc_0_VLCDC"]]], axis=1)
    # 난류 폭 (50m max-min)
    ld["ld_gustspread"] = np.hypot(
        ldaps["heightAboveGround_50_50MUmax"] - ldaps["heightAboveGround_50_50MUmin"],
        ldaps["heightAboveGround_50_50MVmax"] - ldaps["heightAboveGround_50_50MVmin"])

    ld_mean = ld.drop(columns="grid_id").groupby("forecast_kst_dtm").mean()
    ld_mean.columns = [c if c.startswith("ld_") else f"ld_{c}" for c in ld_mean.columns]

    ld_std = ld.groupby("forecast_kst_dtm")[["ld_ws50max", "ld_ws10"]].std()
    ld_std.columns = [f"{c}_gridstd" for c in ld_std.columns]

    # 16격자 전체 ws50max
    ld_grid = ld.pivot_table(index="forecast_kst_dtm", columns="grid_id", values="ld_ws50max")
    ld_grid.columns = [f"ld_ws50max_g{g}" for g in ld_grid.columns]

    gf = pd.concat([gfs[["forecast_kst_dtm", "grid_id"]], _wind_cols_gfs(gfs),
                    gfs[["heightAboveGround_2_2t", "heightAboveGround_2_2r", "surface_0_prate",
                         "surface_0_sp", "isobaricInhPa_850_t", "isobaricInhPa_700_t",
                         "planetaryBoundaryLayer_0_VRATE", "atmosphere_0_tcc"]]], axis=1)
    gf_mean = gf.drop(columns="grid_id").groupby("forecast_kst_dtm").mean()
    gf_mean.columns = [c if c.startswith("gf_") else f"gf_{c}" for c in gf_mean.columns]

    gf_grid = gf.pivot_table(index="forecast_kst_dtm", columns="grid_id", values="gf_ws850")
    gf_grid.columns = [f"gf_ws850_g{g}" for g in gf_grid.columns]

    X = ld_mean.join([ld_std, ld_grid, gf_mean, gf_grid], how="outer")

    # ---- 물리 파생
    # 수직 시어와 허브고도 외삽 (10m->50m 멱법칙 지수 -> 117m)
    ws10 = X["ld_ws10"].clip(lower=0.3)
    ws50 = X["ld_ws50"].clip(lower=0.3)
    X["ld_shear_exp"] = np.log(ws50 / ws10) / np.log(5.0)
    X["ld_ws117"] = ws50 * (117.0 / 50.0) ** X["ld_shear_exp"].clip(-0.2, 0.6)
    X["ld_ws117_cu"] = X["ld_ws117"] ** 3
    # GFS 수직 시어/안정도
    X["gf_shear_850_100"] = X["gf_ws850"] - X["gf_ws100"]
    X["gf_stability"] = X["gf_isobaricInhPa_850_t"] - X["gf_heightAboveGround_2_2t"]
    X["gf_gust_ratio"] = X["gf_gust"] / X["gf_ws10"].clip(lower=0.3)
    # 파워커브/에너지 밀도
    X["ld_ws50max_sq"] = X["ld_ws50max"] ** 2
    X["ld_ws50max_cu"] = X["ld_ws50max"] ** 3
    X["gf_ws850_cu"] = X["gf_ws850"] ** 3
    X["air_density"] = X["ld_surface_0_sp"] / (287.05 * X["ld_heightAboveGround_2_t"])
    X["rho_v3"] = X["air_density"] * X["ld_ws117_cu"]
    # 착빙 프록시
    t_c = X["ld_heightAboveGround_2_t"] - 273.15
    X["icing_risk"] = ((t_c > -6) & (t_c < 1) & (X["ld_heightAboveGround_2_r"] > 88)).astype(float)
    X["ld_dpt_dep"] = X["ld_heightAboveGround_2_t"] - X["ld_heightAboveGround_2_dpt"]
    # 소스 불일치
    X["ws_disagree"] = X["ld_ws50max"] - X["gf_ws850"]
    X["wd_disagree"] = (X["ld_wd_sin"] * X["gf_wd850_sin"] + X["ld_wd_cos"] * X["gf_wd850_cos"])

    # ---- 이웃시간 — 발령 블록(01시~다음날 00시 = 같은 예보 발령) 내에서만 계산.
    # (규정 준수: lead/rolling이 블록 경계를 넘으면 '미래에 배포된 다음 발령'을
    #  당겨쓰게 되어 데이터 리키지가 된다 — docs/12 참조. lead는 같은 발령 안에서만 허용.)
    block = (X.index - pd.Timedelta(hours=1)).floor("D")
    for col in ["ld_ws50max", "gf_ws850", "ld_ws117"]:
        g = X[col].groupby(block)
        for lag in [1, 2, 3]:
            X[f"{col}_lag{lag}"] = g.shift(lag)
            X[f"{col}_lead{lag}"] = g.shift(-lag)
        X[f"{col}_roll3_mean"] = g.transform(lambda s: s.rolling(3, center=True, min_periods=1).mean())
        X[f"{col}_roll6_std"] = g.transform(lambda s: s.rolling(6, center=True, min_periods=2).std())
        X[f"{col}_roll12_mean"] = g.transform(lambda s: s.rolling(12, center=True, min_periods=3).mean())
        X[f"{col}_ramp1h"] = g.diff()

    # ---- 발령 블록 집계
    for col in ["ld_ws50max", "gf_ws850"]:
        grp = X[col].groupby(block)
        X[f"{col}_day_mean"] = grp.transform("mean")
        X[f"{col}_day_max"] = grp.transform("max")
        X[f"{col}_day_std"] = grp.transform("std")

    X = add_time_features(X)
    return X


def load_labels():
    labels = pd.read_csv(f"{ROOT}/train/train_labels.csv", encoding="utf-8-sig",
                         parse_dates=["kst_dtm"]).set_index("kst_dtm").sort_index()
    return labels
