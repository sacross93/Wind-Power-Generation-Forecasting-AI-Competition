"""EDA 3단계: 기상예보(LDAPS/GFS) 품질 — 실측 풍속을 얼마나 잘 맞히는가.

질문 목록:
  Q1. 격자들은 단지(37.28N, 128.96E)에서 얼마나 떨어져 있나?
  Q2. LDAPS의 어떤 바람 변수/격자가 SCADA 실측 풍속과 가장 상관이 높은가?
      (10m 바람 vs 50m max/min 바람 — 허브높이 117m에 뭐가 가까운가)
  Q3. GFS의 어떤 높이(10/80/100m/PBL/850hPa)가 가장 좋은가?
      (GFS는 0.25도로 거칠지만 100m 바람을 직접 제공)
  Q4. 예보 풍속 -> 실측 풍속의 편향(bias)은? 리드타임(13~36h)에 따라 오차가 커지는가?
  Q5. LDAPS와 GFS를 함께 쓰면 상호보완이 되는가? (둘의 오차 상관이 낮을수록 앙상블 가치)
"""

import json

import numpy as np
import pandas as pd

ROOT = "/Users/ascentai/Desktop/code/study/practice2"
FARM_LAT, FARM_LON = 37.285, 128.960  # info.xlsx 터빈 좌표 중심

out = {}

# 실측 풍속 (farm 대표 = 17개 터빈 평균, 시간 단위)
vestas = pd.read_csv(f"{ROOT}/train/scada_vestas_train.csv", encoding="utf-8-sig", parse_dates=["kst_dtm"]).set_index("kst_dtm")
unison = pd.read_csv(f"{ROOT}/train/scada_unison_train.csv", encoding="utf-8-sig", parse_dates=["kst_dtm"]).set_index("kst_dtm")
ws_farm = pd.concat([vestas.filter(like="_ws"), unison.filter(like="_ws")], axis=1).mean(axis=1)
ws_farm = ws_farm.resample("h", label="right", closed="right").mean().rename("ws_obs")

ldaps = pd.read_csv(f"{ROOT}/train/ldaps_train.csv", encoding="utf-8-sig", parse_dates=["forecast_kst_dtm"])
gfs = pd.read_csv(f"{ROOT}/train/gfs_train.csv", encoding="utf-8-sig", parse_dates=["forecast_kst_dtm"])

# ---------------------------------------------------------------- Q1
print("=" * 70)
print("[Q1] 격자-단지 거리 (km)")
for name, df in [("LDAPS", ldaps), ("GFS", gfs)]:
    g = df.groupby("grid_id")[["latitude", "longitude"]].first()
    d = np.sqrt(((g["latitude"] - FARM_LAT) * 111) ** 2 + ((g["longitude"] - FARM_LON) * 88.5) ** 2)
    print(f"  {name}: 최근접 grid={d.idxmin()} ({d.min():.1f} km), 최원거리 {d.max():.1f} km")
    print(f"    거리순: {d.sort_values().round(1).to_dict()}")
    out[f"{name.lower()}_grid_dist_km"] = d.round(2).to_dict()

# ---------------------------------------------------------------- Q2
print("\n" + "=" * 70)
print("[Q2] LDAPS 바람 변수별 실측 풍속과의 상관 (격자별)")
ld = ldaps.copy()
ld["ws10"] = np.hypot(ld["heightAboveGround_10_10u"], ld["heightAboveGround_10_10v"])
# 50m: max/min의 평균을 대표값으로
u50 = (ld["heightAboveGround_50_50MUmax"] + ld["heightAboveGround_50_50MUmin"]) / 2
v50 = (ld["heightAboveGround_50_50MVmax"] + ld["heightAboveGround_50_50MVmin"]) / 2
ld["ws50"] = np.hypot(u50, v50)
ld["ws50max"] = np.hypot(ld["heightAboveGround_50_50MUmax"], ld["heightAboveGround_50_50MVmax"])

rows = []
for gid, sub in ld.groupby("grid_id"):
    sub = sub.set_index("forecast_kst_dtm")
    j = pd.concat([sub[["ws10", "ws50", "ws50max"]], ws_farm], axis=1, join="inner").dropna()
    rows.append({"grid_id": gid,
                 "corr_ws10": j["ws10"].corr(j["ws_obs"]),
                 "corr_ws50": j["ws50"].corr(j["ws_obs"]),
                 "corr_ws50max": j["ws50max"].corr(j["ws_obs"])})
ld_corr = pd.DataFrame(rows).set_index("grid_id").round(3)
print(ld_corr.to_string())
best_ld = ld_corr.max().max()
print(f"  -> LDAPS 최고 상관: {best_ld:.3f} (변수 {ld_corr.max().idxmax()}, grid {ld_corr[ld_corr.max().idxmax()].idxmax()})")
out["ldaps_corr_table"] = ld_corr.to_dict()

# 16격자 평균을 쓰면?
ld_mean = ld.groupby("forecast_kst_dtm")[["ws10", "ws50", "ws50max"]].mean()
j = pd.concat([ld_mean, ws_farm], axis=1, join="inner").dropna()
print(f"  16격자 평균: ws10={j['ws10'].corr(j['ws_obs']):.3f}, ws50={j['ws50'].corr(j['ws_obs']):.3f}, ws50max={j['ws50max'].corr(j['ws_obs']):.3f}")
out["ldaps_gridmean_corr"] = {c: round(float(j[c].corr(j["ws_obs"])), 4) for c in ["ws10", "ws50", "ws50max"]}

# ---------------------------------------------------------------- Q3
print("\n" + "=" * 70)
print("[Q3] GFS 높이별 실측 풍속과의 상관 (격자별)")
gf = gfs.copy()
gf["ws10"] = np.hypot(gf["heightAboveGround_10_10u"], gf["heightAboveGround_10_10v"])
gf["ws80"] = np.hypot(gf["heightAboveGround_80_u"], gf["heightAboveGround_80_v"])
gf["ws100"] = np.hypot(gf["heightAboveGround_100_100u"], gf["heightAboveGround_100_100v"])
gf["ws_pbl"] = np.hypot(gf["planetaryBoundaryLayer_0_u"], gf["planetaryBoundaryLayer_0_v"])
gf["ws850"] = np.hypot(gf["isobaricInhPa_850_u"], gf["isobaricInhPa_850_v"])
gf["gust"] = gf["surface_0_gust"]

rows = []
for gid, sub in gf.groupby("grid_id"):
    sub = sub.set_index("forecast_kst_dtm")
    j = pd.concat([sub[["ws10", "ws80", "ws100", "ws_pbl", "ws850", "gust"]], ws_farm], axis=1, join="inner").dropna()
    rows.append({"grid_id": gid, **{f"corr_{c}": j[c].corr(j["ws_obs"]) for c in ["ws10", "ws80", "ws100", "ws_pbl", "ws850", "gust"]}})
gf_corr = pd.DataFrame(rows).set_index("grid_id").round(3)
print(gf_corr.to_string())
print(f"  -> GFS 최고 상관: {gf_corr.max().max():.3f} (변수 {gf_corr.max().idxmax()}, grid {gf_corr[gf_corr.max().idxmax()].idxmax()})")
out["gfs_corr_table"] = gf_corr.to_dict()

gf_mean = gf.groupby("forecast_kst_dtm")[["ws10", "ws80", "ws100", "ws_pbl", "ws850", "gust"]].mean()
j = pd.concat([gf_mean, ws_farm], axis=1, join="inner").dropna()
gm = {c: round(float(j[c].corr(j["ws_obs"])), 4) for c in gf_mean.columns}
print(f"  9격자 평균: {gm}")
out["gfs_gridmean_corr"] = gm

# ---------------------------------------------------------------- Q4
print("\n" + "=" * 70)
print("[Q4] 예보 편향과 리드타임 효과 (GFS ws100, 9격자 평균 기준)")
j4 = pd.concat([gf_mean["ws100"], ws_farm], axis=1, join="inner").dropna()
bias = (j4["ws100"] - j4["ws_obs"]).mean()
print(f"  평균 편향(예보-실측): {bias:+.2f} m/s | 예보 평균 {j4['ws100'].mean():.2f}, 실측 평균 {j4['ws_obs'].mean():.2f}")
out["gfs_ws100_bias"] = round(float(bias), 3)

# 리드타임: forecast_kst_dtm.hour 기준 (01시=리드 16h ... 00시=리드 35h)
gf_lead = gf.groupby("forecast_kst_dtm")[["ws100"]].mean().join(ws_farm, how="inner").dropna()
lead_h = (gf_lead.index - (gf_lead.index - pd.Timedelta(hours=1)).floor("D") + pd.Timedelta(hours=11)).total_seconds() / 3600
gf_lead["lead"] = lead_h  # 전날 13시 사용가능 기준 리드타임(시간)
gf_lead["abs_err"] = (gf_lead["ws100"] - gf_lead["ws_obs"]).abs()
lead_curve = gf_lead.groupby("lead")["abs_err"].mean().round(3)
print("  리드타임별 |풍속오차| (h: MAE m/s):", lead_curve.to_dict())
out["lead_mae_curve"] = {str(k): float(v) for k, v in lead_curve.items()}

# ---------------------------------------------------------------- Q5
print("\n" + "=" * 70)
print("[Q5] LDAPS vs GFS 상호보완성")
ld_best = ld.groupby("forecast_kst_dtm")[["ws50max"]].mean()
j5 = pd.concat([ld_best, gf_mean[["ws100"]], ws_farm], axis=1, join="inner").dropna()
e_ld = j5["ws50max"] - j5["ws_obs"]
e_gf = j5["ws100"] - j5["ws_obs"]
print(f"  LDAPS ws50max MAE={e_ld.abs().mean():.3f}, GFS ws100 MAE={e_gf.abs().mean():.3f}")
print(f"  두 예보 오차의 상관 = {e_ld.corr(e_gf):.3f}  (낮을수록 앙상블 가치 큼)")
avg = (j5["ws50max"] / j5["ws50max"].mean() + j5["ws100"] / j5["ws100"].mean()) / 2 * j5["ws_obs"].mean()
print(f"  단순 평균 예보의 corr={avg.corr(j5['ws_obs']):.3f} vs 개별 {j5['ws50max'].corr(j5['ws_obs']):.3f}/{j5['ws100'].corr(j5['ws_obs']):.3f}")
out["error_corr_ldaps_gfs"] = round(float(e_ld.corr(e_gf)), 4)
out["blend_corr"] = round(float(avg.corr(j5["ws_obs"])), 4)

with open(f"{ROOT}/output/results/eda03_forecast_quality.json", "w") as f:
    json.dump(out, f, ensure_ascii=False, indent=2, default=str)
print("\nsaved -> output/results/eda03_forecast_quality.json")
