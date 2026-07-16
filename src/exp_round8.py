"""8라운드 — 제공 데이터 한정 특성공학 (외부 데이터 전면 제거).

미개척 구조 신호 5종을 단계별 검증 (이중 폴드, 양 폴드 개선시 채택):
  FA. 그룹별 격자 가중 바람: 터빈 좌표(info.xlsx) 중심의 역거리 가중 LDAPS 바람.
      지금까지 3그룹이 같은 기상을 봤다 — 1.5km 해상도로 그룹 간 국지 차이를 분해.
  FB. 기압 경도(지균풍 프록시): 16격자 해면기압의 동서/남북 차분 -> 지균풍 성분/크기.
  FC. 착빙/적설 누적: icing_risk 24/48h 롤링합, 영하 지속시간, 적설(snol) 누적.
  FD. 풍상측(upwind) 격자 풍속: 풍향이 가리키는 상류 격자의 ws50max 동적 선택
      + LDAPS-GFS 풍향 불일치각(전선 통과 신호).
  FE. 조합 (채택된 것만).
기준: 클리닝 LGB(v2+inter, α블렌드) — v5에서 외부피처 제거한 구성.
"""

import json
import re

import lightgbm as lgb
import numpy as np
import pandas as pd

from features import ROOT, build_features_v2, load_labels, load_raw
from metric import CAPACITY_KWH, TARGET_COLS, group_metric

SEEDS = (42, 7)
ALPHAS = [0.7, 0.8, 0.9]
FOLDS = [("A", "2023-01-01 01:00:00", "2024-01-01 01:00:00"),
         ("B", "2024-01-01 01:00:00", "2026-01-01 01:00:00")]
LGB_P = dict(objective="quantile", n_estimators=800, learning_rate=0.05, num_leaves=63,
             subsample=0.8, subsample_freq=1, colsample_bytree=0.7, min_child_samples=40,
             verbose=-1, n_jobs=8)
labels = load_labels()
results = {}

print("기본 피처 준비...", flush=True)
X0 = build_features_v2("train")
inter = {}
for ws, sn, cs in [("ld_ws50max", "ld_wd_sin", "ld_wd_cos"), ("ld_ws117", "ld_wd_sin", "ld_wd_cos"),
                   ("gf_ws850", "gf_wd850_sin", "gf_wd850_cos")]:
    inter[f"{ws}_x_sin"] = X0[ws] * X0[sn]
    inter[f"{ws}_x_cos"] = X0[ws] * X0[cs]
X0 = pd.concat([X0, pd.DataFrame(inter)], axis=1)

# ---------------- 원시 격자 데이터 (train)
ldaps, gfs = load_raw("train")
u50 = (ldaps["heightAboveGround_50_50MUmax"] + ldaps["heightAboveGround_50_50MUmin"]) / 2
v50 = (ldaps["heightAboveGround_50_50MVmax"] + ldaps["heightAboveGround_50_50MVmin"]) / 2
ldaps = ldaps.assign(ws50max=np.hypot(ldaps["heightAboveGround_50_50MUmax"],
                                      ldaps["heightAboveGround_50_50MVmax"]),
                     u50=u50, v50=v50)
grid_pos = ldaps.groupby("grid_id")[["latitude", "longitude"]].first()

# ---------------- FA: 그룹별 격자 가중 바람
print("[FA] 그룹별 격자 가중 바람 생성...", flush=True)


def dms_to_deg(s):
    m = re.findall(r"(\d+)[°'\"]?", s)
    return float(m[0]) + float(m[1]) / 60 + float(m[2]) / 3600


raw_info = pd.read_excel(f"{ROOT}/info.xlsx", header=None)
hdr = raw_info.index[raw_info.apply(lambda r: r.astype(str).str.contains("호기").any(), axis=1)][0]
info = pd.read_excel(f"{ROOT}/info.xlsx", header=hdr)
info = info.loc[:, ~info.columns.astype(str).str.startswith("Unnamed")].dropna(subset=["호기"])
info["lat"] = info["좌표(Google)"].str.split("N").str[0].map(dms_to_deg)
info["lon"] = info["좌표(Google)"].str.split("N").str[1].map(dms_to_deg)
centroids = {}
mk = info["제작사"].str.upper().str.contains("VESTAS", na=False)
centroids["kpx_group_1"] = info[mk].iloc[:6][["lat", "lon"]].mean()
centroids["kpx_group_2"] = info[mk].iloc[6:12][["lat", "lon"]].mean()
centroids["kpx_group_3"] = info[~mk][["lat", "lon"]].mean()
print("  그룹 중심:", {g: (round(c["lat"], 4), round(c["lon"], 4)) for g, c in centroids.items()}, flush=True)

grp_feats = {}
for g, c in centroids.items():
    d = np.sqrt(((grid_pos["latitude"] - c["lat"]) * 111) ** 2
                + ((grid_pos["longitude"] - c["lon"]) * 88.5) ** 2)
    w = 1.0 / (d ** 2 + 0.25)
    w = w / w.sum()
    wser = ldaps["grid_id"].map(w)
    tmp = pd.DataFrame({
        "t": ldaps["forecast_kst_dtm"],
        "ws50max_w": ldaps["ws50max"] * wser,
        "u_w": ldaps["u50"] * wser,
        "v_w": ldaps["v50"] * wser,
    }).groupby("t").sum()
    gf_ = pd.DataFrame(index=tmp.index)
    gf_["grp_ws50max"] = tmp["ws50max_w"]
    gf_["grp_ws_cu"] = tmp["ws50max_w"] ** 3
    wd = (np.rad2deg(np.arctan2(-tmp["u_w"], -tmp["v_w"])) + 360) % 360
    gf_["grp_wd_sin"] = np.sin(np.deg2rad(wd))
    gf_["grp_wd_cos"] = np.cos(np.deg2rad(wd))
    gf_["grp_ws_x_sin"] = gf_["grp_ws50max"] * gf_["grp_wd_sin"]
    gf_["grp_ws_x_cos"] = gf_["grp_ws50max"] * gf_["grp_wd_cos"]
    grp_feats[g] = gf_

# ---------------- FB: 기압 경도 (지균풍)
print("[FB] 기압 경도 피처 생성...", flush=True)
lat_med, lon_med = grid_pos["latitude"].median(), grid_pos["longitude"].median()
east = grid_pos.index[grid_pos["longitude"] > lon_med]
west = grid_pos.index[grid_pos["longitude"] <= lon_med]
north = grid_pos.index[grid_pos["latitude"] > lat_med]
south = grid_pos.index[grid_pos["latitude"] <= lat_med]
pr = ldaps.pivot_table(index="forecast_kst_dtm", columns="grid_id", values="meanSea_0_prmsl")
dx = (grid_pos.loc[east, "longitude"].mean() - grid_pos.loc[west, "longitude"].mean()) * 88500
dy = (grid_pos.loc[north, "latitude"].mean() - grid_pos.loc[south, "latitude"].mean()) * 111000
dpdx = (pr[east].mean(axis=1) - pr[west].mean(axis=1)) / dx
dpdy = (pr[north].mean(axis=1) - pr[south].mean(axis=1)) / dy
f_cor, rho_air = 8.8e-5, 1.1
fb = pd.DataFrame(index=pr.index)
fb["geo_u"] = -dpdy / (f_cor * rho_air)
fb["geo_v"] = dpdx / (f_cor * rho_air)
fb["geo_ws"] = np.hypot(fb["geo_u"], fb["geo_v"])
fb["prmsl_trend3"] = pr.mean(axis=1).diff(3)  # 3h 기압 변화 (전선)
# GFS 광역 기압 경도 (더 큰 규모)
gpr = gfs.pivot_table(index="forecast_kst_dtm", columns="grid_id", values="meanSea_0_prmsl")
gpos = gfs.groupby("grid_id")[["latitude", "longitude"]].first()
ge = gpos.index[gpos["longitude"] > gpos["longitude"].median()]
gw = gpos.index[gpos["longitude"] <= gpos["longitude"].median()]
gn = gpos.index[gpos["latitude"] > gpos["latitude"].median()]
gs = gpos.index[gpos["latitude"] <= gpos["latitude"].median()]
gdx = (gpos.loc[ge, "longitude"].mean() - gpos.loc[gw, "longitude"].mean()) * 88500
gdy = (gpos.loc[gn, "latitude"].mean() - gpos.loc[gs, "latitude"].mean()) * 111000
fb["geo_ws_wide"] = np.hypot(-((gpr[gn].mean(axis=1) - gpr[gs].mean(axis=1)) / gdy),
                             ((gpr[ge].mean(axis=1) - gpr[gw].mean(axis=1)) / gdx)) / (f_cor * rho_air)

# ---------------- FC: 착빙/적설 누적
print("[FC] 착빙/적설 누적 피처 생성...", flush=True)
fc = pd.DataFrame(index=X0.index)
fc["icing_24h"] = X0["icing_risk"].rolling(24, min_periods=1).sum()
fc["icing_48h"] = X0["icing_risk"].rolling(48, min_periods=1).sum()
t_c = X0["ld_heightAboveGround_2_t"] - 273.15
fc["subzero_24h"] = (t_c < 0).rolling(24, min_periods=1).sum()
fc["snol_24h"] = X0["ld_surface_0_snol"].rolling(24, min_periods=1).sum()

# ---------------- FD: 풍상측 격자 + 방향 불일치
print("[FD] 풍상측 격자 피처 생성...", flush=True)
FARM = (37.281, 128.962)
bearing = (np.rad2deg(np.arctan2((grid_pos["longitude"] - FARM[1]) * 88.5,
                                 (grid_pos["latitude"] - FARM[0]) * 111)) + 360) % 360
wsg = ldaps.pivot_table(index="forecast_kst_dtm", columns="grid_id", values="ws50max")
wd_farm = (np.rad2deg(np.arctan2(X0["ld_wd_sin"], X0["ld_wd_cos"])) + 360) % 360  # 불어오는 방향
ang_diff = np.abs(((bearing.values[None, :] - wd_farm.values[:, None]) + 180) % 360 - 180)
upwind_w = np.exp(-(ang_diff / 45.0) ** 2)
upwind_w = upwind_w / upwind_w.sum(axis=1, keepdims=True)
fd = pd.DataFrame(index=X0.index)
fd["upwind_ws"] = (wsg.reindex(X0.index).values * upwind_w).sum(axis=1)
fd["upwind_minus_mean"] = fd["upwind_ws"] - X0["ld_ws50max"]
# LDAPS-GFS 방향 불일치각
wd_gf = (np.rad2deg(np.arctan2(X0["gf_wd850_sin"], X0["gf_wd850_cos"])) + 360) % 360
fd["dir_mismatch"] = np.abs(((wd_farm - wd_gf) + 180) % 360 - 180)

EXTRA = {"FA": None, "FB": fb, "FC": fc, "FD": fd}  # FA는 그룹별이라 별도 처리

# ---------------- 가동률 (클리닝)
vestas = pd.read_csv(f"{ROOT}/train/scada_vestas_train.csv", encoding="utf-8-sig",
                     parse_dates=["kst_dtm"]).set_index("kst_dtm")
unison = pd.read_csv(f"{ROOT}/train/scada_unison_train.csv", encoding="utf-8-sig",
                     parse_dates=["kst_dtm"]).set_index("kst_dtm")
PMAX = {"vestas": 600.0, "unison": 700.0}
for df, key in [(vestas, "vestas"), (unison, "unison")]:
    pcols = df.filter(like="power").columns
    df[pcols] = df[pcols].where((df[pcols] >= 0) & (df[pcols] <= PMAX[key] * 1.05))
GT = {"kpx_group_1": [("vestas", i) for i in range(1, 7)],
      "kpx_group_2": [("vestas", i) for i in range(7, 13)],
      "kpx_group_3": [("unison", i) for i in range(1, 6)]}
avail = {}
for g, ts in GT.items():
    fr = []
    for src, i in ts:
        df = vestas if src == "vestas" else unison
        ok = (df[f"{src}_wtg{i:02d}_power_kw10m"] > 5) | (df[f"{src}_wtg{i:02d}_ws"] < 4.0)
        fr.append(ok.astype(float))
    avail[g] = pd.concat(fr, axis=1).mean(axis=1).resample("h", label="right", closed="right").mean()

fl = {"kpx_group_1": 0.18, "kpx_group_2": 0.16, "kpx_group_3": 0.16}


def run_dual(extra_common=None, use_grp=False, tag=""):
    rows = []
    for gi, g in enumerate(TARGET_COLS):
        y = labels[g].dropna()
        X = X0.copy()
        if extra_common is not None:
            X = X.join(extra_common.reindex(X.index))
        if use_grp:
            X = X.join(grp_feats[g].reindex(X.index))
        idx = X.index.intersection(y.index)
        w = pd.Series(np.where(idx < "2023-01-01", 0.5, 1.0), index=idx)
        w = w * (avail[g].reindex(idx).fillna(1.0) >= 0.95).astype(float)
        Xg = X.loc[idx].copy()
        Xg["group_id"] = gi
        rows.append((Xg, y.loc[idx] / CAPACITY_KWH[g], w, pd.Series(gi, index=idx), pd.Series(idx, index=idx)))
    Xp, yp, wp, gp, tp = (pd.concat(x) for x in zip(*rows))
    ss = {}
    for f, s, e in FOLDS:
        tr = (tp < s) & (wp > 0)
        va = (tp >= s) & (tp < e)
        acc = None
        for a in ALPHAS:
            pv = np.mean([lgb.LGBMRegressor(**{**LGB_P, "alpha": a}, random_state=sd)
                          .fit(Xp[tr], yp[tr], sample_weight=wp[tr], categorical_feature=["group_id"])
                          .predict(Xp[va]) for sd in SEEDS], axis=0)
            acc = pv if acc is None else acc + pv
        pv = acc / len(ALPHAS)
        nm, fi = [], []
        for gi, g in enumerate(TARGET_COLS):
            m = (gp[va] == gi).values
            p = pd.Series(np.clip(pv[m] * CAPACITY_KWH[g], 0, CAPACITY_KWH[g]), index=tp[va][m])
            p = p.rolling(3, center=True, min_periods=1).mean() \
                .clip(lower=fl[g] * CAPACITY_KWH[g], upper=CAPACITY_KWH[g])
            y = labels[g].dropna().reindex(p.index).dropna()
            a_, b_, _ = group_metric(y.values, p.reindex(y.index).values, CAPACITY_KWH[g])
            nm.append(a_); fi.append(b_)
        ss[f] = round(0.5 * (1 - np.mean(nm)) + 0.5 * np.mean(fi), 4)
    avg = float(np.mean(list(ss.values())))
    print(f"  [{tag}] A={ss['A']:.4f} B={ss['B']:.4f} 평균={avg:.4f}", flush=True)
    results[tag] = {**ss, "avg": round(avg, 4)}
    return avg


print("\n[F0] 기준: 클리닝 LGB (제공 데이터만, 외부 제거)", flush=True)
base = run_dual(tag="F0_base")
print("[FA] + 그룹별 격자 가중 바람", flush=True)
run_dual(use_grp=True, tag="FA_group_wind")
print("[FB] + 기압 경도(지균풍)", flush=True)
run_dual(extra_common=fb, tag="FB_pressure_grad")
print("[FC] + 착빙/적설 누적", flush=True)
run_dual(extra_common=fc, tag="FC_icing_accum")
print("[FD] + 풍상측 격자/방향 불일치", flush=True)
run_dual(extra_common=fd, tag="FD_upwind")

# 채택된 것 조합
adopted = []
for tag, key in [("FA_group_wind", "grp"), ("FB_pressure_grad", "fb"),
                 ("FC_icing_accum", "fc"), ("FD_upwind", "fd")]:
    r = results[tag]
    if r["A"] >= results["F0_base"]["A"] and r["B"] >= results["F0_base"]["B"] and r["avg"] > base:
        adopted.append(key)
print(f"\n채택: {adopted}", flush=True)
if adopted:
    extra = pd.concat([{"fb": fb, "fc": fc, "fd": fd}[k] for k in adopted if k != "grp"], axis=1) \
        if any(k != "grp" for k in adopted) else None
    run_dual(extra_common=extra, use_grp="grp" in adopted, tag="FE_combo")
results["adopted"] = adopted

with open(f"{ROOT}/output/results/experiments_round8.json", "w") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print("saved -> experiments_round8.json", flush=True)
