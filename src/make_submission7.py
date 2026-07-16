"""7차 제출 — 제공 데이터 한정 (외부 데이터 전면 제거).

레시피 (round6/8 검증):
  0.80 x LGB(v2+inter + FA그룹별격자바람, 라벨클리닝, α{0.7,0.8,0.9}x5시드)
+ 0.20 x Transformer(기존 test_preds_nn.csv — 제공 데이터만 사용)
  후처리: 3h 스무딩 -> floor(0.18/0.16/0.16) -> 클리핑
"""

import re

import numpy as np
import pandas as pd
import lightgbm as lgb

from features import ROOT, build_features_v2, load_labels, load_raw
from metric import CAPACITY_KWH, TARGET_COLS

SEEDS = (42, 7, 2026, 555, 91)
ALPHAS = [0.7, 0.8, 0.9]
FLOORS = {"kpx_group_1": 0.18, "kpx_group_2": 0.16, "kpx_group_3": 0.16}
LGB_P = dict(objective="quantile", n_estimators=800, learning_rate=0.05, num_leaves=63,
             subsample=0.8, subsample_freq=1, colsample_bytree=0.7, min_child_samples=40,
             verbose=-1, n_jobs=8)
labels = load_labels()


def add_inter(X):
    inter = {}
    for ws, sn, cs in [("ld_ws50max", "ld_wd_sin", "ld_wd_cos"), ("ld_ws117", "ld_wd_sin", "ld_wd_cos"),
                       ("gf_ws850", "gf_wd850_sin", "gf_wd850_cos")]:
        inter[f"{ws}_x_sin"] = X[ws] * X[sn]
        inter[f"{ws}_x_cos"] = X[ws] * X[cs]
    return pd.concat([X, pd.DataFrame(inter)], axis=1)


def dms_to_deg(s):
    m = re.findall(r"(\d+)[°'\"]?", s)
    return float(m[0]) + float(m[1]) / 60 + float(m[2]) / 3600


def group_centroids():
    raw = pd.read_excel(f"{ROOT}/info.xlsx", header=None)
    hdr = raw.index[raw.apply(lambda r: r.astype(str).str.contains("호기").any(), axis=1)][0]
    info = pd.read_excel(f"{ROOT}/info.xlsx", header=hdr)
    info = info.loc[:, ~info.columns.astype(str).str.startswith("Unnamed")].dropna(subset=["호기"])
    info["lat"] = info["좌표(Google)"].str.split("N").str[0].map(dms_to_deg)
    info["lon"] = info["좌표(Google)"].str.split("N").str[1].map(dms_to_deg)
    mk = info["제작사"].str.upper().str.contains("VESTAS", na=False)
    return {"kpx_group_1": info[mk].iloc[:6][["lat", "lon"]].mean(),
            "kpx_group_2": info[mk].iloc[6:12][["lat", "lon"]].mean(),
            "kpx_group_3": info[~mk][["lat", "lon"]].mean()}


def group_wind_features(split, centroids):
    """FA: 그룹별 역거리 가중 LDAPS 바람 (dict[group] = DataFrame)."""
    ldaps, _ = load_raw(split)
    u50 = (ldaps["heightAboveGround_50_50MUmax"] + ldaps["heightAboveGround_50_50MUmin"]) / 2
    v50 = (ldaps["heightAboveGround_50_50MVmax"] + ldaps["heightAboveGround_50_50MVmin"]) / 2
    ldaps = ldaps.assign(ws50max=np.hypot(ldaps["heightAboveGround_50_50MUmax"],
                                          ldaps["heightAboveGround_50_50MVmax"]), u50=u50, v50=v50)
    grid_pos = ldaps.groupby("grid_id")[["latitude", "longitude"]].first()
    out = {}
    for g, c in centroids.items():
        d = np.sqrt(((grid_pos["latitude"] - c["lat"]) * 111) ** 2
                    + ((grid_pos["longitude"] - c["lon"]) * 88.5) ** 2)
        w = 1.0 / (d ** 2 + 0.25)
        w = w / w.sum()
        wser = ldaps["grid_id"].map(w)
        tmp = pd.DataFrame({"t": ldaps["forecast_kst_dtm"], "ws50max_w": ldaps["ws50max"] * wser,
                            "u_w": ldaps["u50"] * wser, "v_w": ldaps["v50"] * wser}).groupby("t").sum()
        gf_ = pd.DataFrame(index=tmp.index)
        gf_["grp_ws50max"] = tmp["ws50max_w"]
        gf_["grp_ws_cu"] = tmp["ws50max_w"] ** 3
        wd = (np.rad2deg(np.arctan2(-tmp["u_w"], -tmp["v_w"])) + 360) % 360
        gf_["grp_wd_sin"] = np.sin(np.deg2rad(wd))
        gf_["grp_wd_cos"] = np.cos(np.deg2rad(wd))
        gf_["grp_ws_x_sin"] = gf_["grp_ws50max"] * gf_["grp_wd_sin"]
        gf_["grp_ws_x_cos"] = gf_["grp_ws50max"] * gf_["grp_wd_cos"]
        out[g] = gf_
    return out


print("피처 준비...", flush=True)
cents = group_centroids()
Xtr = add_inter(build_features_v2("train"))
Xte = add_inter(build_features_v2("test"))
grp_tr = group_wind_features("train", cents)
grp_te = group_wind_features("test", cents)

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

rows_X, rows_y, rows_w = [], [], []
for gi, g in enumerate(TARGET_COLS):
    y = labels[g].dropna()
    Xg_full = Xtr.join(grp_tr[g].reindex(Xtr.index))
    idx = Xg_full.index.intersection(y.index)
    w = np.where(idx < "2023-01-01", 0.5, 1.0)
    w = w * (avail[g].reindex(idx).fillna(1.0) >= 0.95).astype(float)
    Xg = Xg_full.loc[idx].copy()
    Xg["group_id"] = gi
    rows_X.append(Xg)
    rows_y.append(y.loc[idx] / CAPACITY_KWH[g])
    rows_w.append(pd.Series(w, index=idx))
Xp, yp, wp = pd.concat(rows_X), pd.concat(rows_y), pd.concat(rows_w)
keep = wp > 0
Xp, yp, wp = Xp[keep], yp[keep], wp[keep]
print(f"학습 {len(Xp)}행 x {Xp.shape[1]}피처 (클리닝 후)", flush=True)

models = [lgb.LGBMRegressor(**LGB_P, alpha=a, random_state=sd)
          .fit(Xp, yp, sample_weight=wp, categorical_feature=["group_id"])
          for a in ALPHAS for sd in SEEDS]
print("학습 완료, 예측 중...", flush=True)

nnp = pd.read_csv(f"{ROOT}/output/results/test_preds_nn.csv", index_col=0, parse_dates=True)
sub = pd.read_csv(f"{ROOT}/sample_submission.csv", encoding="utf-8-sig", parse_dates=["forecast_kst_dtm"])
comp = pd.DataFrame(index=Xte.index)
for gi, g in enumerate(TARGET_COLS):
    Xt = Xte.join(grp_te[g].reindex(Xte.index))
    Xt["group_id"] = gi
    pv = np.mean([m.predict(Xt[Xp.columns]) for m in models], axis=0)
    lgb_p = pd.Series(np.clip(pv * CAPACITY_KWH[g], 0, CAPACITY_KWH[g]), index=Xte.index)
    comp[f"lgb_{g}"] = lgb_p
    p = 0.80 * lgb_p + 0.20 * nnp[f"trf_{g}"]
    p = p.rolling(3, center=True, min_periods=1).mean()
    p = p.clip(lower=FLOORS[g] * CAPACITY_KWH[g], upper=CAPACITY_KWH[g])
    sub[g] = p.reindex(sub["forecast_kst_dtm"]).values
    print(f"  {g} 완료", flush=True)
comp.to_csv(f"{ROOT}/output/results/test_preds_v7_lgb.csv")

assert sub[TARGET_COLS].isna().sum().sum() == 0
sub.to_csv(f"{ROOT}/output/submission_v7.csv", index=False, encoding="utf-8-sig")
print(f"submission_v7.csv 저장 (평균 이용률 "
      f"{ {g: round(float((sub[g]/CAPACITY_KWH[g]).mean()),3) for g in TARGET_COLS} })", flush=True)
