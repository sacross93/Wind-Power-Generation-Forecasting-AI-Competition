"""재사용 멤버 빌더 + 편향불변(bias-invariant) 정확도 스코어러.

핵심 도구:
  bias_invariant_score(preds, val_start, val_end): 예측에 균일 스케일 k를 스윕해 '최적 k에서의
    foldB 총점'을 반환. 편향(레벨)을 제거하고 남는 '정확도/형태'만 비교 → 2024 lift 함정 우회.

멤버 빌더(train_end 이전 학습 -> [val_start,val_end] 예측):
  group_direct, pooled, turbine, fa (group-direct + FA 그룹풍), hgb
모두 features는 build_features_v2 + interactions 공통. cf(이용률) 예측 -> *용량.
"""
import functools
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.ensemble import HistGradientBoostingRegressor

from features import ROOT, build_features_v2, load_labels, load_raw
from metric import CAPACITY_KWH, TARGET_COLS, group_metric

FLOORS = {"kpx_group_1": 0.18, "kpx_group_2": 0.16, "kpx_group_3": 0.16}
LGB_BASE = dict(objective="l1", n_estimators=700, learning_rate=0.05, num_leaves=63,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
                min_child_samples=40, verbose=-1, n_jobs=6)
labels = load_labels()


def add_inter(X):
    inter = {}
    for ws, sn, cs in [("ld_ws50max", "ld_wd_sin", "ld_wd_cos"),
                       ("ld_ws117", "ld_wd_sin", "ld_wd_cos"),
                       ("gf_ws850", "gf_wd850_sin", "gf_wd850_cos")]:
        inter[f"{ws}_x_sin"] = X[ws] * X[sn]
        inter[f"{ws}_x_cos"] = X[ws] * X[cs]
    return pd.concat([X, pd.DataFrame(inter)], axis=1)


@functools.lru_cache(maxsize=2)
def feats(split):
    return add_inter(build_features_v2(split))


# ---------- FA 그룹풍 (info.xlsx 중심좌표 기반 그룹별 격자 가중풍) ----------
import re


def _dms(s):
    m = re.findall(r"(\d+)[^\d]*", str(s))
    return float(m[0]) + float(m[1]) / 60 + float(m[2]) / 3600


@functools.lru_cache(maxsize=1)
def group_centroids():
    raw = pd.read_excel(f"{ROOT}/info.xlsx", header=None)
    hdr = raw.index[raw.apply(lambda r: r.astype(str).str.contains("호기").any(), axis=1)][0]
    info = pd.read_excel(f"{ROOT}/info.xlsx", header=hdr)
    info = info.loc[:, ~info.columns.astype(str).str.startswith("Unnamed")].dropna(subset=["호기"])
    info["lat"] = info["좌표(Google)"].str.split("N").str[0].map(_dms)
    info["lon"] = info["좌표(Google)"].str.split("N").str[1].map(_dms)
    mk = info["제작사"].str.upper().str.contains("VESTAS", na=False)
    return {"kpx_group_1": info[mk].iloc[:6][["lat", "lon"]].mean(),
            "kpx_group_2": info[mk].iloc[6:12][["lat", "lon"]].mean(),
            "kpx_group_3": info[~mk][["lat", "lon"]].mean()}


@functools.lru_cache(maxsize=2)
def group_wind_features(split):
    cents = group_centroids()
    ldaps, _ = load_raw(split)
    u50 = (ldaps["heightAboveGround_50_50MUmax"] + ldaps["heightAboveGround_50_50MUmin"]) / 2
    v50 = (ldaps["heightAboveGround_50_50MVmax"] + ldaps["heightAboveGround_50_50MVmin"]) / 2
    ldaps = ldaps.assign(ws50max=np.hypot(ldaps["heightAboveGround_50_50MUmax"],
                                          ldaps["heightAboveGround_50_50MVmax"]), u50=u50, v50=v50)
    grid_pos = ldaps.groupby("grid_id")[["latitude", "longitude"]].first()
    out = {}
    for g, c in cents.items():
        d = np.sqrt(((grid_pos["latitude"] - c["lat"]) * 111) ** 2
                    + ((grid_pos["longitude"] - c["lon"]) * 88.5) ** 2)
        w = 1.0 / (d ** 2 + 0.25); w = w / w.sum()
        wser = ldaps["grid_id"].map(w)
        tmp = pd.DataFrame({"t": ldaps["forecast_kst_dtm"], "ws50max_w": ldaps["ws50max"] * wser,
                            "u_w": ldaps["u50"] * wser, "v_w": ldaps["v50"] * wser}).groupby("t").sum()
        gf_ = pd.DataFrame(index=tmp.index)
        gf_["grp_ws50max"] = tmp["ws50max_w"]
        gf_["grp_ws_cu"] = tmp["ws50max_w"] ** 3
        wd = (np.rad2deg(np.arctan2(-tmp["u_w"], -tmp["v_w"])) + 360) % 360
        gf_["grp_wd_sin"] = np.sin(np.deg2rad(wd)); gf_["grp_wd_cos"] = np.cos(np.deg2rad(wd))
        gf_["grp_ws_x_sin"] = gf_["grp_ws50max"] * gf_["grp_wd_sin"]
        gf_["grp_ws_x_cos"] = gf_["grp_ws50max"] * gf_["grp_wd_cos"]
        out[g] = gf_
    return out


# ---------- 스코어러 ----------
def _pp(p, g):
    p = p.rolling(3, center=True, min_periods=1).mean()
    return p.clip(lower=FLOORS[g] * CAPACITY_KWH[g], upper=CAPACITY_KWH[g])


def score(preds, val_start, val_end, k=1.0):
    nm, fi = [], []
    for g in TARGET_COLS:
        p = preds[g]; p = p[(p.index >= val_start) & (p.index <= val_end)]
        p = _pp(p * k, g)
        y = labels[g].dropna().reindex(p.index).dropna()
        a, b, _ = group_metric(y.values, p.reindex(y.index).values, CAPACITY_KWH[g])
        nm.append(a); fi.append(b)
    return 0.5 * (1 - np.mean(nm)) + 0.5 * np.mean(fi), 1 - np.mean(nm), np.mean(fi)


def bias_invariant_score(preds, val_start="2024-01-01 01:00:00", val_end="2025-01-01 00:00:00",
                         ks=None):
    """최적 균일스케일에서의 foldB (편향불변 정확도). 반환 (best_total, k, 1-nMAE, FICR)."""
    ks = ks if ks is not None else np.arange(0.80, 1.251, 0.01)
    best = (-1, 1.0, 0, 0)
    for k in ks:
        t, o, f = score(preds, val_start, val_end, k)
        if t > best[0]:
            best = (t, round(float(k), 3), o, f)
    return best


# ---------- 멤버 빌더 ----------
def _fit_predict(Xtr_sel, ytr, Xpred, params, seeds, cat=None):
    preds = [lgb.LGBMRegressor(**{**LGB_BASE, **(params or {})}, random_state=s)
             .fit(Xtr_sel, ytr, categorical_feature=cat or "auto").predict(Xpred) for s in seeds]
    return np.mean(preds, axis=0)


def group_direct(train_end, val_start, val_end, params=None, seeds=(42, 7), split="train",
                 with_fa=False, X=None):
    X = X if X is not None else feats(split)
    fa = group_wind_features(split) if with_fa else None
    out = {}
    for g in TARGET_COLS:
        y = labels[g].dropna()
        Xg = X.join(fa[g].reindex(X.index)) if with_fa else X
        idx = Xg.index.intersection(y.index)
        tr = idx[idx < train_end]
        vp = Xg.index[(Xg.index >= val_start) & (Xg.index <= val_end)]
        pr = _fit_predict(Xg.loc[tr], y.loc[tr] / CAPACITY_KWH[g], Xg.loc[vp], params, seeds)
        out[g] = pd.Series(np.clip(pr, 0, 1.15) * CAPACITY_KWH[g], index=vp)
    return out


def pooled(train_end, val_start, val_end, params=None, seeds=(42, 7), split="train",
           with_fa=False, recency=True, X=None):
    X = X if X is not None else feats(split)
    fa = group_wind_features(split) if with_fa else None
    rows = []
    for gi, g in enumerate(TARGET_COLS):
        y = labels[g].dropna()
        Xg = X.join(fa[g].reindex(X.index).rename(columns=lambda c: c)) if with_fa else X
        idx = Xg.index.intersection(y.index)
        Xr = Xg.loc[idx].copy(); Xr["group_id"] = gi
        w = pd.Series(np.where(idx < "2023-01-01", 0.5, 1.0) if recency else 1.0, index=idx)
        rows.append((Xr, y.loc[idx] / CAPACITY_KWH[g], w))
    Xp, yp, wp = (pd.concat(z) for z in zip(*rows))
    tr = Xp.index < train_end
    models = [lgb.LGBMRegressor(**{**LGB_BASE, **(params or {})}, random_state=s)
              .fit(Xp[tr], yp[tr], sample_weight=wp[tr], categorical_feature=["group_id"]) for s in seeds]
    out = {}
    for gi, g in enumerate(TARGET_COLS):
        Xg = X.join(fa[g].reindex(X.index)) if with_fa else X
        vp = Xg.index[(Xg.index >= val_start) & (Xg.index <= val_end)]
        Xv = Xg.loc[vp].copy(); Xv["group_id"] = gi
        pr = np.mean([m.predict(Xv) for m in models], axis=0)
        out[g] = pd.Series(np.clip(pr, 0, 1.15) * CAPACITY_KWH[g], index=vp)
    return out


def _turb_energy():
    vestas = pd.read_csv(f"{ROOT}/train/scada_vestas_train.csv", encoding="utf-8-sig", parse_dates=["kst_dtm"]).set_index("kst_dtm")
    unison = pd.read_csv(f"{ROOT}/train/scada_unison_train.csv", encoding="utf-8-sig", parse_dates=["kst_dtm"]).set_index("kst_dtm")
    specs = ([(0, "vestas", i, 3600.0, 600.0) for i in range(1, 7)]
             + [(1, "vestas", i, 3600.0, 600.0) for i in range(7, 13)]
             + [(2, "unison", i, 4200.0, 700.0) for i in range(1, 6)])
    TURB = {}
    for tid, (gidx, src, i, cap, pmax) in enumerate(specs):
        df = vestas if src == "vestas" else unison
        p = df[f"{src}_wtg{i:02d}_power_kw10m"].where(lambda s: (s >= 0) & (s <= pmax * 1.05))
        h = p.resample("h", label="right", closed="right").agg(["sum", "count"])
        TURB[tid] = (gidx, cap, h["sum"].where(h["count"] >= 6))
    return TURB


def turbine(train_end, val_start, val_end, params=None, seeds=(42, 7, 13), split="train",
            with_fa=False, X=None):
    X = X if X is not None else feats(split)
    fa = group_wind_features(split) if with_fa else None
    TURB = _turb_energy()
    GT = {0: range(0, 6), 1: range(6, 12), 2: range(12, 17)}
    rows = []
    for tid, (gidx, cap, energy) in TURB.items():
        e = energy.dropna()
        Xg = X.join(fa[TARGET_COLS[gidx]].reindex(X.index)) if with_fa else X
        idx = Xg.index.intersection(e.index)
        if len(idx) == 0:
            continue
        Xr = Xg.loc[idx].copy(); Xr["unit_id"] = tid; Xr["group_id"] = gidx
        rows.append((Xr, (e.loc[idx] / cap).clip(0, 1.2),
                     pd.Series(np.where(idx < "2023-01-01", 0.5, 1.0), index=idx), pd.Series(idx, index=idx)))
    Xpt, ypt, wpt, t_s = (pd.concat(z) for z in zip(*rows))
    trt = (t_s < train_end).values
    models = [lgb.LGBMRegressor(**{**LGB_BASE, **(params or {})}, random_state=sd)
              .fit(Xpt[trt], ypt[trt], sample_weight=wpt[trt], categorical_feature=["unit_id", "group_id"]) for sd in seeds]
    out = {}
    for gi, g in enumerate(TARGET_COLS):
        Xg = X.join(fa[g].reindex(X.index)) if with_fa else X
        vp = Xg.index[(Xg.index >= val_start) & (Xg.index <= val_end)]
        s = pd.Series(0.0, index=vp)
        for tid in GT[gi]:
            cap = TURB[tid][1]
            Xv = Xg.loc[vp].copy(); Xv["unit_id"] = tid; Xv["group_id"] = gi
            pr = np.mean([m.predict(Xv) for m in models], axis=0)
            s = s.add(pd.Series(np.clip(pr, 0, 1.2) * cap, index=vp), fill_value=0)
        out[g] = s.clip(0, CAPACITY_KWH[g])
    return out


def blend(members, weights):
    return {g: sum(w * m[g] for w, m in zip(weights, members)) for g in TARGET_COLS}


if __name__ == "__main__":
    import time
    VS, VE = "2024-01-01 01:00:00", "2025-01-01 00:00:00"
    t0 = time.time()
    for name, fn in [("group_direct", lambda: group_direct("2024-01-01 01:00:00", VS, VE)),
                     ("group_direct+FA", lambda: group_direct("2024-01-01 01:00:00", VS, VE, with_fa=True)),
                     ("turbine", lambda: turbine("2024-01-01 01:00:00", VS, VE)),
                     ("turbine+FA", lambda: turbine("2024-01-01 01:00:00", VS, VE, with_fa=True))]:
        p = fn()
        bi = bias_invariant_score(p)
        print(f"{name:20s} bias-inv foldB={bi[0]:.5f} @k={bi[1]}  (1-nMAE={bi[2]:.5f} FICR={bi[3]:.5f})  [{time.time()-t0:.0f}s]", flush=True)
