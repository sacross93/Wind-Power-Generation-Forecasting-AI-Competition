"""6라운드 마무리 — 클리닝된 LGB 폴드 예측 재생성 + 블렌드 재탐색.

L1a(가동률<0.95 학습 제외)를 반영한 LGB(α블렌드 3시드)의 폴드 A/B 예측을 저장하고,
TRF/PHYS(비클리닝 학습 — 다양성 멤버라 그대로)와의 블렌드 가중을 재탐색한다.
g3 외부피처(ext) 변형도 클리닝 적용해 재생성 -> 최종 v5 구성 확정.
"""

import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from features import ROOT, build_features_v2, load_labels
from metric import CAPACITY_KWH, TARGET_COLS, group_metric

SEEDS = (42, 7, 2026)
ALPHAS = [0.7, 0.8, 0.9]
FOLDS = [("A", "2023-01-01 01:00:00", "2024-01-01 01:00:00"),
         ("B", "2024-01-01 01:00:00", "2026-01-01 01:00:00")]
LGB_P = dict(objective="quantile", n_estimators=800, learning_rate=0.05, num_leaves=63,
             subsample=0.8, subsample_freq=1, colsample_bytree=0.7, min_child_samples=40,
             verbose=-1, n_jobs=8)
labels = load_labels()
results = {}

print("피처/가동률 준비...", flush=True)
X0 = build_features_v2("train")
inter = {}
for ws, sn, cs in [("ld_ws50max", "ld_wd_sin", "ld_wd_cos"), ("ld_ws117", "ld_wd_sin", "ld_wd_cos"),
                   ("gf_ws850", "gf_wd850_sin", "gf_wd850_cos")]:
    inter[f"{ws}_x_sin"] = X0[ws] * X0[sn]
    inter[f"{ws}_x_cos"] = X0[ws] * X0[cs]
X0 = pd.concat([X0, pd.DataFrame(inter)], axis=1)

ec = pd.read_csv(f"{ROOT}/external/ecmwf.csv", index_col=0, parse_dates=True)
ic = pd.read_csv(f"{ROOT}/external/icon.csv", index_col=0, parse_dates=True)
e5 = pd.DataFrame(index=ec.index)
e5["ic_ws120"] = ic["wind_speed_120m"] / 3.6
e5["ic_ws120_cu"] = e5["ic_ws120"] ** 3
e5["ec_ws100"] = ec["wind_speed_100m"] / 3.6
e5["ext_spread"] = e5["ic_ws120"] - e5["ec_ws100"]
e5["ic_gust"] = ic["wind_gusts_10m"] / 3.6
Xe = X0.join(e5.reindex(X0.index))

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


def make_pooled(X):
    rows = []
    for gi, g in enumerate(TARGET_COLS):
        y = labels[g].dropna()
        idx = X.index.intersection(y.index)
        w = pd.Series(np.where(idx < "2023-01-01", 0.5, 1.0), index=idx)
        w = w * (avail[g].reindex(idx).fillna(1.0) >= 0.95).astype(float)  # L1a 클리닝
        Xg = X.loc[idx].copy()
        Xg["group_id"] = gi
        rows.append((Xg, y.loc[idx] / CAPACITY_KWH[g], w, pd.Series(gi, index=idx), pd.Series(idx, index=idx)))
    return tuple(pd.concat(x) for x in zip(*rows))


def fold_preds(X):
    Xp, yp, wp, gp, tp = make_pooled(X)
    pf = {}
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
        pf[f] = {}
        for gi, g in enumerate(TARGET_COLS):
            m = (gp[va] == gi).values
            pf[f][g] = pd.Series(np.clip(pv[m] * CAPACITY_KWH[g], 0, CAPACITY_KWH[g]), index=tp[va][m])
    return pf


fl = {"kpx_group_1": 0.18, "kpx_group_2": 0.16, "kpx_group_3": 0.16}


def post(df_dict):
    return {g: df_dict[g].rolling(3, center=True, min_periods=1).mean()
            .clip(lower=fl[g] * CAPACITY_KWH[g], upper=CAPACITY_KWH[g]) for g in TARGET_COLS}


def score(preds):
    nm, fi = [], []
    for g in TARGET_COLS:
        y = labels[g].dropna().reindex(preds[g].index).dropna()
        if len(y) == 0:
            continue
        a, b, _ = group_metric(y.values, preds[g].reindex(y.index).values, CAPACITY_KWH[g])
        nm.append(a); fi.append(b)
    return 0.5 * (1 - np.mean(nm)) + 0.5 * np.mean(fi)


print("클리닝 LGB(base) 폴드 예측...", flush=True)
pf_base = fold_preds(X0)
print("클리닝 LGB(ext) 폴드 예측...", flush=True)
pf_ext = fold_preds(Xe)

# g3만 ext로 교체한 혼합 LGB
pf_lgb = {f: {g: (pf_ext[f][g] if g == "kpx_group_3" else pf_base[f][g]) for g in TARGET_COLS} for f in "AB"}
for tag, pf in [("clean_base", pf_base), ("clean_g3ext", pf_lgb)]:
    ss = {f: round(float(score(post(pf[f]))), 4) for f in "AB"}
    print(f"  [{tag}] A={ss['A']:.4f} B={ss['B']:.4f} 평균={np.mean(list(ss.values())):.4f}", flush=True)
    results[tag] = ss

pd.concat({f: pd.DataFrame(pf_lgb[f]) for f in pf_lgb}, names=["fold", "kst_dtm"]) \
    .to_parquet(f"{ROOT}/output/results/fold_preds_lgb_clean.parquet")

# 블렌드 재탐색 (TRF/PHYS 기존 폴드 예측)
nnp = pd.read_parquet(f"{ROOT}/output/results/fold_preds_nn.parquet")
php = pd.read_parquet(f"{ROOT}/output/results/fold_preds_phys.parquet")
base_ss = {f: score(post(pf_lgb[f])) for f in "AB"}
best = ((1.0, 0.0, 0.0), (base_ss["A"] + base_ss["B"]) / 2, base_ss)
for wt in np.arange(0.0, 0.35, 0.05):
    for wp_ in np.arange(0.0, 0.20, 0.05):
        wl = 1 - wt - wp_
        if wl < 0.5:
            continue
        ss = {}
        for f in "AB":
            idx = pf_lgb[f]["kpx_group_1"].index
            blend = {g: wl * pf_lgb[f][g]
                     + wt * nnp.loc[("trf", f)][g].reindex(pf_lgb[f][g].index)
                     + wp_ * php.loc[f][g].reindex(pf_lgb[f][g].index) for g in TARGET_COLS}
            ss[f] = score(post(blend))
        avg = (ss["A"] + ss["B"]) / 2
        if avg > best[1] and ss["A"] >= base_ss["A"] - 0.0005 and ss["B"] >= base_ss["B"] - 0.0005:
            best = ((round(wl, 2), round(wt, 2), round(wp_, 2)), avg, ss)
print(f"최적 (LGB,TRF,PHYS)={best[0]} A={best[2]['A']:.4f} B={best[2]['B']:.4f} 평균={best[1]:.4f}", flush=True)
results["blend"] = {"weights": best[0], "A": round(float(best[2]["A"]), 4),
                    "B": round(float(best[2]["B"]), 4), "avg": round(float(best[1]), 4)}

with open(f"{ROOT}/output/results/experiments_round6b.json", "w") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print("saved -> experiments_round6b.json", flush=True)
