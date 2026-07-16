"""6차 제출 — v5 + E24(2024전용 외부 풀강도 모델) 8% 블렌드.

레시피 (round7 검증):
  0.72 x LGB(클리닝, α블렌드x5시드, g3=ext) + 0.08 x E24 + 0.20 x TRF(기존)
  후처리: 3h 스무딩 -> floor -> 클리핑
컴포넌트 테스트 예측을 test_preds_v6_components.csv 로 저장 (후속 가중 재조정용).
"""

import numpy as np
import pandas as pd
import lightgbm as lgb

from features import ROOT, build_features_v2, load_labels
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


def add_ext(X):
    ec = pd.read_csv(f"{ROOT}/external/ecmwf.csv", index_col=0, parse_dates=True)
    ic = pd.read_csv(f"{ROOT}/external/icon.csv", index_col=0, parse_dates=True)
    e = pd.DataFrame(index=ec.index)
    e["ic_ws120"] = ic["wind_speed_120m"] / 3.6
    e["ic_ws120_cu"] = e["ic_ws120"] ** 3
    e["ec_ws100"] = ec["wind_speed_100m"] / 3.6
    e["ext_spread"] = e["ic_ws120"] - e["ec_ws100"]
    e["ic_gust"] = ic["wind_gusts_10m"] / 3.6
    return X.join(e.reindex(X.index))


print("피처/가동률 준비...", flush=True)
Xtr_b = add_inter(build_features_v2("train"))
Xte_b = add_inter(build_features_v2("test"))
Xtr_e = add_ext(Xtr_b)
Xte_e = add_ext(Xte_b)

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


def train_predict(Xtr, Xte, only_2024=False, tag=""):
    rows_X, rows_y, rows_w = [], [], []
    for gi, g in enumerate(TARGET_COLS):
        y = labels[g].dropna()
        idx = Xtr.index.intersection(y.index)
        w = np.where(idx < "2023-01-01", 0.5, 1.0)
        w = w * (avail[g].reindex(idx).fillna(1.0) >= 0.95).astype(float)
        if only_2024:
            w = w * (idx >= "2024-01-01").astype(float)
        Xg = Xtr.loc[idx].copy()
        Xg["group_id"] = gi
        rows_X.append(Xg); rows_y.append(y.loc[idx] / CAPACITY_KWH[g]); rows_w.append(pd.Series(w, index=idx))
    Xp, yp, wp = pd.concat(rows_X), pd.concat(rows_y), pd.concat(rows_w)
    keep = wp > 0
    Xp, yp, wp = Xp[keep], yp[keep], wp[keep]
    print(f"[{tag}] 학습 {len(Xp)}행", flush=True)
    models = [lgb.LGBMRegressor(**LGB_P, alpha=a, random_state=sd)
              .fit(Xp, yp, sample_weight=wp, categorical_feature=["group_id"])
              for a in ALPHAS for sd in SEEDS]
    out = {}
    for gi, g in enumerate(TARGET_COLS):
        Xt = Xte.copy()
        Xt["group_id"] = gi
        pv = np.mean([m.predict(Xt[Xp.columns]) for m in models], axis=0)
        out[g] = pd.Series(np.clip(pv * CAPACITY_KWH[g], 0, CAPACITY_KWH[g]), index=Xte.index)
    return out


pred_base = train_predict(Xtr_b, Xte_b, tag="clean_base")
pred_ext = train_predict(Xtr_e, Xte_e, tag="clean_ext")
pred_e24 = train_predict(Xtr_e, Xte_e, only_2024=True, tag="e24")

comp = pd.DataFrame(index=Xte_b.index)
for g in TARGET_COLS:
    comp[f"lgbmix_{g}"] = pred_ext[g] if g == "kpx_group_3" else pred_base[g]
    comp[f"e24_{g}"] = pred_e24[g]
comp.to_csv(f"{ROOT}/output/results/test_preds_v6_components.csv")

nnp = pd.read_csv(f"{ROOT}/output/results/test_preds_nn.csv", index_col=0, parse_dates=True)
sub = pd.read_csv(f"{ROOT}/sample_submission.csv", encoding="utf-8-sig", parse_dates=["forecast_kst_dtm"])
for g in TARGET_COLS:
    p = 0.72 * comp[f"lgbmix_{g}"] + 0.08 * comp[f"e24_{g}"] + 0.20 * nnp[f"trf_{g}"]
    p = p.rolling(3, center=True, min_periods=1).mean()
    p = p.clip(lower=FLOORS[g] * CAPACITY_KWH[g], upper=CAPACITY_KWH[g])
    sub[g] = p.reindex(sub["forecast_kst_dtm"]).values
assert sub[TARGET_COLS].isna().sum().sum() == 0
sub.to_csv(f"{ROOT}/output/submission_v6.csv", index=False, encoding="utf-8-sig")
print(f"submission_v6.csv 저장 (평균 이용률 "
      f"{ {g: round(float((sub[g]/CAPACITY_KWH[g]).mean()),3) for g in TARGET_COLS} })", flush=True)
