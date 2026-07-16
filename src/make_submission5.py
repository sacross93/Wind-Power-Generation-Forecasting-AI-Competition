"""5차 제출 (1/2) — 클리닝 LGB 테스트 예측 + TRF(기존)와 블렌드 -> submission_v5.csv.

v4와의 차이 (round6/6b 검증):
  - 학습 라벨 클리닝: 가동률<0.95 시간 학습 제외 (fold A +0.005 수준 개선)
  - 블렌드: LGB 0.80 + TRF 0.20 (클리닝 LGB 기준 재탐색 결과 PHYS 탈락)
  - g3 외부피처 유지 (분기 CV +0.0058, LB에서 v4 최고로 확인)
TRF는 기존 테스트 예측(test_preds_nn.csv) 재사용 — 변화 변수를 '클리닝'으로 한정.
"""

import numpy as np
import pandas as pd
import lightgbm as lgb

from features import ROOT, build_features_v2, load_labels
from metric import CAPACITY_KWH, TARGET_COLS

SEEDS = (42, 7, 2026, 555, 91)
ALPHAS = [0.7, 0.8, 0.9]
W_LGB, W_TRF = 0.80, 0.20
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

pred = {}
for variant, Xtr, Xte in [("base", Xtr_b, Xte_b), ("ext", Xtr_e, Xte_e)]:
    rows_X, rows_y, rows_w = [], [], []
    for gi, g in enumerate(TARGET_COLS):
        y = labels[g].dropna()
        idx = Xtr.index.intersection(y.index)
        w = np.where(idx < "2023-01-01", 0.5, 1.0)
        w = w * (avail[g].reindex(idx).fillna(1.0) >= 0.95).astype(float)
        Xg = Xtr.loc[idx].copy()
        Xg["group_id"] = gi
        rows_X.append(Xg)
        rows_y.append(y.loc[idx] / CAPACITY_KWH[g])
        rows_w.append(pd.Series(w, index=idx))
    Xp, yp, wp = pd.concat(rows_X), pd.concat(rows_y), pd.concat(rows_w)
    keep = wp > 0
    Xp, yp, wp = Xp[keep], yp[keep], wp[keep]
    print(f"[{variant}] 학습 {len(Xp)}행 (클리닝 후)", flush=True)
    models = [lgb.LGBMRegressor(**LGB_P, alpha=a, random_state=sd)
              .fit(Xp, yp, sample_weight=wp, categorical_feature=["group_id"])
              for a in ALPHAS for sd in SEEDS]
    for gi, g in enumerate(TARGET_COLS):
        Xt = Xte.copy()
        Xt["group_id"] = gi
        Xt = Xt[Xp.columns]
        pv = np.mean([m.predict(Xt) for m in models], axis=0)
        pred[f"{variant}_{g}"] = pd.Series(np.clip(pv * CAPACITY_KWH[g], 0, CAPACITY_KWH[g]), index=Xte_b.index)
        print(f"  {variant} {g} 완료", flush=True)

nnp = pd.read_csv(f"{ROOT}/output/results/test_preds_nn.csv", index_col=0, parse_dates=True)
sub = pd.read_csv(f"{ROOT}/sample_submission.csv", encoding="utf-8-sig", parse_dates=["forecast_kst_dtm"])
for g in TARGET_COLS:
    base = pred[("ext_" if g == "kpx_group_3" else "base_") + g]
    p = W_LGB * base + W_TRF * nnp[f"trf_{g}"]
    p = p.rolling(3, center=True, min_periods=1).mean()
    p = p.clip(lower=FLOORS[g] * CAPACITY_KWH[g], upper=CAPACITY_KWH[g])
    sub[g] = p.reindex(sub["forecast_kst_dtm"]).values
assert sub[TARGET_COLS].isna().sum().sum() == 0
sub.to_csv(f"{ROOT}/output/submission_v5.csv", index=False, encoding="utf-8-sig")
print(f"submission_v5.csv 저장 (평균 이용률 "
      f"{ {g: round(float((sub[g]/CAPACITY_KWH[g]).mean()),3) for g in TARGET_COLS} })", flush=True)
