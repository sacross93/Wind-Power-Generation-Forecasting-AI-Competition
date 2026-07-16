"""4라운드 후속 — 외부 피처의 '압축'과 '그룹 선택 적용' 검증.

X1(외부 19피처)은 전체적으로 마이너스였지만 그룹3만 개선됨.
가설: (a) 피처 수가 많아 적은 커버리지(10개월)에서 노이즈 분할 유발
      (b) UNISON(그룹3)은 제공 NWP와의 궁합이 상대적으로 나빠 외부 정보의 한계 효용이 큼

  X3. 압축 외부 피처 5개만 추가 (ic_ws120, ic_ws120_cu, ec_ws100, ext_spread, ic_gust)
  X4. X0/X1/X3 예측을 저장해 그룹별로 최적 소스 선택 (g1/g2=X0, g3=X1/X3 등)
"""

import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from features import ROOT, build_features_v2, load_labels
from metric import CAPACITY_KWH, TARGET_COLS, group_metric

SEEDS = (42, 7)
LGB_P = dict(objective="quantile", alpha=0.8, n_estimators=800, learning_rate=0.05, num_leaves=63,
             subsample=0.8, subsample_freq=1, colsample_bytree=0.7, min_child_samples=40,
             verbose=-1, n_jobs=6)
labels = load_labels()
results = {}

ec = pd.read_csv(f"{ROOT}/external/ecmwf.csv", index_col=0, parse_dates=True)
ic = pd.read_csv(f"{ROOT}/external/icon.csv", index_col=0, parse_dates=True)

print("피처 생성...", flush=True)
Xv2 = build_features_v2("train")
inter = {}
for ws, sn, cs in [("ld_ws50max", "ld_wd_sin", "ld_wd_cos"), ("ld_ws117", "ld_wd_sin", "ld_wd_cos"),
                   ("gf_ws850", "gf_wd850_sin", "gf_wd850_cos")]:
    inter[f"{ws}_x_sin"] = Xv2[ws] * Xv2[sn]
    inter[f"{ws}_x_cos"] = Xv2[ws] * Xv2[cs]
Xv2 = pd.concat([Xv2, pd.DataFrame(inter)], axis=1)

ext5 = pd.DataFrame(index=ec.index)
ext5["ic_ws120"] = ic["wind_speed_120m"] / 3.6
ext5["ic_ws120_cu"] = ext5["ic_ws120"] ** 3
ext5["ec_ws100"] = ec["wind_speed_100m"] / 3.6
ext5["ext_spread"] = ext5["ic_ws120"] - ext5["ec_ws100"]
ext5["ic_gust"] = ic["wind_gusts_10m"] / 3.6
X_c = Xv2.join(ext5.reindex(Xv2.index))

QUARTERS = [("2024-01-01 01:00:00", "2024-04-01 01:00:00"), ("2024-04-01 01:00:00", "2024-07-01 01:00:00"),
            ("2024-07-01 01:00:00", "2024-10-01 01:00:00"), ("2024-10-01 01:00:00", "2025-01-01 00:00:01")]


def make_pooled(X):
    rows = []
    for gi, g in enumerate(TARGET_COLS):
        y = labels[g].dropna()
        idx = X.index.intersection(y.index)
        Xg = X.loc[idx].copy()
        Xg["group_id"] = gi
        rows.append((Xg, y.loc[idx] / CAPACITY_KWH[g],
                     pd.Series(np.where(idx < "2023-01-01", 0.5, 1.0), index=idx),
                     pd.Series(gi, index=idx), pd.Series(idx, index=idx)))
    return tuple(pd.concat(x) for x in zip(*rows))


def quarterly_cv(X):
    Xp, yp, wp, gp, tp = make_pooled(X)
    parts = {g: [] for g in TARGET_COLS}
    for qs, qe in QUARTERS:
        va = (tp >= qs) & (tp < qe)
        tr = ~va
        pv = np.mean([lgb.LGBMRegressor(**LGB_P, random_state=sd)
                      .fit(Xp[tr], yp[tr], sample_weight=wp[tr], categorical_feature=["group_id"])
                      .predict(Xp[va]) for sd in SEEDS], axis=0)
        for gi, g in enumerate(TARGET_COLS):
            m = (gp[va] == gi).values
            parts[g].append(pd.Series(np.clip(pv[m] * CAPACITY_KWH[g], 0, CAPACITY_KWH[g]), index=tp[va][m]))
    return {g: pd.concat(parts[g]).sort_index() for g in TARGET_COLS}


def post(preds):
    fl = {"kpx_group_1": 0.18, "kpx_group_2": 0.16, "kpx_group_3": 0.16}
    return {g: preds[g].rolling(3, center=True, min_periods=1).mean()
            .clip(lower=fl[g] * CAPACITY_KWH[g], upper=CAPACITY_KWH[g]) for g in TARGET_COLS}


def score_2024(tag, preds):
    nmaes, ficrs, det = [], [], {}
    for g in TARGET_COLS:
        y = labels[g].dropna().reindex(preds[g].index).dropna()
        nmae, ficr, _ = group_metric(y.values, preds[g].reindex(y.index).values, CAPACITY_KWH[g])
        nmaes.append(nmae); ficrs.append(ficr)
        det[g] = (round(float(nmae), 4), round(float(ficr), 4))
    s = 0.5 * (1 - np.mean(nmaes)) + 0.5 * np.mean(ficrs)
    print(f"  [{tag}] 2024CV={s:.4f} {det}", flush=True)
    results[tag] = {"score": round(float(s), 4), "by_group": {g: d for g, d in det.items()}}
    return s


print("[X0] 기준 재계산 + 저장", flush=True)
p0 = quarterly_cv(Xv2)
score_2024("X0_base", post(p0))
print("[X3] 압축 외부 5피처", flush=True)
p3 = quarterly_cv(X_c)
score_2024("X3_ext_compact", post(p3))

print("[X4] 그룹별 선택 (g3만 외부 적용)", flush=True)
mix = {g: (p3[g] if g == "kpx_group_3" else p0[g]) for g in TARGET_COLS}
score_2024("X4_g3_only_ext", post(mix))

pd.concat({"X0": pd.DataFrame(p0), "X3": pd.DataFrame(p3)}, names=["variant", "kst_dtm"]) \
    .to_parquet(f"{ROOT}/output/results/round4b_preds.parquet")
with open(f"{ROOT}/output/results/experiments_round4b.json", "w") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print("saved -> output/results/experiments_round4b.json", flush=True)
