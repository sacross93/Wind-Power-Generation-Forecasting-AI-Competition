"""데이터 서브셋 ablation + LGBM 파라미터 다양성 앙상블 (경량: 2시드, n_jobs=4).

질문 (사용자 제안):
  A1. 기준 (v2+상호작용 전체, α=0.8)
  A2. LDAPS 피처만 / A3. GFS 피처만  -> 소스별 기여도
  A4. 학습기간: 최근 1년 / 2년 / 전체(2022 가중 0.5)  -> 데이터 양 vs 최신성 재확인
  A5. 계절 분리: 겨울(11~3월) 전용 + 비겨울 전용 vs 통합
  A6. LGBM 파라미터 다양성 4종 평균 (leaves/lr/depth 다양화) — "lightgbm 앙상블"
"""

import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from features import ROOT, build_features_v2, load_labels
from metric import CAPACITY_KWH, TARGET_COLS, group_metric

SEEDS = (42, 7)
FOLDS = [("A", "2023-01-01 01:00:00", "2024-01-01 01:00:00"),
         ("B", "2024-01-01 01:00:00", "2026-01-01 01:00:00")]
BASE_P = dict(objective="quantile", alpha=0.8, n_estimators=800, learning_rate=0.05,
              num_leaves=63, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
              min_child_samples=40, verbose=-1, n_jobs=4)
labels = load_labels()
results = {}

print("피처 생성...", flush=True)
X = build_features_v2("train")
inter = {}
for ws, sn, cs in [("ld_ws50max", "ld_wd_sin", "ld_wd_cos"), ("ld_ws117", "ld_wd_sin", "ld_wd_cos"),
                   ("gf_ws850", "gf_wd850_sin", "gf_wd850_cos")]:
    inter[f"{ws}_x_sin"] = X[ws] * X[sn]
    inter[f"{ws}_x_cos"] = X[ws] * X[cs]
X = pd.concat([X, pd.DataFrame(inter)], axis=1)

TIME_COLS = ["hour", "month", "doy_sin", "doy_cos", "hour_sin", "hour_cos"]
LD_COLS = [c for c in X.columns if c.startswith(("ld_", "air_", "rho_", "icing"))] + TIME_COLS
GF_COLS = [c for c in X.columns if c.startswith("gf_")] + TIME_COLS

rows = []
for gi, g in enumerate(TARGET_COLS):
    y = labels[g].dropna()
    idx = X.index.intersection(y.index)
    Xg = X.loc[idx].copy()
    Xg["group_id"] = gi
    rows.append((Xg, y.loc[idx] / CAPACITY_KWH[g],
                 pd.Series(np.where(idx < "2023-01-01", 0.5, 1.0), index=idx),
                 pd.Series(gi, index=idx), pd.Series(idx, index=idx)))
Xp, yp, wp, gp, tp = (pd.concat(x) for x in zip(*rows))


def post(preds):
    fl = {"kpx_group_1": 0.18, "kpx_group_2": 0.16, "kpx_group_3": 0.16}
    return {g: preds[g].rolling(3, center=True, min_periods=1).mean()
            .clip(lower=fl[g] * CAPACITY_KWH[g], upper=CAPACITY_KWH[g]) for g in TARGET_COLS}


def to_preds(pv, va):
    preds = {}
    for gi, g in enumerate(TARGET_COLS):
        m = (gp[va] == gi).values
        preds[g] = pd.Series(np.clip(pv[m] * CAPACITY_KWH[g], 0, CAPACITY_KWH[g]), index=tp[va][m])
    return preds


def eval_dual(tag, pf):
    ss = {}
    for f, preds in pf.items():
        nmaes, ficrs = [], []
        for g in TARGET_COLS:
            y = labels[g].dropna().reindex(preds[g].index).dropna()
            if len(y) == 0:
                continue
            nmae, ficr, _ = group_metric(y.values, preds[g].reindex(y.index).values, CAPACITY_KWH[g])
            nmaes.append(nmae); ficrs.append(ficr)
        ss[f] = round(0.5 * (1 - np.mean(nmaes)) + 0.5 * np.mean(ficrs), 4)
    avg = float(np.mean(list(ss.values())))
    print(f"  [{tag}] A={ss['A']:.4f} B={ss['B']:.4f} 평균={avg:.4f}", flush=True)
    results[tag] = {**ss, "avg": round(avg, 4)}
    return avg


def run(cols=None, train_filter=None, params_list=None, season_split=False):
    pf = {}
    for f, s, e in FOLDS:
        tr = (tp < s)
        if train_filter:
            tr &= train_filter(tp, s)
        va = (tp >= s) & (tp < e)
        Xin = Xp if cols is None else Xp[cols + ["group_id"]]
        plist = params_list or [BASE_P]
        if season_split:
            winter_m = tp.dt.month.isin([11, 12, 1, 2, 3])
            pv = np.zeros(va.sum())
            for is_w in [True, False]:
                tr_s = tr & (winter_m == is_w)
                va_s_mask = (winter_m[va] == is_w).values
                pvs = np.mean([lgb.LGBMRegressor(**{**p, "random_state": sd})
                               .fit(Xin[tr_s], yp[tr_s], sample_weight=wp[tr_s], categorical_feature=["group_id"])
                               .predict(Xin[va][va_s_mask]) for sd in SEEDS for p in plist], axis=0)
                pv[va_s_mask] = pvs
        else:
            pv = np.mean([lgb.LGBMRegressor(**{**p, "random_state": sd})
                          .fit(Xin[tr], yp[tr], sample_weight=wp[tr], categorical_feature=["group_id"])
                          .predict(Xin[va]) for sd in SEEDS for p in plist], axis=0)
        pf[f] = to_preds(pv, va)
    return pf


print("\n[A1] 기준 (전체 피처)", flush=True)
eval_dual("A1_full", {f: post(p) for f, p in run().items()})

print("[A2] LDAPS만 / [A3] GFS만", flush=True)
eval_dual("A2_ldaps_only", {f: post(p) for f, p in run(cols=LD_COLS).items()})
eval_dual("A3_gfs_only", {f: post(p) for f, p in run(cols=GF_COLS).items()})

print("[A4] 학습기간 (최근 1년 / 2년 / 전체)", flush=True)
eval_dual("A4_last1y", {f: post(p) for f, p in run(
    train_filter=lambda t, s: t >= (pd.Timestamp(s) - pd.DateOffset(years=1))).items()})
eval_dual("A4_last2y", {f: post(p) for f, p in run(
    train_filter=lambda t, s: t >= (pd.Timestamp(s) - pd.DateOffset(years=2))).items()})

print("[A5] 계절 분리 (겨울/비겨울 전용 모델)", flush=True)
eval_dual("A5_season_split", {f: post(p) for f, p in run(season_split=True).items()})

print("[A6] LGBM 파라미터 다양성 앙상블 (4종)", flush=True)
PLIST = [
    BASE_P,
    {**BASE_P, "num_leaves": 31, "learning_rate": 0.08, "n_estimators": 700},
    {**BASE_P, "num_leaves": 127, "min_child_samples": 80, "colsample_bytree": 0.5},
    {**BASE_P, "max_depth": 7, "num_leaves": 100, "subsample": 0.7},
]
eval_dual("A6_param_ens", {f: post(p) for f, p in run(params_list=PLIST).items()})

with open(f"{ROOT}/output/results/experiments_ablation.json", "w") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print("saved -> output/results/experiments_ablation.json", flush=True)
