"""4라운드 — 외부 공개 예보(ECMWF/ICON, D-2 발령) 피처 검증.

배경 (docs/07): 사전 설명회 녹취 확인 결과 외부 공개 데이터 허용.
상위권과의 갭 후보 1순위 = 멀티모델 NWP 앙상블.

검증 설계:
  - 외부 피처는 2024-01부터만 존재 (Open-Meteo 아카이브 한계).
    ablation A4에서 "최근 1년 학습 = 전체 학습" 확인 -> 2024 학습으로 충분히 배울 수 있음.
  - 2024 분기별 CV: 학습 = (2022~2024) - 해당 분기, 검증 = 해당 분기.
    4분기 예측을 이어붙여 2024 전체 공식 점수 산출 -> 기존 fold B(0.6454)와 직접 비교 가능.
  - 시간 정렬: Open-Meteo는 정시 순간값, 라벨은 (h-1,h] 구간 에너지.
    SCADA 실측 풍속과의 상관으로 shift 0 vs +1h 중 좋은 쪽 채택.
"""

import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from features import ROOT, build_features_v2, load_labels
from metric import CAPACITY_KWH, TARGET_COLS, group_metric

SEEDS = (42, 7)
ALPHAS_SCREEN = [0.8]
ALPHAS_FULL = [0.7, 0.8, 0.9]
LGB_P = dict(objective="quantile", n_estimators=800, learning_rate=0.05, num_leaves=63,
             subsample=0.8, subsample_freq=1, colsample_bytree=0.7, min_child_samples=40,
             verbose=-1, n_jobs=6)
labels = load_labels()
results = {}

# ---------------- 외부 피처 로드/정렬
ec = pd.read_csv(f"{ROOT}/external/ecmwf.csv", index_col=0, parse_dates=True)
ic = pd.read_csv(f"{ROOT}/external/icon.csv", index_col=0, parse_dates=True)

vestas = pd.read_csv(f"{ROOT}/train/scada_vestas_train.csv", encoding="utf-8-sig",
                     parse_dates=["kst_dtm"]).set_index("kst_dtm")
farm_ws = vestas.filter(like="_ws").mean(axis=1).resample("h", label="right", closed="right").mean()
for shift in [0, 1]:
    c = ic["wind_speed_120m"].shift(shift).div(3.6).corr(farm_ws)
    print(f"ICON ws120 shift+{shift}h vs SCADA 상관: {c:.4f}", flush=True)
SHIFT = 1 if (ic["wind_speed_120m"].shift(1).div(3.6).corr(farm_ws)
              > ic["wind_speed_120m"].div(3.6).corr(farm_ws)) else 0
print(f"채택 shift: +{SHIFT}h", flush=True)


def build_ext():
    X = pd.DataFrame(index=ec.index)
    X["ec_ws100"] = ec["wind_speed_100m"] / 3.6
    X["ec_wd_sin"] = np.sin(np.deg2rad(ec["wind_direction_100m"]))
    X["ec_wd_cos"] = np.cos(np.deg2rad(ec["wind_direction_100m"]))
    X["ec_t2m"] = ec["temperature_2m"]
    X["ic_ws120"] = ic["wind_speed_120m"] / 3.6
    X["ic_ws180"] = ic["wind_speed_180m"] / 3.6
    X["ic_wd_sin"] = np.sin(np.deg2rad(ic["wind_direction_120m"]))
    X["ic_wd_cos"] = np.cos(np.deg2rad(ic["wind_direction_120m"]))
    X["ic_gust"] = ic["wind_gusts_10m"] / 3.6
    X["ic_t2m"] = ic["temperature_2m"]
    X["ec_ws100_cu"] = X["ec_ws100"] ** 3
    X["ic_ws120_cu"] = X["ic_ws120"] ** 3
    X["ext_spread"] = X["ic_ws120"] - X["ec_ws100"]
    for c in ["ec_ws100", "ic_ws120"]:
        X[f"{c}_roll3"] = X[c].rolling(3, center=True, min_periods=1).mean()
        X[f"{c}_ramp"] = X[c].diff()
    return X.shift(SHIFT)


print("피처 생성...", flush=True)
Xv2 = build_features_v2("train")
inter = {}
for ws, sn, cs in [("ld_ws50max", "ld_wd_sin", "ld_wd_cos"), ("ld_ws117", "ld_wd_sin", "ld_wd_cos"),
                   ("gf_ws850", "gf_wd850_sin", "gf_wd850_cos")]:
    inter[f"{ws}_x_sin"] = Xv2[ws] * Xv2[sn]
    inter[f"{ws}_x_cos"] = Xv2[ws] * Xv2[cs]
Xv2 = pd.concat([Xv2, pd.DataFrame(inter)], axis=1)

Xext = build_ext()
X_all = Xv2.join(Xext.reindex(Xv2.index))  # 교차모델 상호작용
X_all["ic_minus_ld"] = X_all["ic_ws120"] - X_all["ld_ws117"]
X_all["ec_minus_gf"] = X_all["ec_ws100"] - X_all["gf_ws850"]
print(f"피처: v2+inter {Xv2.shape[1]} -> +ext {X_all.shape[1]}", flush=True)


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


QUARTERS = [("2024-01-01 01:00:00", "2024-04-01 01:00:00"), ("2024-04-01 01:00:00", "2024-07-01 01:00:00"),
            ("2024-07-01 01:00:00", "2024-10-01 01:00:00"), ("2024-10-01 01:00:00", "2025-01-01 00:00:01")]


def quarterly_cv(X, alphas, seeds):
    Xp, yp, wp, gp, tp = make_pooled(X)
    parts = {g: [] for g in TARGET_COLS}
    for qs, qe in QUARTERS:
        va = (tp >= qs) & (tp < qe)
        tr = ~va & (tp < "2025-01-01 00:00:01")
        acc = None
        for a in alphas:
            pv = np.mean([lgb.LGBMRegressor(**{**LGB_P, "alpha": a}, random_state=sd)
                          .fit(Xp[tr], yp[tr], sample_weight=wp[tr], categorical_feature=["group_id"])
                          .predict(Xp[va]) for sd in seeds], axis=0)
            acc = pv if acc is None else acc + pv
        pv = acc / len(alphas)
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
        det[g] = f"{nmae:.3f}/{ficr:.3f}"
    s = 0.5 * (1 - np.mean(nmaes)) + 0.5 * np.mean(ficrs)
    print(f"  [{tag}] 2024CV={s:.4f} (1-NMAE={1-np.mean(nmaes):.4f}, FICR={np.mean(ficrs):.4f}) {det}", flush=True)
    results[tag] = {"score_2024cv": round(float(s), 4), "one_minus_nmae": round(float(1 - np.mean(nmaes)), 4),
                    "ficr": round(float(np.mean(ficrs)), 4)}
    return s


print("\n[X0] 기준 (외부 피처 없음, 분기 CV, α=0.8 x 2시드)", flush=True)
score_2024("X0_base", post(quarterly_cv(Xv2, ALPHAS_SCREEN, SEEDS)))

print("[X1] + 외부 피처 (ECMWF+ICON)", flush=True)
score_2024("X1_ext", post(quarterly_cv(X_all, ALPHAS_SCREEN, SEEDS)))

if results["X1_ext"]["score_2024cv"] > results["X0_base"]["score_2024cv"]:
    print("[X2] 외부 피처 + α블렌드 {0.7,0.8,0.9} x 3시드 (최종 후보 측정)", flush=True)
    score_2024("X2_ext_full", post(quarterly_cv(X_all, ALPHAS_FULL, (42, 7, 2026))))
    print("[X2b] 기준 + α블렌드 (동일 조건 비교)", flush=True)
    score_2024("X2b_base_full", post(quarterly_cv(Xv2, ALPHAS_FULL, (42, 7, 2026))))

results["shift"] = SHIFT
with open(f"{ROOT}/output/results/experiments_round4.json", "w") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print("saved -> output/results/experiments_round4.json", flush=True)
