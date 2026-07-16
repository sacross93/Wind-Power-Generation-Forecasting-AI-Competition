"""3라운드 신경망 파트 (torch 전용 프로세스).

exp_round3.py가 LightGBM(brew libomp)과 torch(자체 libomp)의 OpenMP 중복 로드로
데드락에 걸려(59분 CPU 0%) 프로세스를 분리했다. 이 스크립트는 lightgbm을 import하지 않는다.

산출: output/results/fold_preds_nn.parquet (MLP/TRF x fold A/B 예측)
평가는 순수 numpy(metric.py)로 수행. LGB와의 블렌드는 exp_round3_blend.py에서.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "6")

import json

import numpy as np
import pandas as pd
import torch

torch.set_num_threads(6)

from features import ROOT, build_features_v2, load_labels
from metric import CAPACITY_KWH, TARGET_COLS, group_metric
from nn_models import DayTransformer, MLPQuantile

SEEDS_NN = (42, 7)
FOLDS = [("A", "2023-01-01 01:00:00", "2024-01-01 01:00:00"),
         ("B", "2024-01-01 01:00:00", "2026-01-01 01:00:00")]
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

cf_by_group = {g: labels[g] / CAPACITY_KWH[g] for g in TARGET_COLS}
rows = []
for gi, g in enumerate(TARGET_COLS):
    y = cf_by_group[g].dropna()
    idx = X.index.intersection(y.index)
    Xg = X.loc[idx]
    rows.append((Xg, y.loc[idx], pd.Series(np.where(idx < "2023-01-01", 0.5, 1.0), index=idx),
                 pd.Series(gi, index=idx), pd.Series(idx, index=idx)))
Xp, yp, wp, gp, tp = (pd.concat(x) for x in zip(*rows))
feat_cols = list(Xp.columns)


def post(preds):
    fl = {"kpx_group_1": 0.18, "kpx_group_2": 0.16, "kpx_group_3": 0.16}
    return {g: preds[g].rolling(3, center=True, min_periods=1).mean()
            .clip(lower=fl[g] * CAPACITY_KWH[g], upper=CAPACITY_KWH[g]) for g in TARGET_COLS}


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


# ---------------- MLP
print("[S2] MLP quantile", flush=True)
mlp_preds = {}
for f, s, e in FOLDS:
    tr = (tp < s).values
    va = ((tp >= s) & (tp < e)).values
    ps = []
    for sd in SEEDS_NN:
        m = MLPQuantile(seed=sd).fit(Xp[feat_cols].values[tr].astype(np.float32),
                                     yp.values[tr].astype(np.float32),
                                     gp.values[tr], wp.values[tr])
        ps.append(m.predict(Xp[feat_cols].values[va].astype(np.float32), gp.values[va]))
        print(f"  fold{f} seed{sd} 완료", flush=True)
    pv = np.mean(ps, axis=0)
    mlp_preds[f] = {}
    for gi, g in enumerate(TARGET_COLS):
        mk = (gp[va] == gi).values
        mlp_preds[f][g] = pd.Series(np.clip(pv[mk] * CAPACITY_KWH[g], 0, CAPACITY_KWH[g]), index=tp[va][mk])
eval_dual("S2_MLP", {f: post(mlp_preds[f]) for f in mlp_preds})

# ---------------- DayTransformer
print("[S3] DayTransformer", flush=True)
hours = X.index
block_day = (hours - pd.Timedelta(hours=1)).floor("D")
pos = (((hours - pd.Timedelta(hours=1)) - block_day).total_seconds() // 3600).astype(int)
days_sorted = np.sort(block_day.unique())
day_ix = pd.Series(np.arange(len(days_sorted)), index=days_sorted)
Xmat = X[feat_cols].values.astype(np.float32)
D, F = len(days_sorted), len(feat_cols)
X_days = np.full((D, 24, F), np.nan, dtype=np.float32)
X_days[day_ix[block_day].values, pos] = Xmat

trf_preds = {}
for f, s, e in FOLDS:
    Xd_list, yd_list, gd_list, wd_list = [], [], [], []
    for gi, g in enumerate(TARGET_COLS):
        cf = cf_by_group[g].reindex(hours)
        y_days = np.full((D, 24), np.nan, dtype=np.float32)
        y_days[day_ix[block_day].values, pos] = cf.values.astype(np.float32)
        Xd_list.append(X_days)
        yd_list.append(y_days)
        gd_list.append(np.full(D, gi))
        wd_list.append(np.where(days_sorted < np.datetime64("2023-01-01"), 0.5, 1.0))
    Xd, yd = np.concatenate(Xd_list), np.concatenate(yd_list)
    gd, wd = np.concatenate(gd_list), np.concatenate(wd_list)
    day3 = np.tile(days_sorted, 3)
    s_d, e_d = np.datetime64(s[:10]), np.datetime64(e[:10])
    tr = (day3 < s_d) & ~np.isnan(yd).all(axis=1)
    va = (day3 >= s_d) & (day3 < e_d)
    ps = []
    for sd in SEEDS_NN:
        m = DayTransformer(seed=sd).fit(Xd[tr], yd[tr], gd[tr], wd[tr])
        ps.append(m.predict(Xd[va], gd[va]))
        print(f"  fold{f} seed{sd} 완료", flush=True)
    pv = np.mean(ps, axis=0)
    trf_preds[f] = {}
    va_days, va_g = day3[va], gd[va]
    for gi, g in enumerate(TARGET_COLS):
        mk = va_g == gi
        idx_full = pd.DatetimeIndex(np.repeat(va_days[mk], 24)) + pd.to_timedelta(
            np.tile(np.arange(24) + 1, int(mk.sum())), unit="h")
        ser = pd.Series(np.clip(pv[mk].reshape(-1) * CAPACITY_KWH[g], 0, CAPACITY_KWH[g]), index=idx_full)
        trf_preds[f][g] = ser.reindex(mlp_preds[f][g].index)
eval_dual("S3_Transformer", {f: post(trf_preds[f]) for f in trf_preds})

store = {}
for name, pf in [("mlp", mlp_preds), ("trf", trf_preds)]:
    store[name] = pd.concat({f: pd.DataFrame(pf[f]) for f in pf}, names=["fold", "kst_dtm"])
pd.concat(store, names=["model"]).to_parquet(f"{ROOT}/output/results/fold_preds_nn.parquet")

with open(f"{ROOT}/output/results/experiments_round3_nn.json", "w") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print("saved -> fold_preds_nn.parquet, experiments_round3_nn.json", flush=True)
