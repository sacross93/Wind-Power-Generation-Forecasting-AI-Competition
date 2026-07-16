"""3차 제출 2/3 — 신경망 테스트 예측 (torch 전용 프로세스).

MLP(3시드) + DayTransformer(3시드), 전체 학습 데이터로 학습 -> 2025 예측.
출력: output/results/test_preds_nn.csv (mlp_*, trf_* 컬럼)
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "6")

import numpy as np
import pandas as pd
import torch

torch.set_num_threads(6)

from features import ROOT, build_features_v2, load_labels
from metric import CAPACITY_KWH, TARGET_COLS
from nn_models import DayTransformer, MLPQuantile

SEEDS = (42, 7, 2026)
labels = load_labels()


def add_inter(X):
    inter = {}
    for ws, sn, cs in [("ld_ws50max", "ld_wd_sin", "ld_wd_cos"), ("ld_ws117", "ld_wd_sin", "ld_wd_cos"),
                       ("gf_ws850", "gf_wd850_sin", "gf_wd850_cos")]:
        inter[f"{ws}_x_sin"] = X[ws] * X[sn]
        inter[f"{ws}_x_cos"] = X[ws] * X[cs]
    return pd.concat([X, pd.DataFrame(inter)], axis=1)


print("피처 생성...", flush=True)
Xtr = add_inter(build_features_v2("train"))
Xte = add_inter(build_features_v2("test"))
feat_cols = list(Xtr.columns)

cf = {g: labels[g] / CAPACITY_KWH[g] for g in TARGET_COLS}
rows = []
for gi, g in enumerate(TARGET_COLS):
    y = cf[g].dropna()
    idx = Xtr.index.intersection(y.index)
    rows.append((Xtr.loc[idx], y.loc[idx], pd.Series(np.where(idx < "2023-01-01", 0.5, 1.0), index=idx),
                 pd.Series(gi, index=idx), pd.Series(idx, index=idx)))
Xp, yp, wp, gp, tp = (pd.concat(x) for x in zip(*rows))

out = pd.DataFrame(index=Xte.index)

# ---------------- MLP
print("[MLP] 학습/예측", flush=True)
mlp_models = [MLPQuantile(seed=sd).fit(Xp[feat_cols].values.astype(np.float32),
                                       yp.values.astype(np.float32), gp.values, wp.values)
              for sd in SEEDS]
for gi, g in enumerate(TARGET_COLS):
    pv = np.mean([m.predict(Xte[feat_cols].values.astype(np.float32), np.full(len(Xte), gi))
                  for m in mlp_models], axis=0)
    out[f"mlp_{g}"] = np.clip(pv * CAPACITY_KWH[g], 0, CAPACITY_KWH[g])
print("  MLP 완료", flush=True)


# ---------------- DayTransformer
def to_days(X):
    hours = X.index
    bd = (hours - pd.Timedelta(hours=1)).floor("D")
    pos = (((hours - pd.Timedelta(hours=1)) - bd).total_seconds() // 3600).astype(int)
    ds = np.sort(bd.unique())
    dix = pd.Series(np.arange(len(ds)), index=ds)
    M = np.full((len(ds), 24, len(feat_cols)), np.nan, dtype=np.float32)
    M[dix[bd].values, pos] = X[feat_cols].values.astype(np.float32)
    return M, ds


print("[TRF] 학습/예측", flush=True)
Xd_tr, days_tr = to_days(Xtr)
Xd_te, days_te = to_days(Xte)
D = len(days_tr)
Xd_list, yd_list, gd_list, wd_list = [], [], [], []
hours = Xtr.index
bd = (hours - pd.Timedelta(hours=1)).floor("D")
pos = (((hours - pd.Timedelta(hours=1)) - bd).total_seconds() // 3600).astype(int)
dix = pd.Series(np.arange(D), index=days_tr)
for gi, g in enumerate(TARGET_COLS):
    yv = cf[g].reindex(hours)
    yd = np.full((D, 24), np.nan, dtype=np.float32)
    yd[dix[bd].values, pos] = yv.values.astype(np.float32)
    Xd_list.append(Xd_tr)
    yd_list.append(yd)
    gd_list.append(np.full(D, gi))
    wd_list.append(np.where(days_tr < np.datetime64("2023-01-01"), 0.5, 1.0))
Xd, yd = np.concatenate(Xd_list), np.concatenate(yd_list)
gd, wd = np.concatenate(gd_list), np.concatenate(wd_list)
keep = ~np.isnan(yd).all(axis=1)

trf_models = [DayTransformer(seed=sd).fit(Xd[keep], yd[keep], gd[keep], wd[keep]) for sd in SEEDS]
for gi, g in enumerate(TARGET_COLS):
    pv = np.mean([m.predict(Xd_te, np.full(len(days_te), gi)) for m in trf_models], axis=0)  # (D,24)
    idx_full = pd.DatetimeIndex(np.repeat(days_te, 24)) + pd.to_timedelta(
        np.tile(np.arange(24) + 1, len(days_te)), unit="h")
    ser = pd.Series(np.clip(pv.reshape(-1) * CAPACITY_KWH[g], 0, CAPACITY_KWH[g]), index=idx_full)
    out[f"trf_{g}"] = ser.reindex(Xte.index).values
print("  TRF 완료", flush=True)

out.to_csv(f"{ROOT}/output/results/test_preds_nn.csv")
print("saved -> output/results/test_preds_nn.csv", flush=True)
