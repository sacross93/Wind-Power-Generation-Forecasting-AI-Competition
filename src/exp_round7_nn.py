"""7라운드 NN — Transformer 용량/학습 확대 (torch 전용 프로세스).

TRF는 블렌드 가중 0.20의 2대 멤버인데 단독 점수(0.5907)에 개선 여지가 크다.
  T1. 기존 (d128, 2층, epochs 120) — 재현 기준
  T2. d192, 3층, epochs 200, patience 20
  T3. T2 + 클리닝 day-weight (그룹별 가동률>=0.95인 시간 비율을 날 가중으로)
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
from nn_models import DayTransformer

SEEDS = (42, 7)
FOLDS = [("A", "2023-01-01 01:00:00", "2024-01-01 01:00:00"),
         ("B", "2024-01-01 01:00:00", "2026-01-01 01:00:00")]
labels = load_labels()
results = {}

print("피처/가동률 준비...", flush=True)
X = build_features_v2("train")
inter = {}
for ws, sn, cs in [("ld_ws50max", "ld_wd_sin", "ld_wd_cos"), ("ld_ws117", "ld_wd_sin", "ld_wd_cos"),
                   ("gf_ws850", "gf_wd850_sin", "gf_wd850_cos")]:
    inter[f"{ws}_x_sin"] = X[ws] * X[sn]
    inter[f"{ws}_x_cos"] = X[ws] * X[cs]
X = pd.concat([X, pd.DataFrame(inter)], axis=1)
feat_cols = list(X.columns)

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

cf = {g: labels[g] / CAPACITY_KWH[g] for g in TARGET_COLS}
hours = X.index
bd = (hours - pd.Timedelta(hours=1)).floor("D")
pos = (((hours - pd.Timedelta(hours=1)) - bd).total_seconds() // 3600).astype(int)
days = np.sort(bd.unique())
dix = pd.Series(np.arange(len(days)), index=days)
D, F = len(days), len(feat_cols)
X_days = np.full((D, 24, F), np.nan, dtype=np.float32)
X_days[dix[bd].values, pos] = X[feat_cols].values.astype(np.float32)

fl = {"kpx_group_1": 0.18, "kpx_group_2": 0.16, "kpx_group_3": 0.16}


def eval_dual(tag, pf):
    ss = {}
    for f, preds in pf.items():
        nm, fi = [], []
        for g in TARGET_COLS:
            p = preds[g].rolling(3, center=True, min_periods=1).mean() \
                .clip(lower=fl[g] * CAPACITY_KWH[g], upper=CAPACITY_KWH[g])
            y = labels[g].dropna().reindex(p.index).dropna()
            a, b, _ = group_metric(y.values, p.reindex(y.index).values, CAPACITY_KWH[g])
            nm.append(a); fi.append(b)
        ss[f] = round(0.5 * (1 - np.mean(nm)) + 0.5 * np.mean(fi), 4)
    avg = float(np.mean(list(ss.values())))
    print(f"  [{tag}] A={ss['A']:.4f} B={ss['B']:.4f} 평균={avg:.4f}", flush=True)
    results[tag] = {**ss, "avg": round(avg, 4)}
    return avg


def run_trf(cfg, clean_weight=False, tag=""):
    pf = {}
    for f, s, e in FOLDS:
        Xd_l, yd_l, gd_l, wd_l = [], [], [], []
        for gi, g in enumerate(TARGET_COLS):
            yv = cf[g].reindex(hours)
            yd = np.full((D, 24), np.nan, dtype=np.float32)
            yd[dix[bd].values, pos] = yv.values.astype(np.float32)
            w_day = np.where(days < np.datetime64("2023-01-01"), 0.5, 1.0)
            if clean_weight:
                a_h = avail[g].reindex(hours).fillna(1.0)
                a_day = np.ones(D)
                tmp = pd.Series((a_h >= 0.95).astype(float).values, index=hours).groupby(bd).mean()
                a_day[dix[tmp.index].values] = tmp.values
                w_day = w_day * a_day
            Xd_l.append(X_days); yd_l.append(yd); gd_l.append(np.full(D, gi)); wd_l.append(w_day)
        Xd, yd = np.concatenate(Xd_l), np.concatenate(yd_l)
        gd, wd = np.concatenate(gd_l), np.concatenate(wd_l)
        day3 = np.tile(days, 3)
        s_d, e_d = np.datetime64(s[:10]), np.datetime64(e[:10])
        tr = (day3 < s_d) & ~np.isnan(yd).all(axis=1) & (wd > 0.05)
        va = (day3 >= s_d) & (day3 < e_d)
        ps = []
        for sd in SEEDS:
            m = DayTransformer(seed=sd, **cfg).fit(Xd[tr], yd[tr], gd[tr], wd[tr])
            ps.append(m.predict(Xd[va], gd[va]))
            print(f"    fold{f} seed{sd} 완료", flush=True)
        pv = np.mean(ps, axis=0)
        pf[f] = {}
        va_days, va_g = day3[va], gd[va]
        for gi, g in enumerate(TARGET_COLS):
            mk = va_g == gi
            idx_full = pd.DatetimeIndex(np.repeat(va_days[mk], 24)) + pd.to_timedelta(
                np.tile(np.arange(24) + 1, int(mk.sum())), unit="h")
            pf[f][g] = pd.Series(np.clip(pv[mk].reshape(-1) * CAPACITY_KWH[g], 0, CAPACITY_KWH[g]),
                                 index=idx_full)
    eval_dual(tag, pf)
    return pf


print("[T1] 기존 구성 재현", flush=True)
run_trf({}, tag="T1_base")
print("[T2] d192/3층/epochs200", flush=True)
pf_t2 = run_trf(dict(d_model=192, layers=3, epochs=200, patience=20), tag="T2_larger")
print("[T3] T2 + 클리닝 day-weight", flush=True)
pf_t3 = run_trf(dict(d_model=192, layers=3, epochs=200, patience=20), clean_weight=True, tag="T3_larger_clean")

best_tag = max(["T1_base", "T2_larger", "T3_larger_clean"], key=lambda t: results[t]["avg"])
results["best"] = best_tag
if best_tag != "T1_base":
    pf_best = pf_t2 if best_tag == "T2_larger" else pf_t3
    pd.concat({f: pd.DataFrame(pf_best[f]) for f in pf_best}, names=["fold", "kst_dtm"]) \
        .to_parquet(f"{ROOT}/output/results/fold_preds_trf_v2.parquet")
with open(f"{ROOT}/output/results/experiments_round7_nn.json", "w") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print(f"best={best_tag}, saved -> experiments_round7_nn.json", flush=True)
