"""3라운드 블렌드 (S4) — 저장된 폴드 예측(parquet) 조합, 순수 numpy 프로세스.

입력:
  fold_preds_lgb.parquet  (round2e: v2+inter, α블렌드 3시드, 현행 최고 구성)
  fold_preds_nn.parquet   (round3_nn: MLP, TRF)
출력: 최적 (LGB, MLP, TRF) 가중 (0.05 단위 심플렉스), 이중 폴드 평균 기준,
      "양 폴드 모두 LGB 단독 이상" 제약.
"""

import json

import numpy as np
import pandas as pd

from features import ROOT
from metric import CAPACITY_KWH, TARGET_COLS, group_metric
from features import load_labels

labels = load_labels()

lgbp = pd.read_parquet(f"{ROOT}/output/results/fold_preds_lgb.parquet")
nnp = pd.read_parquet(f"{ROOT}/output/results/fold_preds_nn.parquet")

members = {}
members["LGB"] = {f: lgbp.loc[f] for f in ["A", "B"]}
for m in ["mlp", "trf"]:
    members[m.upper()] = {f: nnp.loc[(m, f)] for f in ["A", "B"]}


def post(df):
    out = {}
    fl = {"kpx_group_1": 0.18, "kpx_group_2": 0.16, "kpx_group_3": 0.16}
    for g in TARGET_COLS:
        out[g] = df[g].rolling(3, center=True, min_periods=1).mean() \
            .clip(lower=fl[g] * CAPACITY_KWH[g], upper=CAPACITY_KWH[g])
    return out


def score(preds):
    nmaes, ficrs = [], []
    for g in TARGET_COLS:
        y = labels[g].dropna().reindex(preds[g].index).dropna()
        if len(y) == 0:
            continue
        nmae, ficr, _ = group_metric(y.values, preds[g].reindex(y.index).values, CAPACITY_KWH[g])
        nmaes.append(nmae); ficrs.append(ficr)
    return 0.5 * (1 - np.mean(nmaes)) + 0.5 * np.mean(ficrs)


solo = {}
for name, pf in members.items():
    ss = {f: round(float(score(post(pf[f]))), 4) for f in ["A", "B"]}
    solo[name] = ss
    print(f"[{name}] A={ss['A']:.4f} B={ss['B']:.4f} 평균={np.mean(list(ss.values())):.4f}", flush=True)

base_A, base_B = solo["LGB"]["A"], solo["LGB"]["B"]
best = ((1.0, 0.0, 0.0), (base_A + base_B) / 2, {"A": base_A, "B": base_B})
for w_l in np.arange(0.5, 1.001, 0.05):
    for w_m in np.arange(0.0, 1.001 - w_l + 1e-9, 0.05):
        w_t = 1 - w_l - w_m
        if w_t < -1e-9:
            continue
        ss = {}
        for f in ["A", "B"]:
            bl = (w_l * members["LGB"][f] + w_m * members["MLP"][f].reindex(members["LGB"][f].index)
                  + w_t * members["TRF"][f].reindex(members["LGB"][f].index))
            ss[f] = score(post(bl))
        avg = (ss["A"] + ss["B"]) / 2
        if avg > best[1] and ss["A"] >= base_A - 0.0005 and ss["B"] >= base_B - 0.0005:
            best = ((round(w_l, 2), round(w_m, 2), round(1 - w_l - w_m, 2)), avg, ss)

print(f"\n최적 가중 (LGB,MLP,TRF)={best[0]} A={best[2]['A']:.4f} B={best[2]['B']:.4f} 평균={best[1]:.4f}", flush=True)
out = {"solo": solo, "best_weights": best[0],
       "best": {"A": round(float(best[2]["A"]), 4), "B": round(float(best[2]["B"]), 4),
                "avg": round(float(best[1]), 4)}}
with open(f"{ROOT}/output/results/experiments_round3_blend.json", "w") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print("saved -> experiments_round3_blend.json", flush=True)
