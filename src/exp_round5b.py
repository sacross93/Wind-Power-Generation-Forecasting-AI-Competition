"""5라운드 마무리 — 4멤버(LGB/MLP/TRF/PHYS) 합동 블렌드 가중 탐색.

지금까지 가중은 쌍(pair)으로만 튜닝했다 (NN은 LGB 대비, PHYS도 LGB 대비).
4멤버를 0.05 그리드로 합동 탐색하고 "양 폴드 모두 LGB 단독 이상" 제약을 유지한다.
물리 멤버 폴드 예측을 재생성해 parquet으로 저장(재사용 가능하게).
"""

import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from features import ROOT, build_features_v2, load_labels
from metric import CAPACITY_KWH, TARGET_COLS, group_metric

FOLDS = [("A", "2023-01-01 01:00:00", "2024-01-01 01:00:00"),
         ("B", "2024-01-01 01:00:00", "2026-01-01 01:00:00")]
labels = load_labels()

# ---------------- 물리 멤버 폴드 예측 재생성
print("물리 멤버 재생성...", flush=True)
X0 = build_features_v2("train")
inter = {}
for ws, sn, cs in [("ld_ws50max", "ld_wd_sin", "ld_wd_cos"), ("ld_ws117", "ld_wd_sin", "ld_wd_cos"),
                   ("gf_ws850", "gf_wd850_sin", "gf_wd850_cos")]:
    inter[f"{ws}_x_sin"] = X0[ws] * X0[sn]
    inter[f"{ws}_x_cos"] = X0[ws] * X0[cs]
X0 = pd.concat([X0, pd.DataFrame(inter)], axis=1)

vestas = pd.read_csv(f"{ROOT}/train/scada_vestas_train.csv", encoding="utf-8-sig",
                     parse_dates=["kst_dtm"]).set_index("kst_dtm")
unison = pd.read_csv(f"{ROOT}/train/scada_unison_train.csv", encoding="utf-8-sig",
                     parse_dates=["kst_dtm"]).set_index("kst_dtm")
ws_g = {
    "kpx_group_1": vestas[[f"vestas_wtg{i:02d}_ws" for i in range(1, 7)]].mean(axis=1),
    "kpx_group_2": vestas[[f"vestas_wtg{i:02d}_ws" for i in range(7, 13)]].mean(axis=1),
    "kpx_group_3": unison[[f"unison_wtg{i:02d}_ws" for i in range(1, 6)]].mean(axis=1),
}
ws_g = {g: s.resample("h", label="right", closed="right").mean() for g, s in ws_g.items()}
WS_P = dict(objective="l1", n_estimators=600, learning_rate=0.05, num_leaves=63,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.7, min_child_samples=40,
            verbose=-1, n_jobs=8)

rows = []
for gi, g in enumerate(TARGET_COLS):
    t = ws_g[g].dropna()
    idx = X0.index.intersection(t.index)
    Xg = X0.loc[idx].copy()
    Xg["group_id"] = gi
    rows.append((Xg, t.loc[idx], pd.Series(np.where(idx < "2023-01-01", 0.5, 1.0), index=idx),
                 pd.Series(gi, index=idx), pd.Series(idx, index=idx)))
Xw, yw, ww, gw, tw = (pd.concat(x) for x in zip(*rows))
rho = X0["air_density"]

phys_pf = {}
for f, s, e in FOLDS:
    tr = tw < s
    m = lgb.LGBMRegressor(**WS_P, random_state=42)
    m.fit(Xw[tr], yw[tr], sample_weight=ww[tr], categorical_feature=["group_id"])
    rho0 = float(rho[rho.index < s].mean())
    phys_pf[f] = {}
    for gi, g in enumerate(TARGET_COLS):
        t = ws_g[g].dropna()
        tr_idx = X0.index.intersection(t.index)
        tr_idx = tr_idx[tr_idx < s]
        ws_eff_tr = t.loc[tr_idx] * (rho.loc[tr_idx] / rho0) ** (1 / 3)
        cf_tr = (labels[g] / CAPACITY_KWH[g]).reindex(tr_idx)
        j = pd.DataFrame({"ws": ws_eff_tr, "cf": cf_tr}).dropna()
        bins = np.arange(0, 30.5, 0.5)
        pc = j.groupby(pd.cut(j["ws"], bins, labels=bins[:-1] + 0.25), observed=False)["cf"].median()
        pc = pc.astype(float).interpolate().fillna(0.0)
        va_mask = (tw >= s) & (tw < e) & (gw == gi)
        ws_hat = pd.Series(m.predict(Xw[va_mask]), index=tw[va_mask])
        ws_hat_eff = ws_hat * (rho.reindex(ws_hat.index) / rho0) ** (1 / 3)
        cf_hat = pd.Series(np.interp(ws_hat_eff, bins[:-1] + 0.25, pc.values), index=ws_hat.index)
        phys_pf[f][g] = (cf_hat * CAPACITY_KWH[g]).clip(0, CAPACITY_KWH[g])
pd.concat({f: pd.DataFrame(phys_pf[f]) for f in phys_pf}, names=["fold", "kst_dtm"]) \
    .to_parquet(f"{ROOT}/output/results/fold_preds_phys.parquet")

# ---------------- 4멤버 합동 탐색
lgbp = pd.read_parquet(f"{ROOT}/output/results/fold_preds_lgb.parquet")
nnp = pd.read_parquet(f"{ROOT}/output/results/fold_preds_nn.parquet")
members = {"LGB": {f: lgbp.loc[f] for f in ["A", "B"]},
           "MLP": {f: nnp.loc[("mlp", f)] for f in ["A", "B"]},
           "TRF": {f: nnp.loc[("trf", f)] for f in ["A", "B"]},
           "PHYS": {f: pd.DataFrame(phys_pf[f]) for f in ["A", "B"]}}


def post(df):
    fl = {"kpx_group_1": 0.18, "kpx_group_2": 0.16, "kpx_group_3": 0.16}
    return {g: df[g].rolling(3, center=True, min_periods=1).mean()
            .clip(lower=fl[g] * CAPACITY_KWH[g], upper=CAPACITY_KWH[g]) for g in TARGET_COLS}


def score(preds):
    nmaes, ficrs = [], []
    for g in TARGET_COLS:
        y = labels[g].dropna().reindex(preds[g].index).dropna()
        if len(y) == 0:
            continue
        nmae, ficr, _ = group_metric(y.values, preds[g].reindex(y.index).values, CAPACITY_KWH[g])
        nmaes.append(nmae); ficrs.append(ficr)
    return 0.5 * (1 - np.mean(nmaes)) + 0.5 * np.mean(ficrs)


base_ss = {f: score(post(members["LGB"][f])) for f in ["A", "B"]}
print(f"LGB 단독: A={base_ss['A']:.4f} B={base_ss['B']:.4f}", flush=True)

best = ((1.0, 0, 0, 0), (base_ss["A"] + base_ss["B"]) / 2, base_ss)
grid = np.arange(0.0, 0.35, 0.05)
for w_m in grid:
    for w_t in grid:
        for w_p in grid:
            w_l = 1 - w_m - w_t - w_p
            if w_l < 0.5:
                continue
            ss = {}
            for f in ["A", "B"]:
                idx = members["LGB"][f].index
                bl = (w_l * members["LGB"][f]
                      + w_m * members["MLP"][f].reindex(idx)
                      + w_t * members["TRF"][f].reindex(idx)
                      + w_p * members["PHYS"][f].reindex(idx))
                ss[f] = score(post(bl))
            avg = (ss["A"] + ss["B"]) / 2
            if avg > best[1] and ss["A"] >= base_ss["A"] and ss["B"] >= base_ss["B"]:
                best = ((round(w_l, 2), round(w_m, 2), round(w_t, 2), round(w_p, 2)), avg, ss)

print(f"최적 (LGB,MLP,TRF,PHYS)={best[0]} A={best[2]['A']:.4f} B={best[2]['B']:.4f} 평균={best[1]:.4f}", flush=True)
with open(f"{ROOT}/output/results/experiments_round5b.json", "w") as f:
    json.dump({"weights": best[0], "A": round(float(best[2]["A"]), 4), "B": round(float(best[2]["B"]), 4),
               "avg": round(float(best[1]), 4)}, f, ensure_ascii=False, indent=2)
print("saved -> experiments_round5b.json, fold_preds_phys.parquet", flush=True)
