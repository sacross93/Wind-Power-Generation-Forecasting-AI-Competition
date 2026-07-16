"""7라운드 — 외부피처 풀강도 활용 + 클리닝 물리 멤버.

  E24. 외부피처는 2024년부터만 존재 -> 2022~24 통합 학습에서는 희석된다.
       "2024년만으로 학습한 외부피처 풀강도 모델"을 만들어 메인과 블렌드.
       검증: 2024 분기별 CV (외부피처 검증의 유일한 프로토콜), 분기별 방향 일관성 확인.
  PH2. 물리 멤버의 파워커브를 클리닝(가동률>=0.95) 라벨로 재적합.
       오염 라벨로 적합된 커브는 낮게 눌려 있었다 -> 재적합 후 폴드 재평가.
"""

import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from features import ROOT, build_features_v2, load_labels
from metric import CAPACITY_KWH, TARGET_COLS, group_metric

SEEDS = (42, 7)
ALPHAS = [0.7, 0.8, 0.9]
LGB_P = dict(objective="quantile", n_estimators=800, learning_rate=0.05, num_leaves=63,
             subsample=0.8, subsample_freq=1, colsample_bytree=0.7, min_child_samples=40,
             verbose=-1, n_jobs=8)
labels = load_labels()
results = {}

print("피처/가동률/외부 준비...", flush=True)
X0 = build_features_v2("train")
inter = {}
for ws, sn, cs in [("ld_ws50max", "ld_wd_sin", "ld_wd_cos"), ("ld_ws117", "ld_wd_sin", "ld_wd_cos"),
                   ("gf_ws850", "gf_wd850_sin", "gf_wd850_cos")]:
    inter[f"{ws}_x_sin"] = X0[ws] * X0[sn]
    inter[f"{ws}_x_cos"] = X0[ws] * X0[cs]
X0 = pd.concat([X0, pd.DataFrame(inter)], axis=1)
ec = pd.read_csv(f"{ROOT}/external/ecmwf.csv", index_col=0, parse_dates=True)
ic = pd.read_csv(f"{ROOT}/external/icon.csv", index_col=0, parse_dates=True)
e5 = pd.DataFrame(index=ec.index)
e5["ic_ws120"] = ic["wind_speed_120m"] / 3.6
e5["ic_ws120_cu"] = e5["ic_ws120"] ** 3
e5["ec_ws100"] = ec["wind_speed_100m"] / 3.6
e5["ext_spread"] = e5["ic_ws120"] - e5["ec_ws100"]
e5["ic_gust"] = ic["wind_gusts_10m"] / 3.6
Xe = X0.join(e5.reindex(X0.index))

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
avail, ws_g = {}, {}
for g, ts in GT.items():
    fr, wss = [], []
    for src, i in ts:
        df = vestas if src == "vestas" else unison
        ok = (df[f"{src}_wtg{i:02d}_power_kw10m"] > 5) | (df[f"{src}_wtg{i:02d}_ws"] < 4.0)
        fr.append(ok.astype(float))
        wss.append(df[f"{src}_wtg{i:02d}_ws"])
    avail[g] = pd.concat(fr, axis=1).mean(axis=1).resample("h", label="right", closed="right").mean()
    ws_g[g] = pd.concat(wss, axis=1).mean(axis=1).resample("h", label="right", closed="right").mean()


def make_pooled(X, clean=True):
    rows = []
    for gi, g in enumerate(TARGET_COLS):
        y = labels[g].dropna()
        idx = X.index.intersection(y.index)
        w = pd.Series(np.where(idx < "2023-01-01", 0.5, 1.0), index=idx)
        if clean:
            w = w * (avail[g].reindex(idx).fillna(1.0) >= 0.95).astype(float)
        Xg = X.loc[idx].copy()
        Xg["group_id"] = gi
        rows.append((Xg, y.loc[idx] / CAPACITY_KWH[g], w, pd.Series(gi, index=idx), pd.Series(idx, index=idx)))
    return tuple(pd.concat(x) for x in zip(*rows))


fl = {"kpx_group_1": 0.18, "kpx_group_2": 0.16, "kpx_group_3": 0.16}


def post(d):
    return {g: d[g].rolling(3, center=True, min_periods=1).mean()
            .clip(lower=fl[g] * CAPACITY_KWH[g], upper=CAPACITY_KWH[g]) for g in TARGET_COLS}


def score(preds):
    nm, fi = [], []
    for g in TARGET_COLS:
        y = labels[g].dropna().reindex(preds[g].index).dropna()
        if len(y) == 0:
            continue
        a, b, _ = group_metric(y.values, preds[g].reindex(y.index).values, CAPACITY_KWH[g])
        nm.append(a); fi.append(b)
    return 0.5 * (1 - np.mean(nm)) + 0.5 * np.mean(fi)


QUARTERS = [("2024-01-01 01:00:00", "2024-04-01 01:00:00"), ("2024-04-01 01:00:00", "2024-07-01 01:00:00"),
            ("2024-07-01 01:00:00", "2024-10-01 01:00:00"), ("2024-10-01 01:00:00", "2025-01-01 00:00:01")]


def quarterly_preds(X, train_2024_only=False):
    Xp, yp, wp, gp, tp = make_pooled(X)
    parts = {g: [] for g in TARGET_COLS}
    for qs, qe in QUARTERS:
        va = (tp >= qs) & (tp < qe)
        tr = ~va & (wp > 0)
        if train_2024_only:
            tr &= tp >= "2024-01-01"
        acc = None
        for a in ALPHAS:
            pv = np.mean([lgb.LGBMRegressor(**{**LGB_P, "alpha": a}, random_state=sd)
                          .fit(Xp[tr], yp[tr], sample_weight=wp[tr], categorical_feature=["group_id"])
                          .predict(Xp[va]) for sd in SEEDS], axis=0)
            acc = pv if acc is None else acc + pv
        pv = acc / len(ALPHAS)
        for gi, g in enumerate(TARGET_COLS):
            m = (gp[va] == gi).values
            parts[g].append(pd.Series(np.clip(pv[m] * CAPACITY_KWH[g], 0, CAPACITY_KWH[g]), index=tp[va][m]))
    return {g: pd.concat(parts[g]).sort_index() for g in TARGET_COLS}


print("\n[E24] 메인(클리닝, 2022-24, g3ext) 분기 CV...", flush=True)
main_b = quarterly_preds(X0)
main_e = quarterly_preds(Xe)
main = {g: (main_e[g] if g == "kpx_group_3" else main_b[g]) for g in TARGET_COLS}
print(f"  main: {score(post(main)):.4f}", flush=True)
results["main_2024cv"] = round(float(score(post(main))), 4)

print("[E24] 2024전용 외부 풀강도 모델 분기 CV...", flush=True)
e24 = quarterly_preds(Xe, train_2024_only=True)
print(f"  e24 단독: {score(post(e24)):.4f}", flush=True)
results["e24_solo_2024cv"] = round(float(score(post(e24))), 4)

for w in [0.1, 0.2, 0.3]:
    bl = {g: (1 - w) * main[g] + w * e24[g].reindex(main[g].index) for g in TARGET_COLS}
    s = score(post(bl))
    print(f"  블렌드 w_e24={w}: {s:.4f}", flush=True)
    results[f"blend_e24_{w}"] = round(float(s), 4)

# g3만 블렌드
for w in [0.2, 0.3]:
    bl = {g: ((1 - w) * main[g] + w * e24[g].reindex(main[g].index)) if g == "kpx_group_3" else main[g]
          for g in TARGET_COLS}
    s = score(post(bl))
    print(f"  g3만 w_e24={w}: {s:.4f}", flush=True)
    results[f"blend_e24_g3only_{w}"] = round(float(s), 4)

# ---------------- PH2: 클리닝 파워커브 물리 멤버 (폴드 프로토콜)
print("\n[PH2] 클리닝 파워커브 물리 멤버 (폴드 A/B)", flush=True)
FOLDS = [("A", "2023-01-01 01:00:00", "2024-01-01 01:00:00"),
         ("B", "2024-01-01 01:00:00", "2026-01-01 01:00:00")]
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
        tr_idx = tr_idx[(tr_idx < s)]
        tr_idx = tr_idx[avail[g].reindex(tr_idx).fillna(1.0) >= 0.95]  # 클리닝된 커브
        ws_eff = t.loc[tr_idx] * (rho.loc[tr_idx] / rho0) ** (1 / 3)
        cf = (labels[g] / CAPACITY_KWH[g]).reindex(tr_idx)
        j = pd.DataFrame({"ws": ws_eff, "cf": cf}).dropna()
        bins = np.arange(0, 30.5, 0.5)
        pc = j.groupby(pd.cut(j["ws"], bins, labels=bins[:-1] + 0.25), observed=False)["cf"].median()
        pc = pc.astype(float).interpolate().fillna(0.0)
        va_mask = (tw >= s) & (tw < e) & (gw == gi)
        ws_hat = pd.Series(m.predict(Xw[va_mask]), index=tw[va_mask])
        ws_hat_eff = ws_hat * (rho.reindex(ws_hat.index) / rho0) ** (1 / 3)
        phys_pf[f][g] = (pd.Series(np.interp(ws_hat_eff, bins[:-1] + 0.25, pc.values),
                                   index=ws_hat.index).clip(0, 1) * CAPACITY_KWH[g])
pd.concat({f: pd.DataFrame(phys_pf[f]) for f in phys_pf}, names=["fold", "kst_dtm"]) \
    .to_parquet(f"{ROOT}/output/results/fold_preds_phys_clean.parquet")

lgbc = pd.read_parquet(f"{ROOT}/output/results/fold_preds_lgb_clean.parquet")
nnp = pd.read_parquet(f"{ROOT}/output/results/fold_preds_nn.parquet")
for f in "AB":
    s0 = score(post({g: phys_pf[f][g] for g in TARGET_COLS}))
    print(f"  fold{f} 물리(클린) 단독: {s0:.4f}", flush=True)
base_ss = {}
for f in "AB":
    idx = lgbc.loc[f].index
    bl0 = {g: 0.8 * lgbc.loc[f][g] + 0.2 * nnp.loc[("trf", f)][g].reindex(idx) for g in TARGET_COLS}
    base_ss[f] = score(post(bl0))
print(f"  현행 v5 구성: A={base_ss['A']:.4f} B={base_ss['B']:.4f}", flush=True)
for wp_ in [0.05, 0.10]:
    ss = {}
    for f in "AB":
        idx = lgbc.loc[f].index
        bl1 = {g: (0.8 - wp_) * lgbc.loc[f][g] + 0.2 * nnp.loc[("trf", f)][g].reindex(idx)
               + wp_ * phys_pf[f][g].reindex(idx) for g in TARGET_COLS}
        ss[f] = score(post(bl1))
    print(f"  +물리클린 w={wp_}: A={ss['A']:.4f} B={ss['B']:.4f} 평균={(ss['A']+ss['B'])/2:.4f}", flush=True)
    results[f"ph2_w{wp_}"] = {f: round(float(v), 4) for f, v in ss.items()}

with open(f"{ROOT}/output/results/experiments_round7.json", "w") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print("saved -> experiments_round7.json", flush=True)
