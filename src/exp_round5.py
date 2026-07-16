"""5라운드 — 역학적(물리 기반) 전처리.

S1의 교훈: "기존 피처의 결정론적 변환"은 정보를 추가하지 않는다. 물리 전처리가 이기려면
  (i) 트리가 배우기 어려운 함수 형태를 물리로 미리 펴 주거나 (MCP, 밀도보정)
  (ii) 오차 구조가 다른 모델을 만들어 블렌드 다양성을 얻어야 한다 (물리 2단계 멤버).

  P1. 풍향 섹터 MCP: 8섹터별 (SCADA 풍속 / NWP ws117) 중앙비율을 train에서 적합,
      보정 풍속 ws117_mcp와 그 3제곱을 피처로. 능선 지형의 방향별 가속/차단 반영.
  P2. 안정도 역학 피처: 시어지수 x 안정도, BLH x 시각, 온도역전 프록시.
  P3. 물리 2단계 멤버: NWP->풍속(LGBM, SCADA 지도) -> 밀도보정 경험 파워커브(그룹별) -> cf.
      단독 평가 후 메인과 블렌드 가중 탐색.
모든 검증: 이중 폴드 (A: 2023, B: 2024), 채택 기준 "양 폴드 개선".
"""

import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from features import ROOT, build_features_v2, load_labels
from metric import CAPACITY_KWH, TARGET_COLS, group_metric

SEEDS = (42, 7, 2026)
ALPHAS = [0.7, 0.8, 0.9]
FOLDS = [("A", "2023-01-01 01:00:00", "2024-01-01 01:00:00"),
         ("B", "2024-01-01 01:00:00", "2026-01-01 01:00:00")]
LGB_P = dict(objective="quantile", n_estimators=800, learning_rate=0.05, num_leaves=63,
             subsample=0.8, subsample_freq=1, colsample_bytree=0.7, min_child_samples=40,
             verbose=-1, n_jobs=8)
labels = load_labels()
results = {}

print("피처/실측 로드...", flush=True)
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
ws_farm = pd.concat(ws_g.values(), axis=1).mean(axis=1)

# NWP 풍향 (도)
wd_nwp = (np.rad2deg(np.arctan2(X0["ld_wd_sin"], X0["ld_wd_cos"])) + 360) % 360
SECTORS = np.arange(0, 361, 45)


def fit_mcp(train_end):
    """train_end 이전 자료로 섹터별 보정비율 적합 (리키지 차단)."""
    j = pd.DataFrame({"nwp": X0["ld_ws117"], "obs": ws_farm, "wd": wd_nwp}).dropna()
    j = j[j.index < train_end]
    j = j[j["nwp"] > 1.0]
    sec = pd.cut(j["wd"], SECTORS, include_lowest=True)
    ratio = (j["obs"] / j["nwp"]).groupby(sec, observed=True).median()
    return ratio


def apply_mcp(ratio):
    sec = pd.cut(wd_nwp, SECTORS, include_lowest=True)
    r = sec.map(ratio).astype(float).fillna(1.0)
    return X0["ld_ws117"] * r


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


def run_fold(X, s, e, alphas=ALPHAS, seeds=SEEDS):
    Xp, yp, wp, gp, tp = make_pooled(X)
    tr = tp < s
    va = (tp >= s) & (tp < e)
    acc = None
    for a in alphas:
        pv = np.mean([lgb.LGBMRegressor(**{**LGB_P, "alpha": a}, random_state=sd)
                      .fit(Xp[tr], yp[tr], sample_weight=wp[tr], categorical_feature=["group_id"])
                      .predict(Xp[va]) for sd in seeds], axis=0)
        acc = pv if acc is None else acc + pv
    pv = acc / len(alphas)
    preds = {}
    for gi, g in enumerate(TARGET_COLS):
        m = (gp[va] == gi).values
        preds[g] = pd.Series(np.clip(pv[m] * CAPACITY_KWH[g], 0, CAPACITY_KWH[g]), index=tp[va][m])
    return preds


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


print("\n[P0] 기준 (v2+inter, α블렌드 3시드)", flush=True)
base_pf = {f: run_fold(X0, s, e) for f, s, e in FOLDS}
eval_dual("P0_base", {f: post(base_pf[f]) for f in base_pf})

# ---------------- P1: MCP
print("[P1] 풍향 섹터 MCP 보정 풍속", flush=True)
pf = {}
for f, s, e in FOLDS:
    ratio = fit_mcp(s)  # 폴드 학습기간만 사용
    X1 = X0.copy()
    X1["ws117_mcp"] = apply_mcp(ratio)
    X1["ws117_mcp_cu"] = X1["ws117_mcp"] ** 3
    X1["rho_v3_mcp"] = X1["air_density"] * X1["ws117_mcp_cu"]
    pf[f] = run_fold(X1, s, e)
print("  섹터 비율 예시(fold B):", {str(k): round(v, 2) for k, v in fit_mcp("2024-01-01").items()}, flush=True)
eval_dual("P1_mcp", {f: post(pf[f]) for f in pf})

# ---------------- P2: 안정도 역학
print("[P2] 안정도 x 시어 역학 피처", flush=True)
X2 = X0.copy()
X2["shear_x_stab"] = X2["ld_shear_exp"] * X2["gf_stability"]
X2["blh_x_hour"] = X2["ld_etc_0_blh"] * X2["hour_cos"]
X2["inversion"] = (X2["gf_stability"] > 0).astype(float)  # 850hPa가 지상보다 따뜻 = 강한 안정
X2["ws_x_stab"] = X2["ld_ws117"] * X2["gf_stability"]
pf = {f: run_fold(X2, s, e) for f, s, e in FOLDS}
eval_dual("P2_stability", {f: post(pf[f]) for f in pf})

# ---------------- P3: 물리 2단계 멤버
print("[P3] 물리 2단계 멤버 (NWP->풍속->밀도보정 파워커브)", flush=True)
WS_P = dict(objective="l1", n_estimators=600, learning_rate=0.05, num_leaves=63,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.7, min_child_samples=40,
            verbose=-1, n_jobs=8)
phys_pf = {}
for f, s, e in FOLDS:
    # 스테이지 A: 그룹별 풍속 예측 (pooled)
    Xw, yw, ww, gw, tw = make_pooled_ws = (None,) * 5
    rows = []
    for gi, g in enumerate(TARGET_COLS):
        t = ws_g[g].dropna()
        idx = X0.index.intersection(t.index)
        Xg = X0.loc[idx].copy()
        Xg["group_id"] = gi
        rows.append((Xg, t.loc[idx], pd.Series(np.where(idx < "2023-01-01", 0.5, 1.0), index=idx),
                     pd.Series(gi, index=idx), pd.Series(idx, index=idx)))
    Xw, yw, ww, gw, tw = (pd.concat(x) for x in zip(*rows))
    tr = tw < s
    m = lgb.LGBMRegressor(**WS_P, random_state=42)
    m.fit(Xw[tr], yw[tr], sample_weight=ww[tr], categorical_feature=["group_id"])

    # 스테이지 B: 그룹별 경험 파워커브 (밀도보정 풍속 -> cf 중앙값, train만)
    rho = X0["air_density"]
    rho0 = float(rho[rho.index < s].mean())
    phys_pf[f] = {}
    for gi, g in enumerate(TARGET_COLS):
        t = ws_g[g].dropna()
        idx = X0.index.intersection(t.index)
        tr_idx = idx[idx < s]
        ws_eff_tr = t.loc[tr_idx] * (rho.loc[tr_idx] / rho0) ** (1 / 3)
        cf_tr = (labels[g] / CAPACITY_KWH[g]).reindex(tr_idx)
        j = pd.DataFrame({"ws": ws_eff_tr, "cf": cf_tr}).dropna()
        bins = np.arange(0, 30.5, 0.5)
        pc = j.groupby(pd.cut(j["ws"], bins, labels=bins[:-1] + 0.25), observed=False)["cf"].median()
        pc = pc.astype(float).interpolate().fillna(0.0)  # 결측 구간 보간
        # 검증기간: 예측 풍속 -> 파워커브
        va_mask = (tw >= s) & (tw < e) & (gw == gi)
        ws_hat = pd.Series(m.predict(Xw[va_mask]), index=tw[va_mask])
        ws_hat_eff = ws_hat * (rho.reindex(ws_hat.index) / rho0) ** (1 / 3)
        cf_hat = pd.Series(np.interp(ws_hat_eff, bins[:-1] + 0.25, pc.values), index=ws_hat.index)
        phys_pf[f][g] = (cf_hat * CAPACITY_KWH[g]).clip(0, CAPACITY_KWH[g])
eval_dual("P3_physical_solo", {f: post(phys_pf[f]) for f in phys_pf})

print("[P3b] 메인 + 물리 멤버 블렌드 탐색", flush=True)
best = (0.0, results["P0_base"]["avg"])
for w in np.arange(0.05, 0.45, 0.05):
    pf_b = {f: {g: (1 - w) * base_pf[f][g] + w * phys_pf[f][g].reindex(base_pf[f][g].index)
                for g in TARGET_COLS} for f in base_pf}
    avg = eval_dual(f"P3b_w{w:.2f}", {f: post(pf_b[f]) for f in pf_b})
    if avg > best[1]:
        best = (float(w), avg)
print(f"  -> 최적 물리 멤버 가중: {best[0]} (평균 {best[1]:.4f})", flush=True)
results["P3b_best_w"] = best[0]

with open(f"{ROOT}/output/results/experiments_round5.json", "w") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print("saved -> experiments_round5.json", flush=True)
