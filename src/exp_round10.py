"""10라운드 — 추가 피처 3묶음 (감사 피처 관점 검증 통과분, 제공 데이터만).

규정 준수 features_v2 위에 추가. 검증: fold A(그룹1,2만) + fold B(전체) — docs/13 수정 반영.
채택 기준: fold B 개선 (fold A는 그룹3 0건 문제로 참고만, g1/g2 확인용).

  G1. GFS 500hPa 종관 신호: gh500 3h경향, ws500, 850->500 시어크기, t850-t500 감률
  G2. 16격자 풍향 원형분산: LDAPS 50m 풍향의 원형분산(1-|평균벡터|) — 전선/유동 무질서
  G3. LDAPS 복사 채널: NDNSW/NDNLW/SWDIR/SWDIF/hcc/mcc — 열적 일주기 변조
  G4. 채택분 조합
"""

import json
import numpy as np
import pandas as pd
import lightgbm as lgb

from features import ROOT, build_features_v2, load_labels, load_raw
from metric import CAPACITY_KWH, TARGET_COLS, group_metric

SEEDS = (42, 7)
ALPHAS = [0.7, 0.8, 0.9]
LGB_P = dict(objective="quantile", n_estimators=800, learning_rate=0.05, num_leaves=63,
             subsample=0.8, subsample_freq=1, colsample_bytree=0.7, min_child_samples=40,
             verbose=-1, n_jobs=8)
VAL = "2024-01-01 01:00:00"
labels = load_labels()
results = {}

print("기본 피처...", flush=True)
X0 = build_features_v2("train")
inter = {}
for ws, sn, cs in [("ld_ws50max", "ld_wd_sin", "ld_wd_cos"), ("ld_ws117", "ld_wd_sin", "ld_wd_cos"),
                   ("gf_ws850", "gf_wd850_sin", "gf_wd850_cos")]:
    inter[f"{ws}_x_sin"] = X0[ws] * X0[sn]
    inter[f"{ws}_x_cos"] = X0[ws] * X0[cs]
X0 = pd.concat([X0, pd.DataFrame(inter)], axis=1)

ldaps, gfs = load_raw("train")
block = (X0.index - pd.Timedelta(hours=1)).floor("D")

# G1: GFS 500hPa 종관
gf = gfs.copy()
g500 = gf.groupby("forecast_kst_dtm").agg(
    gh500=("isobaricInhPa_500_gh", "mean"), t500=("isobaricInhPa_500_t", "mean"),
    u500=("isobaricInhPa_500_u", "mean"), v500=("isobaricInhPa_500_v", "mean"),
    t850=("isobaricInhPa_850_t", "mean"), t700=("isobaricInhPa_700_t", "mean"))
G1 = pd.DataFrame(index=g500.index)
G1["gf_ws500"] = np.hypot(g500["u500"], g500["v500"])
G1["gf_lapse_85"] = g500["t850"] - g500["t500"]  # 감률(불안정도)
G1["gf_lapse_87"] = g500["t850"] - g500["t700"]
G1["gf_gh500_trend3"] = g500["gh500"].groupby(block).diff(3)  # 블록 내 3h 경향
G1["gf_shear_850_500"] = np.hypot(g500["u500"] - gf.groupby("forecast_kst_dtm")["isobaricInhPa_850_u"].mean(),
                                  g500["v500"] - gf.groupby("forecast_kst_dtm")["isobaricInhPa_850_v"].mean())

# G2: 16격자 풍향 원형분산
u50 = (ldaps["heightAboveGround_50_50MUmax"] + ldaps["heightAboveGround_50_50MUmin"]) / 2
v50 = (ldaps["heightAboveGround_50_50MVmax"] + ldaps["heightAboveGround_50_50MVmin"]) / 2
wd = np.arctan2(-u50, -v50)
tmp = pd.DataFrame({"t": ldaps["forecast_kst_dtm"], "s": np.sin(wd), "c": np.cos(wd)})
agg = tmp.groupby("t").agg(s=("s", "mean"), c=("c", "mean"))
G2 = pd.DataFrame(index=agg.index)
G2["ld_wd_circvar"] = 1.0 - np.hypot(agg["s"], agg["c"])  # 0=정렬, 1=무질서

# G3: LDAPS 복사
rad_cols = ["surface_0_NDNSW", "surface_0_NDNLW", "heightAboveGround_2_SWDIR",
            "heightAboveGround_2_SWDIF", "etc_0_hcc", "etc_0_mcc"]
G3 = ldaps.groupby("forecast_kst_dtm")[rad_cols].mean()
G3.columns = [f"ld_{c}" for c in G3.columns]

fl = {"kpx_group_1": 0.18, "kpx_group_2": 0.16, "kpx_group_3": 0.16}


def run(extra, tag):
    X = X0 if extra is None else X0.join(extra.reindex(X0.index))
    rows = []
    for gi, g in enumerate(TARGET_COLS):
        y = labels[g].dropna()
        idx = X.index.intersection(y.index)
        Xg = X.loc[idx].copy(); Xg["group_id"] = gi
        rows.append((Xg, y.loc[idx] / CAPACITY_KWH[g], pd.Series(np.where(idx < "2023-01-01", 0.5, 1.0), index=idx),
                     pd.Series(gi, index=idx), pd.Series(idx, index=idx)))
    Xp, yp, wp, gp, tp = (pd.concat(x) for x in zip(*rows))
    tr = tp < VAL; va = tp >= VAL
    acc = None
    for a in ALPHAS:
        pv = np.mean([lgb.LGBMRegressor(**LGB_P, alpha=a, random_state=sd)
                      .fit(Xp[tr], yp[tr], sample_weight=wp[tr], categorical_feature=["group_id"])
                      .predict(Xp[va]) for sd in SEEDS], axis=0)
        acc = pv if acc is None else acc + pv
    pv = acc / len(ALPHAS)
    tv, gv = tp[va], gp[va]
    # fold B: 전체 그룹 / fold A는 별도 함수 필요하나 여기선 B(2024)만으로 채택 판단
    nm, fi, nm12, fi12 = [], [], [], []
    for gi, g in enumerate(TARGET_COLS):
        m = (gv == gi).values
        p = pd.Series(np.clip(pv[m] * CAPACITY_KWH[g], 0, CAPACITY_KWH[g]), index=tv[m])
        p = p.rolling(3, center=True, min_periods=1).mean().clip(lower=fl[g] * CAPACITY_KWH[g], upper=CAPACITY_KWH[g])
        y = labels[g].dropna().reindex(p.index).dropna()
        a_, b_, _ = group_metric(y.values, p.reindex(y.index).values, CAPACITY_KWH[g])
        nm.append(a_); fi.append(b_)
        if gi < 2:
            nm12.append(a_); fi12.append(b_)
    s = 0.5 * (1 - np.mean(nm)) + 0.5 * np.mean(fi)
    s12 = 0.5 * (1 - np.mean(nm12)) + 0.5 * np.mean(fi12)
    print(f"  [{tag}] foldB 전체={s:.4f} | g1g2={s12:.4f}", flush=True)
    results[tag] = {"foldB": round(float(s), 4), "foldB_g1g2": round(float(s12), 4)}
    return s


print("[G0] 기준", flush=True)
base = run(None, "G0_base")
print("[G1] +500hPa 종관", flush=True)
run(G1, "G1_synoptic")
print("[G2] +풍향 원형분산", flush=True)
run(G2, "G2_circvar")
print("[G3] +복사 채널", flush=True)
run(G3, "G3_radiation")

adopted = [G for G, t in [(G1, "G1_synoptic"), (G2, "G2_circvar"), (G3, "G3_radiation")]
           if results[t]["foldB"] > base]
print(f"\nfoldB 개선 묶음 수: {len(adopted)}", flush=True)
if adopted:
    combo = pd.concat(adopted, axis=1)
    run(combo, "G4_combo")

with open(f"{ROOT}/output/results/experiments_round10.json", "w") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print("saved -> experiments_round10.json", flush=True)
