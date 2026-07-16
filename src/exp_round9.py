"""9라운드 — 터빈 단위 SCADA 타깃 학습 (감사 high-gain 후보, 제공 데이터만).

아이디어: 그룹 라벨은 5~6개 터빈 출력의 합이라 개별 터빈의 정지/열화가 섞여 노이즈가 크다.
터빈별 출력을 개별 타깃으로 학습하면 (a) turbine_id로 입지/열화 편향을 학습, (b) 샘플 확장.
예측 시 test NWP로 각 터빈 이용률 -> 터빈용량 곱 -> 그룹 합.

규정 준수: build_features_v2(수정판, lead 블록경계 존중) 사용. 클리닝 없음(과대예측 방지).
검증: fold B(2024) — fold A는 그룹3 학습 0건이라 신뢰 불가(docs/13), 그룹3 평가는 B로만.
비교 대상: 그룹 직접 학습(현행) vs 터빈 단위 학습.
"""

import json
import numpy as np
import pandas as pd
import lightgbm as lgb

from features import ROOT, build_features_v2, load_labels
from metric import CAPACITY_KWH, TARGET_COLS, group_metric

SEEDS = (42, 7)
ALPHAS = [0.7, 0.8, 0.9]
LGB_P = dict(objective="quantile", n_estimators=800, learning_rate=0.05, num_leaves=63,
             subsample=0.8, subsample_freq=1, colsample_bytree=0.7, min_child_samples=40,
             verbose=-1, n_jobs=8)
VAL = "2024-01-01 01:00:00"
labels = load_labels()

print("피처/SCADA 준비...", flush=True)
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
# 정제 + 터빈별 시간 출력(kWh) = 10분 power 6개 합
TURB = {}  # (group_idx, turbine_local_idx, capacity_kwh) -> hourly energy series
specs = ([(0, "vestas", i, 3600.0) for i in range(1, 7)]
         + [(1, "vestas", i, 3600.0) for i in range(7, 13)]
         + [(2, "unison", i, 4200.0) for i in range(1, 6)])
for tid, (gidx, src, i, cap) in enumerate(specs):
    df = vestas if src == "vestas" else unison
    pmax = 600.0 if src == "vestas" else 700.0
    p = df[f"{src}_wtg{i:02d}_power_kw10m"].where(lambda s: (s >= 0) & (s <= pmax * 1.05))
    h = p.resample("h", label="right", closed="right").agg(["sum", "count"])
    energy = h["sum"].where(h["count"] >= 6)
    TURB[tid] = (gidx, cap, energy)

GROUP_CAP = {0: 21600.0, 1: 21600.0, 2: 21000.0}
GROUP_TURBS = {0: [t for t, (g, _, _) in TURB.items() if g == 0],
               1: [t for t, (g, _, _) in TURB.items() if g == 1],
               2: [t for t, (g, _, _) in TURB.items() if g == 2]}

fl = {"kpx_group_1": 0.18, "kpx_group_2": 0.16, "kpx_group_3": 0.16}


def score_foldB(preds):
    """preds: dict[group_col] = Series(그룹 발전량). fold B(2024)만."""
    nm, fi = [], []
    for g in TARGET_COLS:
        p = preds[g]
        p = p[p.index >= VAL]
        p = p.rolling(3, center=True, min_periods=1).mean().clip(lower=fl[g] * CAPACITY_KWH[g], upper=CAPACITY_KWH[g])
        y = labels[g].dropna().reindex(p.index).dropna()
        a, b, _ = group_metric(y.values, p.reindex(y.index).values, CAPACITY_KWH[g])
        nm.append(a); fi.append(b)
    return 0.5 * (1 - np.mean(nm)) + 0.5 * np.mean(fi), 1 - np.mean(nm), np.mean(fi)


# ---------------- 방법 A: 그룹 직접 학습 (현행, 기준)
print("[A] 그룹 직접 학습...", flush=True)
rows = []
for gi, g in enumerate(TARGET_COLS):
    y = labels[g].dropna()
    idx = X0.index.intersection(y.index)
    Xg = X0.loc[idx].copy(); Xg["unit_id"] = gi
    rows.append((Xg, y.loc[idx] / CAPACITY_KWH[g], pd.Series(np.where(idx < "2023-01-01", 0.5, 1.0), index=idx),
                 pd.Series(gi, index=idx), pd.Series(idx, index=idx)))
Xp, yp, wp, up, tp = (pd.concat(x) for x in zip(*rows))
tr = tp < VAL
predsA = {g: None for g in TARGET_COLS}
acc = None
for a in ALPHAS:
    pv = np.mean([lgb.LGBMRegressor(**LGB_P, alpha=a, random_state=sd)
                  .fit(Xp[tr], yp[tr], sample_weight=wp[tr], categorical_feature=["unit_id"])
                  .predict(Xp[tp >= VAL]) for sd in SEEDS], axis=0)
    acc = pv if acc is None else acc + pv
pv = acc / len(ALPHAS)
tv = tp[tp >= VAL]; uv = up[tp >= VAL]
for gi, g in enumerate(TARGET_COLS):
    m = (uv == gi).values
    predsA[g] = pd.Series(np.clip(pv[m] * CAPACITY_KWH[g], 0, CAPACITY_KWH[g]), index=tv[m])
sA = score_foldB(predsA)
print(f"  [A 그룹직접] foldB 총점={sA[0]:.4f} (1-NMAE={sA[1]:.4f} FICR={sA[2]:.4f})", flush=True)

# ---------------- 방법 B: 터빈 단위 학습 -> 그룹 합
print("[B] 터빈 단위 학습...", flush=True)
rows = []
for tid, (gidx, cap, energy) in TURB.items():
    e = energy.dropna()
    idx = X0.index.intersection(e.index)
    if len(idx) == 0:
        continue
    Xg = X0.loc[idx].copy()
    Xg["unit_id"] = tid  # 터빈 고유 id (0~16)
    Xg["group_id"] = gidx
    rows.append((Xg, (e.loc[idx] / cap).clip(0, 1.2),
                 pd.Series(np.where(idx < "2023-01-01", 0.5, 1.0), index=idx),
                 pd.Series(tid, index=idx), pd.Series(gidx, index=idx), pd.Series(idx, index=idx)))
Xpt, ypt, wpt, tidx, gpt, tpt = (pd.concat(x) for x in zip(*rows))
trt = tpt < VAL
accs = {}
for a in ALPHAS:
    pv = np.mean([lgb.LGBMRegressor(**LGB_P, alpha=a, random_state=sd)
                  .fit(Xpt[trt], ypt[trt], sample_weight=wpt[trt], categorical_feature=["unit_id", "group_id"])
                  .predict(Xpt[tpt >= VAL]) for sd in SEEDS], axis=0)
    accs[a] = pv
pvt = np.mean([accs[a] for a in ALPHAS], axis=0)
tvt = tpt[tpt >= VAL]; tidv = tidx[tpt >= VAL]
# 터빈별 예측 -> 그룹 합
predsB = {g: pd.Series(0.0, index=sorted(set(tvt))) for g in TARGET_COLS}
turb_pred = {}
for tid in TURB:
    m = (tidv == tid).values
    cap = TURB[tid][1]
    turb_pred[tid] = pd.Series(np.clip(pvt[m], 0, 1.2) * cap, index=tvt[m])
for gi, g in enumerate(TARGET_COLS):
    s = None
    for tid in GROUP_TURBS[gi]:
        s = turb_pred[tid] if s is None else s.add(turb_pred[tid], fill_value=0)
    predsB[g] = s.clip(0, CAPACITY_KWH[g])
sB = score_foldB(predsB)
print(f"  [B 터빈단위] foldB 총점={sB[0]:.4f} (1-NMAE={sB[1]:.4f} FICR={sB[2]:.4f})", flush=True)

# ---------------- 방법 C: A와 B 블렌드
print("[C] 그룹직접 x 터빈단위 블렌드...", flush=True)
best = (0.0, sA[0])
for w in [0.2, 0.3, 0.4, 0.5]:
    pc = {g: (1 - w) * predsA[g] + w * predsB[g].reindex(predsA[g].index) for g in TARGET_COLS}
    s = score_foldB(pc)
    print(f"  w_turbine={w}: {s[0]:.4f}", flush=True)
    if s[0] > best[1]:
        best = (w, s[0])
print(f"  -> 최적 터빈 가중: {best[0]} ({best[1]:.4f})", flush=True)

res = {"A_group": round(float(sA[0]), 4), "B_turbine": round(float(sB[0]), 4),
       "C_best_w": best[0], "C_best": round(float(best[1]), 4)}
with open(f"{ROOT}/output/results/experiments_round9.json", "w") as f:
    json.dump(res, f, ensure_ascii=False, indent=2)
print("saved -> experiments_round9.json", flush=True)
