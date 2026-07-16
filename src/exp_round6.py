"""6라운드 — 데이터 사이언스 위생: 라벨 클리닝 + 변수 선택.

  L1. 라벨 클리닝: SCADA로 시간별 '터빈 가동률(availability)'을 계산.
      정지/정비 시간(바람은 강한데 출력 0)은 라벨이 오염된 것 -> 모델이
      "강풍=저출력"을 학습 (docs/03 H1의 고출력 과소예측 원인 후보).
      - L1a: 가동률 < 0.95 시간을 학습에서 제외 (해당 그룹만)
      - L1b: 라벨을 가동률로 나눠 '완전가동 환산' 후 학습 (예측은 완전가동 가정)
  F1. 변수 선택 (null importance):
      타깃 셔플 학습의 중요도 분포와 실제 중요도를 비교, 셔플과 구별 안 되는
      피처 = 노이즈. drop-null / top-90 / top-70 / top-50 사다리로 이중 폴드 검증.
"""

import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from features import ROOT, build_features_v2, load_labels
from metric import CAPACITY_KWH, TARGET_COLS, group_metric

SEEDS = (42, 7)
ALPHAS = [0.8]
FOLDS = [("A", "2023-01-01 01:00:00", "2024-01-01 01:00:00"),
         ("B", "2024-01-01 01:00:00", "2026-01-01 01:00:00")]
LGB_P = dict(objective="quantile", n_estimators=800, learning_rate=0.05, num_leaves=63,
             subsample=0.8, subsample_freq=1, colsample_bytree=0.7, min_child_samples=40,
             verbose=-1, n_jobs=8)
labels = load_labels()
results = {}

print("피처 생성...", flush=True)
X0 = build_features_v2("train")
inter = {}
for ws, sn, cs in [("ld_ws50max", "ld_wd_sin", "ld_wd_cos"), ("ld_ws117", "ld_wd_sin", "ld_wd_cos"),
                   ("gf_ws850", "gf_wd850_sin", "gf_wd850_cos")]:
    inter[f"{ws}_x_sin"] = X0[ws] * X0[sn]
    inter[f"{ws}_x_cos"] = X0[ws] * X0[cs]
X0 = pd.concat([X0, pd.DataFrame(inter)], axis=1)

# ---------------- 가동률 계산
print("SCADA 가동률 계산...", flush=True)
vestas = pd.read_csv(f"{ROOT}/train/scada_vestas_train.csv", encoding="utf-8-sig",
                     parse_dates=["kst_dtm"]).set_index("kst_dtm")
unison = pd.read_csv(f"{ROOT}/train/scada_unison_train.csv", encoding="utf-8-sig",
                     parse_dates=["kst_dtm"]).set_index("kst_dtm")
PMAX = {"vestas": 600.0, "unison": 700.0}
for df, key in [(vestas, "vestas"), (unison, "unison")]:
    pcols = df.filter(like="power").columns
    df[pcols] = df[pcols].where((df[pcols] >= 0) & (df[pcols] <= PMAX[key] * 1.05))

GROUP_TURBINES = {
    "kpx_group_1": [("vestas", i) for i in range(1, 7)],
    "kpx_group_2": [("vestas", i) for i in range(7, 13)],
    "kpx_group_3": [("unison", i) for i in range(1, 6)],
}
avail = {}
for g, turbines in GROUP_TURBINES.items():
    frames = []
    for src, i in turbines:
        df = vestas if src == "vestas" else unison
        p = df[f"{src}_wtg{i:02d}_power_kw10m"]
        w = df[f"{src}_wtg{i:02d}_ws"]
        # 가동: 출력이 있거나, 애초에 바람이 cut-in 미만(정지가 정상)
        ok = (p > 5) | (w < 4.0)
        frames.append(ok.astype(float))
    a = pd.concat(frames, axis=1).mean(axis=1)
    avail[g] = a.resample("h", label="right", closed="right").mean()
    low = (avail[g] < 0.95).mean()
    print(f"  {g}: 가동률<0.95 비율 {low:.1%}", flush=True)


def make_pooled(X, label_mode="raw"):
    rows = []
    for gi, g in enumerate(TARGET_COLS):
        y = labels[g].dropna()
        idx = X.index.intersection(y.index)
        yv = y.loc[idx] / CAPACITY_KWH[g]
        w = pd.Series(np.where(idx < "2023-01-01", 0.5, 1.0), index=idx)
        a = avail[g].reindex(idx).fillna(1.0)
        if label_mode == "drop":
            w = w * (a >= 0.95).astype(float)
        elif label_mode == "rescale":
            yv = (yv / a.clip(lower=0.6)).clip(0, 1)
        Xg = X.loc[idx].copy()
        Xg["group_id"] = gi
        rows.append((Xg, yv, w, pd.Series(gi, index=idx), pd.Series(idx, index=idx)))
    return tuple(pd.concat(x) for x in zip(*rows))


def run_dual(X, label_mode="raw", alphas=ALPHAS, seeds=SEEDS, tag=""):
    pooled = make_pooled(X, label_mode)
    Xp, yp, wp, gp, tp = pooled
    pf = {}
    for f, s, e in FOLDS:
        tr = (tp < s) & (wp > 0)
        va = (tp >= s) & (tp < e)
        acc = None
        for a in alphas:
            pv = np.mean([lgb.LGBMRegressor(**{**LGB_P, "alpha": a}, random_state=sd)
                          .fit(Xp[tr], yp[tr], sample_weight=wp[tr], categorical_feature=["group_id"])
                          .predict(Xp[va]) for sd in seeds], axis=0)
            acc = pv if acc is None else acc + pv
        pv = acc / len(alphas)
        pf[f] = {}
        for gi, g in enumerate(TARGET_COLS):
            m = (gp[va] == gi).values
            pf[f][g] = pd.Series(np.clip(pv[m] * CAPACITY_KWH[g], 0, CAPACITY_KWH[g]), index=tp[va][m])
    # 평가 (라벨은 항상 원본)
    ss = {}
    fl = {"kpx_group_1": 0.18, "kpx_group_2": 0.16, "kpx_group_3": 0.16}
    for f, preds in pf.items():
        nmaes, ficrs = [], []
        for g in TARGET_COLS:
            p = preds[g].rolling(3, center=True, min_periods=1).mean() \
                .clip(lower=fl[g] * CAPACITY_KWH[g], upper=CAPACITY_KWH[g])
            y = labels[g].dropna().reindex(p.index).dropna()
            nmae, ficr, _ = group_metric(y.values, p.reindex(y.index).values, CAPACITY_KWH[g])
            nmaes.append(nmae); ficrs.append(ficr)
        ss[f] = round(0.5 * (1 - np.mean(nmaes)) + 0.5 * np.mean(ficrs), 4)
    avg = float(np.mean(list(ss.values())))
    print(f"  [{tag}] A={ss['A']:.4f} B={ss['B']:.4f} 평균={avg:.4f}", flush=True)
    results[tag] = {**ss, "avg": round(avg, 4)}
    return avg


print("\n[L0] 기준 (α=0.8, 2시드)", flush=True)
run_dual(X0, "raw", tag="L0_base")
print("[L1a] 가동률<0.95 학습 제외", flush=True)
run_dual(X0, "drop", tag="L1a_drop")
print("[L1b] 완전가동 환산 라벨", flush=True)
run_dual(X0, "rescale", tag="L1b_rescale")

# ---------------- F1: null importance
print("\n[F1] null importance 변수 선택", flush=True)
Xp, yp, wp, gp, tp = make_pooled(X0, "raw")
tr = tp < "2024-01-01 01:00:00"  # fold B 학습기간 기준으로 산출


def gain_importance(y_input, seed):
    m = lgb.LGBMRegressor(**{**LGB_P, "alpha": 0.8, "n_estimators": 400}, random_state=seed,
                          importance_type="gain")
    m.fit(Xp[tr], y_input, sample_weight=wp[tr], categorical_feature=["group_id"])
    return pd.Series(m.booster_.feature_importance("gain"), index=Xp.columns)


real_imp = (gain_importance(yp[tr], 42) + gain_importance(yp[tr], 7)) / 2
rng = np.random.RandomState(0)
null_imps = []
for k in range(4):
    y_sh = yp[tr].sample(frac=1.0, random_state=k).values
    null_imps.append(gain_importance(pd.Series(y_sh, index=yp[tr].index), 100 + k))
null_max = pd.concat(null_imps, axis=1).max(axis=1)
ratio = real_imp / (null_max + 1e-6)
noise_feats = ratio[ratio < 1.0].index.tolist()
noise_feats = [f for f in noise_feats if f != "group_id"]
print(f"  노이즈 판정 피처 {len(noise_feats)}개: {sorted(noise_feats)[:20]}{'...' if len(noise_feats) > 20 else ''}", flush=True)
results["noise_features"] = noise_feats

rank = real_imp.drop(index="group_id").sort_values(ascending=False)
sets = {"F1_drop_null": [c for c in X0.columns if c not in noise_feats]}
for k in [90, 70, 50]:
    sets[f"F1_top{k}"] = rank.head(k).index.tolist()
for tag, cols in sets.items():
    run_dual(X0[cols], "raw", tag=tag)

# ---------------- 결합: 최선 라벨 모드 + 최선 피처셋 (α블렌드 3시드로 확정 측정)
best_label = max(["L0_base", "L1a_drop", "L1b_rescale"], key=lambda t: results[t]["avg"])
best_feat = max(list(sets.keys()) + ["L0_base"], key=lambda t: results[t]["avg"])
lm = {"L0_base": "raw", "L1a_drop": "drop", "L1b_rescale": "rescale"}[best_label]
fs = X0.columns.tolist() if best_feat == "L0_base" else sets[best_feat]
print(f"\n[결합] 라벨={best_label}, 피처={best_feat} ({len(fs)}개), α블렌드 3시드", flush=True)
run_dual(X0[fs], lm, alphas=[0.7, 0.8, 0.9], seeds=(42, 7, 2026), tag="COMBO_full")

with open(f"{ROOT}/output/results/experiments_round6.json", "w") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print("saved -> experiments_round6.json", flush=True)
