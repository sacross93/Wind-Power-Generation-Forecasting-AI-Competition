"""3라운드 후속 (S5) — 공변량 이동(covariate shift) 재가중 검증.

배경: 2025 테스트는 train보다 중앙 풍속이 +0.5~0.9 m/s 높다 (라운드3 진단).
분포 자체를 바꾸는 quantile mapping은 실제 기상 신호를 지울 위험이 있어 기각했지만,
"학습 샘플 재가중"은 라벨-피처 관계를 건드리지 않는 안전한 적응이다.

방법론 검증 (라벨 불필요 — 피처 분포만 사용하므로 폴드로 검증 가능):
  w(x) ∝ p_val(ws117) / p_train(ws117), [0.5, 2.0] 클립
  fold A/B 각각에서 "검증기간 풍속 분포로 재가중"이 점수를 올리는지 확인.
  양 폴드에서 개선되면 -> 제출 시 2025 분포로 재가중 정당화.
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
             subsample=0.8, subsample_freq=1, colsample_bytree=0.7, min_child_samples=40, verbose=-1)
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

rows = []
for gi, g in enumerate(TARGET_COLS):
    y = labels[g].dropna()
    idx = X.index.intersection(y.index)
    Xg = X.loc[idx].copy()
    Xg["group_id"] = gi
    rows.append((Xg, y.loc[idx] / CAPACITY_KWH[g],
                 pd.Series(np.where(idx < "2023-01-01", 0.5, 1.0), index=idx),
                 pd.Series(gi, index=idx), pd.Series(idx, index=idx)))
Xp, yp, wp, gp, tp = (pd.concat(x) for x in zip(*rows))


def density_ratio_weight(ws_train, ws_target, clip=(0.5, 2.0)):
    """1D 히스토그램 밀도비 w = p_target/p_train."""
    bins = np.quantile(pd.concat([ws_train, ws_target]).dropna(), np.linspace(0, 1, 21))
    bins[0], bins[-1] = -np.inf, np.inf
    p_tr, _ = np.histogram(ws_train.dropna(), bins=bins, density=False)
    p_ta, _ = np.histogram(ws_target.dropna(), bins=bins, density=False)
    ratio = (p_ta / max(p_ta.sum(), 1)) / np.maximum(p_tr / max(p_tr.sum(), 1), 1e-9)
    ratio = np.clip(ratio, *clip)
    ix = np.clip(np.digitize(ws_train.fillna(ws_train.median()), bins) - 1, 0, len(ratio) - 1)
    return pd.Series(ratio[ix], index=ws_train.index)


def run(weights_extra, s, e):
    tr = tp < s
    va = (tp >= s) & (tp < e)
    w = wp.copy()
    if weights_extra is not None:
        w = w * weights_extra
    acc = None
    for a in ALPHAS:
        pv = np.mean([lgb.LGBMRegressor(**LGB_P, alpha=a, random_state=sd)
                      .fit(Xp[tr], yp[tr], sample_weight=w[tr], categorical_feature=["group_id"])
                      .predict(Xp[va]) for sd in SEEDS], axis=0)
        acc = pv if acc is None else acc + pv
    pv = acc / len(ALPHAS)
    preds = {}
    for gi, g in enumerate(TARGET_COLS):
        m = (gp[va] == gi).values
        preds[g] = pd.Series(np.clip(pv[m] * CAPACITY_KWH[g], 0, CAPACITY_KWH[g]), index=tp[va][m])
    return preds


def post(preds, floors={"kpx_group_1": 0.18, "kpx_group_2": 0.16, "kpx_group_3": 0.16}, win=3):
    return {g: preds[g].rolling(win, center=True, min_periods=1).mean()
            .clip(lower=floors[g] * CAPACITY_KWH[g], upper=CAPACITY_KWH[g]) for g in TARGET_COLS}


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


print("\n[S5] 검증기간 풍속 분포로 학습 재가중 (방법론 검증)", flush=True)
pf_base, pf_rw = {}, {}
for f, s, e in FOLDS:
    tr = tp < s
    va = (tp >= s) & (tp < e)
    pf_base[f] = run(None, s, e)
    drw = density_ratio_weight(Xp["ld_ws117"][tr], Xp["ld_ws117"][va])
    w_extra = pd.Series(1.0, index=Xp.index)
    w_extra[tr] = drw
    pf_rw[f] = run(w_extra, s, e)
eval_dual("S5_base", {f: post(pf_base[f]) for f in pf_base})
eval_dual("S5_reweight", {f: post(pf_rw[f]) for f in pf_rw})

with open(f"{ROOT}/output/results/experiments_round3b.json", "w") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print("saved -> output/results/experiments_round3b.json", flush=True)
