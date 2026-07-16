"""2라운드 마무리 실험 (R11~R12).

R11. 모델 다양성: LightGBM + sklearn HistGradientBoosting(quantile) 블렌드.
     서로 다른 트리 성장/분할 방식 -> 오차 비상관이면 블렌드 이득.
R12. 그룹별 floor 미세조정: 그룹3은 근0 발전 비율(26%)이 높아 최적 floor가 다를 수 있음.
     이중 폴드가 '둘 다' 개선될 때만 그룹별 값 채택 (아니면 공통 0.16 유지).

베이스: v2+상호작용, α블렌드 {0.7,0.8,0.9}, 3h 스무딩.
폴드 예측을 parquet으로 저장해 후처리 반복탐색을 재학습 없이 수행.
"""

import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from features import ROOT, build_features_v2, load_labels
from metric import CAPACITY_KWH, TARGET_COLS, group_metric

SEEDS = (42, 7, 2026)
ALPHAS = [0.7, 0.8, 0.9]
FOLDS = [("A", "2023-01-01 01:00:00", "2024-01-01 01:00:00"),
         ("B", "2024-01-01 01:00:00", "2026-01-01 01:00:00")]
labels = load_labels()
results = {}

LGB_P = dict(objective="quantile", n_estimators=800, learning_rate=0.05, num_leaves=63,
             subsample=0.8, subsample_freq=1, colsample_bytree=0.7, min_child_samples=40, verbose=-1)

print("피처 생성 (v2+상호작용)...")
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


def predict_fold(model_kind, s, e):
    tr = tp < s
    va = (tp >= s) & (tp < e)
    acc = None
    for a in ALPHAS:
        if model_kind == "lgb":
            pv = np.mean([lgb.LGBMRegressor(**LGB_P, alpha=a, random_state=sd)
                          .fit(Xp[tr], yp[tr], sample_weight=wp[tr], categorical_feature=["group_id"])
                          .predict(Xp[va]) for sd in SEEDS], axis=0)
        else:  # histgb (NaN 네이티브 지원)
            pv = np.mean([HistGradientBoostingRegressor(
                loss="quantile", quantile=a, max_iter=500, learning_rate=0.06,
                max_leaf_nodes=63, min_samples_leaf=40, l2_regularization=1.0,
                categorical_features=[Xp.columns.get_loc("group_id")], random_state=sd)
                .fit(Xp[tr], yp[tr], sample_weight=wp[tr]).predict(Xp[va]) for sd in SEEDS[:2]], axis=0)
        acc = pv if acc is None else acc + pv
    pv = acc / len(ALPHAS)
    out = {}
    for gi, g in enumerate(TARGET_COLS):
        m = (gp[va] == gi).values
        out[g] = pd.Series(np.clip(pv[m] * CAPACITY_KWH[g], 0, CAPACITY_KWH[g]), index=tp[va][m])
    return out


def post(preds, floors, win=3):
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
    print(f"  [{tag}] A={ss['A']:.4f} B={ss['B']:.4f} 평균={avg:.4f}")
    results[tag] = {**ss, "avg": round(avg, 4)}
    return avg


print("LGBM 폴드 예측...")
lgb_preds = {f: predict_fold("lgb", s, e) for f, s, e in FOLDS}
print("HistGB 폴드 예측...")
hgb_preds = {f: predict_fold("hgb", s, e) for f, s, e in FOLDS}

# 저장 (후처리 재탐색용)
for name, pf in [("lgb", lgb_preds), ("hgb", hgb_preds)]:
    df = pd.concat({f: pd.DataFrame(pf[f]) for f in pf}, names=["fold", "kst_dtm"])
    df.to_parquet(f"{ROOT}/output/results/fold_preds_{name}.parquet")

FL = {g: 0.16 for g in TARGET_COLS}
print("\n[R11] 모델 블렌드 (후처리: 3h 스무딩 + floor 0.16):")
eval_dual("lgb_only", {f: post(lgb_preds[f], FL) for f in lgb_preds})
eval_dual("hgb_only", {f: post(hgb_preds[f], FL) for f in hgb_preds})
for w_l in [0.7, 0.5]:
    bl = {f: {g: w_l * lgb_preds[f][g] + (1 - w_l) * hgb_preds[f][g] for g in TARGET_COLS} for f in lgb_preds}
    eval_dual(f"blend_lgb{w_l}", {f: post(bl[f], FL) for f in bl})

# R12: 그룹별 floor (최선 베이스에서)
best_tag = max(results, key=lambda k: results[k]["avg"])
print(f"\n[R12] 그룹별 floor 미세조정 (베이스: {best_tag})")
if best_tag.startswith("blend"):
    w_l = float(best_tag.replace("blend_lgb", ""))
    base_preds = {f: {g: w_l * lgb_preds[f][g] + (1 - w_l) * hgb_preds[f][g] for g in TARGET_COLS} for f in lgb_preds}
else:
    base_preds = lgb_preds if best_tag == "lgb_only" else hgb_preds

best_fl = dict(FL)
for g in TARGET_COLS:
    for fl in [0.12, 0.14, 0.18, 0.20]:
        trial = {**best_fl, g: fl}
        pf = {f: post(base_preds[f], trial) for f in base_preds}
        # 둘 다 개선일 때만 채택
        ss = {}
        for f, preds in pf.items():
            nmaes, ficrs = [], []
            for gg in TARGET_COLS:
                y = labels[gg].dropna().reindex(preds[gg].index).dropna()
                if len(y) == 0:
                    continue
                nmae, ficr, _ = group_metric(y.values, preds[gg].reindex(y.index).values, CAPACITY_KWH[gg])
                nmaes.append(nmae); ficrs.append(ficr)
            ss[f] = 0.5 * (1 - np.mean(nmaes)) + 0.5 * np.mean(ficrs)
        cur = {f: results[f"{best_tag}"][f] for f in ["A", "B"]}
        if ss["A"] > cur["A"] and ss["B"] > cur["B"]:
            best_fl[g] = fl
            results[best_tag] = {"A": round(ss["A"], 4), "B": round(ss["B"], 4),
                                 "avg": round((ss["A"] + ss["B"]) / 2, 4)}
            print(f"  {g}: floor {fl} 채택 (A={ss['A']:.4f}, B={ss['B']:.4f})")
print(f"  최종 floor: {best_fl}")
eval_dual("final_config", {f: post(base_preds[f], best_fl) for f in base_preds})

results["best_floors"] = best_fl
results["best_base"] = best_tag
with open(f"{ROOT}/output/results/experiments_round2e.json", "w") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print("\nsaved -> output/results/experiments_round2e.json")
