"""2라운드 개선 실험 — private 0.62063 (홀드아웃 0.6337 대비 -0.013) 진단 후속.

진단 (docs/06):
  D1. 홀드아웃(2024 단일)에 의사결정이 과적합 -> 모든 결정을 이중 폴드로:
      fold A: 2022 학습 -> 2023 검증 / fold B: 2022~23 학습 -> 2024 검증
  D2. 1-nMAE 0.852 vs 상위권 0.876 -> 기본 정확도 부족: 피처 v2 + HP
  D3. FICR 0.389 vs 상위권 0.444 -> 단일 분위수(α=0.8) 점예측은 근사일 뿐.
      분포를 예측하고 "기대 점수를 최대화하는 점예측"을 시간별로 푸는 것이 정공법.

실험:
  R1. v1 피처 + α=0.8 (기준선, 이중 폴드 재측정)
  R2. v2 피처 + α=0.8
  R3. HP 프로브 (leaves 127 / min_child 20 / lr 0.03 x 1500)
  R4. 멀티-α 분위수 스택 -> 시간별 기대점수 최적화(step-reward decision)
"""

import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from features import ROOT, build_features_v2, build_final_features, load_labels
from metric import CAPACITY_KWH, TARGET_COLS, group_metric

SEEDS = (42, 7, 2026)
FOLDS = [("A", "2023-01-01 01:00:00", "2024-01-01 01:00:00"),
         ("B", "2024-01-01 01:00:00", "2026-01-01 01:00:00")]
results = {}
labels = load_labels()


def make_pooled(X_all):
    rows = []
    for gi, g in enumerate(TARGET_COLS):
        y = labels[g].dropna()
        idx = X_all.index.intersection(y.index)
        Xg = X_all.loc[idx].copy()
        Xg["group_id"] = gi
        rows.append((Xg, y.loc[idx] / CAPACITY_KWH[g],
                     pd.Series(np.where(idx < "2023-01-01", 0.5, 1.0), index=idx),
                     pd.Series(gi, index=idx), pd.Series(idx, index=idx)))
    return tuple(pd.concat(x) for x in zip(*rows))


def fold_predict(pooled, params, val_start, val_end, seeds=SEEDS):
    Xp, yp, wp, gp, tp = pooled
    tr = tp < val_start
    va = (tp >= val_start) & (tp < val_end)
    pv = np.mean([lgb.LGBMRegressor(**params, random_state=sd)
                  .fit(Xp[tr], yp[tr], sample_weight=wp[tr], categorical_feature=["group_id"])
                  .predict(Xp[va]) for sd in seeds], axis=0)
    preds = {}
    for gi, g in enumerate(TARGET_COLS):
        m = (gp[va] == gi).values
        preds[g] = pd.Series(np.clip(pv[m] * CAPACITY_KWH[g], 0, CAPACITY_KWH[g]), index=tp[va][m])
    return preds


def score(preds):
    nmaes, ficrs = [], []
    for g in TARGET_COLS:
        y = labels[g].dropna().reindex(preds[g].index).dropna()
        if len(y) == 0:
            continue
        nmae, ficr, _ = group_metric(y.values, preds[g].reindex(y.index).values, CAPACITY_KWH[g])
        nmaes.append(nmae); ficrs.append(ficr)
    return 0.5 * (1 - np.mean(nmaes)) + 0.5 * np.mean(ficrs), 1 - np.mean(nmaes), np.mean(ficrs)


def eval_dual(tag, preds_by_fold):
    ss = {}
    for f, p in preds_by_fold.items():
        s, n, fi = score(p)
        ss[f] = {"score": round(float(s), 4), "one_minus_nmae": round(float(n), 4), "ficr": round(float(fi), 4)}
    avg = np.mean([v["score"] for v in ss.values()])
    print(f"  [{tag}] foldA={ss['A']['score']:.4f} foldB={ss['B']['score']:.4f} 평균={avg:.4f} "
          f"(B: 1-NMAE={ss['B']['one_minus_nmae']:.4f}, FICR={ss['B']['ficr']:.4f})")
    results[tag] = {**ss, "avg": round(float(avg), 4)}
    return avg


BASE = dict(objective="quantile", alpha=0.8, n_estimators=800, learning_rate=0.05,
            num_leaves=63, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
            min_child_samples=40, verbose=-1)

print("v1/v2 피처 생성 중...")
X_v1 = build_final_features("train")
X_v2 = build_features_v2("train")
pooled_v1 = make_pooled(X_v1)
pooled_v2 = make_pooled(X_v2)
print(f"v1: {X_v1.shape[1]}개, v2: {X_v2.shape[1]}개 피처")

print("\n[R1] v1 피처 + α=0.8 (이중 폴드 기준선)")
eval_dual("R1_v1_a08", {f: fold_predict(pooled_v1, BASE, s, e) for f, s, e in FOLDS})

print("\n[R2] v2 피처 + α=0.8")
eval_dual("R2_v2_a08", {f: fold_predict(pooled_v2, BASE, s, e) for f, s, e in FOLDS})

print("\n[R3] HP 프로브 (v2)")
HP = {**BASE, "num_leaves": 127, "min_child_samples": 20, "learning_rate": 0.03, "n_estimators": 1500}
eval_dual("R3_v2_hp", {f: fold_predict(pooled_v2, HP, s, e) for f, s, e in FOLDS})

# ---------------------------------------------------------------- R4
print("\n[R4] 멀티-α 분위수 스택 + 기대점수 최적 점예측")
ALPHAS = [0.15, 0.30, 0.45, 0.60, 0.75, 0.90]
best_feat = "v2" if results["R2_v2_a08"]["avg"] >= results["R1_v1_a08"]["avg"] else "v1"
best_pooled = pooled_v2 if best_feat == "v2" else pooled_v1
base_params = HP if results["R3_v2_hp"]["avg"] > results["R2_v2_a08"]["avg"] else BASE
print(f"  (베이스: 피처 {best_feat}, params {'HP' if base_params is HP else 'BASE'})")


def quantile_stack(pooled, val_start, val_end, alphas=ALPHAS, seeds=(42, 7)):
    """알파별 예측 -> dict[alpha][group] = Series"""
    out = {}
    for a in alphas:
        out[a] = fold_predict(pooled, {**base_params, "alpha": a}, val_start, val_end, seeds=seeds)
    return out


def decision_optimize(stack, group, cap, n_eval_est, s4_est):
    """시간별로 기대 점수 U(q)를 최대화하는 q 선택.

    분포 근사: 분위수(정렬)를 선형보간한 역CDF에서 S개 등확률 시나리오 추출.
    U(q) = -0.5/(3·cap·N_g)·E[1{y>=0.1c}|q-y|] + 0.5/(3·S4_g)·E[1{y>=0.1c}·y·price(|q-y|/c)]
    (3 = 그룹 평균, N_g/S4_g는 학습 연도에서 추정)
    """
    taus = np.array(ALPHAS)
    qs = np.stack([stack[a][group].values for a in ALPHAS], axis=1)  # (T, K)
    qs = np.sort(qs, axis=1)  # 분위수 교차 방지
    T, K = qs.shape
    # 등확률 시나리오 (역CDF 선형보간, 꼬리는 끝 분위수로 클램프)
    S = 33
    us = (np.arange(S) + 0.5) / S
    ys = np.empty((T, S))
    for j, u in enumerate(us):
        if u <= taus[0]:
            ys[:, j] = qs[:, 0]
        elif u >= taus[-1]:
            ys[:, j] = qs[:, -1]
        else:
            k = np.searchsorted(taus, u) - 1
            w = (u - taus[k]) / (taus[k + 1] - taus[k])
            ys[:, j] = qs[:, k] * (1 - w) + qs[:, k + 1] * w
    ys = np.clip(ys, 0, cap)

    w_nmae = 0.5 / (3 * cap * n_eval_est)
    w_ficr = 0.5 / (3 * s4_est)
    elig = ys >= 0.1 * cap  # (T,S)

    # 후보 q: 시나리오 값 + 주변 미세 그리드
    cands = np.concatenate([ys, ys + 0.03 * cap, ys - 0.03 * cap], axis=1)  # (T, 3S)
    cands = np.clip(cands, 0, cap)
    diff = np.abs(cands[:, :, None] - ys[:, None, :]) / cap  # (T, C, S)
    price = np.where(diff <= 0.06, 4.0, np.where(diff <= 0.08, 3.0, 0.0))
    U = (-w_nmae * (elig[:, None, :] * diff * cap).mean(axis=2)
         + w_ficr * (elig[:, None, :] * ys[:, None, :] * price).mean(axis=2))
    best = U.argmax(axis=1)
    return pd.Series(cands[np.arange(T), best], index=stack[ALPHAS[0]][group].index)


preds_r4 = {}
for f, s, e in FOLDS:
    stack = quantile_stack(best_pooled, s, e)
    # N_g, S4_g 추정: 검증 직전 연도 라벨 사용
    prev_year = str(int(s[:4]) - 1)
    preds = {}
    for g in TARGET_COLS:
        cap = CAPACITY_KWH[g]
        y_prev = labels[g].dropna()
        y_prev = y_prev[(y_prev.index >= f"{prev_year}-01-01") & (y_prev.index < f"{s[:4]}-01-01")]
        if len(y_prev) < 1000:  # g3 fold A: 2022 라벨 없음 -> 2023 상반기로 대체 불가, 그룹1 값 차용
            y_prev = labels["kpx_group_1"].dropna()
            y_prev = y_prev[(y_prev.index >= f"{prev_year}-01-01") & (y_prev.index < f"{s[:4]}-01-01")]
            y_prev = y_prev / CAPACITY_KWH["kpx_group_1"] * cap
        elig = y_prev >= 0.1 * cap
        preds[g] = decision_optimize(stack, g, cap, int(elig.sum()), float(4 * y_prev[elig].sum()))
    preds_r4[f] = preds
eval_dual("R4_decision_opt", preds_r4)

# 참고: 스택 중앙(α=0.6) 단독, 스택 평균과 비교
for f, s, e in FOLDS:
    pass  # (스택은 위에서 소비)

with open(f"{ROOT}/output/results/experiments_round2.json", "w") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print("\nsaved -> output/results/experiments_round2.json")
