"""v11.2 — 편향불변 정확도로 검증된 베이스(turbine + quantile0.70 + G4/G5 + exp recency τ210).

docs/16 후속. 2024 bias-inv 0.65094(+0.00975 vs turbine), 2023-g1g2 +0.01522. FICR 주도, 로버스트.

전체 train(2022-2024)로 학습 -> 2025 test 예측. quantile0.70이라 예측이 높게 나오므로(2024 최적
k=0.96), 첫 제출은 down50의 그룹별 평균 이용률에 맞춰(matched) '정확도만' 검증한다. + down 사다리.
"""
import sys
sys.path.insert(0, "/Users/ascentai/Desktop/code/study/practice2/src")
sys.path.insert(0, "/Users/ascentai/Desktop/code/study/practice2")
import numpy as np
import pandas as pd
import lightgbm as lgb

import members as M
from metric import CAPACITY_KWH, TARGET_COLS
from scratch_extra import build_extra, GROUPS

ROOT = "/Users/ascentai/Desktop/code/study/practice2"
FLOORS = M.FLOORS
DOWN50_CF = {"kpx_group_1": 0.4416, "kpx_group_2": 0.4471, "kpx_group_3": 0.4091}
G4G5 = GROUPS["G4_500"] + GROUPS["G5_stab"]
QP = {"objective": "quantile", "alpha": 0.70, "n_jobs": 8}
SEEDS = (42, 7, 13, 21, 99)
TRAIN_END = pd.Timestamp("2025-01-01 01:00:00")  # 전체 학습


def build_X(split):
    base = M.feats(split)
    extra = build_extra(split)
    return base.join(extra[G4G5].reindex(base.index))


def turbine_full(Xtr, Xte, params, seeds, clip=1.2, tau=210):
    TURB = M._turb_energy()
    GT = {0: range(0, 6), 1: range(6, 12), 2: range(12, 17)}
    rows = []
    for tid, (gidx, cap, energy) in TURB.items():
        e = energy.dropna(); idx = Xtr.index.intersection(e.index)
        if len(idx) == 0:
            continue
        Xr = Xtr.loc[idx].copy(); Xr["unit_id"] = tid; Xr["group_id"] = gidx
        age = (TRAIN_END - pd.DatetimeIndex(idx)).days.astype(float)
        w = pd.Series(np.exp(-age / float(tau)), index=idx)
        rows.append((Xr, (e.loc[idx] / cap).clip(0, clip), w))
    Xpt, ypt, wpt = (pd.concat(z) for z in zip(*rows))
    models = [lgb.LGBMRegressor(**{**M.LGB_BASE, **params}, random_state=sd)
              .fit(Xpt, ypt, sample_weight=wpt, categorical_feature=["unit_id", "group_id"]) for sd in seeds]
    out = {}
    for gi, g in enumerate(TARGET_COLS):
        s = pd.Series(0.0, index=Xte.index)
        for tid in GT[gi]:
            cap = TURB[tid][1]
            Xv = Xte.copy(); Xv["unit_id"] = tid; Xv["group_id"] = gi
            pr = np.mean([m.predict(Xv) for m in models], axis=0)
            s = s.add(pd.Series(np.clip(pr, 0, clip) * cap, index=Xte.index), fill_value=0)
        out[g] = s.clip(0, CAPACITY_KWH[g])
    return out


print("features (train+test)...", flush=True)
Xtr = build_X("train")
Xte = build_X("test")
te_idx = Xte.index

print("training v11.2 (turbine q0.70 + G4G5 + exp210, 5 seeds)...", flush=True)
turb = turbine_full(Xtr, Xte, QP, SEEDS)

# postproc: 3h smooth + floor
base = {}
for g in TARGET_COLS:
    p = turb[g].rolling(3, center=True, min_periods=1).mean()
    base[g] = p.clip(lower=FLOORS[g] * CAPACITY_KWH[g], upper=CAPACITY_KWH[g])
print("v11.2 raw mean cf:", {g: round(float((base[g] / CAPACITY_KWH[g]).mean()), 4) for g in TARGET_COLS})

# TRF for optional hedge blend
nn = pd.read_csv(f"{ROOT}/output/results/test_preds_nn.csv", index_col=0, parse_dates=True)
trf = {g: nn[f"trf_{g}"].reindex(te_idx) for g in TARGET_COLS}
hedge = {}
for g in TARGET_COLS:
    p = (0.85 * base[g] + 0.15 * trf[g]).rolling(3, center=True, min_periods=1).mean()
    hedge[g] = p.clip(lower=FLOORS[g] * CAPACITY_KWH[g], upper=CAPACITY_KWH[g])


def save(name, preds):
    sub = pd.read_csv(f"{ROOT}/sample_submission.csv", encoding="utf-8-sig", parse_dates=["forecast_kst_dtm"])
    for g in TARGET_COLS:
        sub[g] = preds[g].reindex(sub["forecast_kst_dtm"]).values
    assert sub[TARGET_COLS].isna().sum().sum() == 0
    sub.to_csv(f"{ROOT}/output/submission_{name}.csv", index=False, encoding="utf-8-sig")
    print(f"{name:20s} mean_cf={{{', '.join(f'{g[-1]}:{float((sub[g]/CAPACITY_KWH[g]).mean()):.4f}' for g in TARGET_COLS)}}}")


def scale_to_cf(preds, target_cf):
    out = {}
    for g in TARGET_COLS:
        cap = CAPACITY_KWH[g]; fl = FLOORS[g] * cap
        p = preds[g].astype(float); excess = (p - fl).clip(lower=0); tgt = target_cf[g] * cap
        k = 1.0
        for _ in range(40):
            cand = (fl + k * excess).clip(fl, cap); m = float(cand.mean())
            if abs(m - tgt) < 1.0:
                break
            k *= tgt / max(m, 1.0)
        out[g] = (fl + k * excess).clip(fl, cap)
    return out


def uniform(preds, rate):
    out = {}
    for g in TARGET_COLS:
        cap = CAPACITY_KWH[g]; fl = FLOORS[g] * cap
        p = preds[g].astype(float)
        out[g] = (fl + (p - fl).clip(lower=0) * (1 - rate)).clip(fl, cap)
    return out


# 1순위: down50과 평균 일치 (정확도만 비교)
save("v11_2_matched50", scale_to_cf(base, DOWN50_CF))
save("v11_2_hedge_matched50", scale_to_cf(hedge, DOWN50_CF))
# v11.2 자연 레벨 및 down 사다리
save("v11_2_down0", base)
for r, nm in [(0.05, "v11_2_down50"), (0.10, "v11_2_down100")]:
    save(nm, uniform(base, r))
print("done", flush=True)
