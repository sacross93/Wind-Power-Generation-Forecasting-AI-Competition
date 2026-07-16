"""v11 — 편향불변 정확도(matched-mean)에서 검증된 베이스 업그레이드.

근거 (docs/16):
  - 2024 홀드아웃은 lift를 보상해 정확도/편향을 못 가림. max-over-scale로 편향을 제거하니
    turbine(0.64078) > pooled(0.63527) > baseline(0.62843) — turbine/pooled는 '진짜 정확도'.
  - v9 실패는 quantile lift 탓이지 turbine 탓이 아님(v9는 group-direct+lift, turbine 미제출).

v11 = 0.70 turbine + 0.15 pooled + 0.15 TRF(기존 산출물)
  - turbine: 개별 터빈 에너지 타깃 pooled LGB(unit_id,group_id) -> 그룹합. l1(무편향).
  - pooled : group_id categorical pooled LGB. SCADA 비의존 보험.
  - TRF    : 기존 test_preds_nn.csv (독립 알고리즘 다양성).
  후처리: 3h 스무딩 -> floor(.18/.16/.16).

캘리브레이션: v11을 down50의 그룹별 평균 이용률에 맞춰(matched-mean) 저장 -> 첫 제출은
  '같은 편향, 더 나은 정확도'를 깨끗이 검증. 이후 down 사다리로 v11 고유 최적점 탐색.
"""
import numpy as np
import pandas as pd
import lightgbm as lgb

from features import ROOT, build_features_v2, load_labels
from metric import CAPACITY_KWH, TARGET_COLS
from harness import add_inter, LGB_BASE, FLOORS

VAL = pd.Timestamp("2024-01-01 01:00:00")  # (미사용, 전체학습)
labels = load_labels()

print("features (train+test)...", flush=True)
Xtr = add_inter(build_features_v2("train"))
Xte = add_inter(build_features_v2("test"))
te_idx = Xte.index

DOWN50_CF = {"kpx_group_1": 0.4416, "kpx_group_2": 0.4471, "kpx_group_3": 0.4091}


def turbine_preds():
    vestas = pd.read_csv(f"{ROOT}/train/scada_vestas_train.csv", encoding="utf-8-sig", parse_dates=["kst_dtm"]).set_index("kst_dtm")
    unison = pd.read_csv(f"{ROOT}/train/scada_unison_train.csv", encoding="utf-8-sig", parse_dates=["kst_dtm"]).set_index("kst_dtm")
    specs = ([(0, "vestas", i, 3600.0, 600.0) for i in range(1, 7)]
             + [(1, "vestas", i, 3600.0, 600.0) for i in range(7, 13)]
             + [(2, "unison", i, 4200.0, 700.0) for i in range(1, 6)])
    TURB = {}
    for tid, (gidx, src, i, cap, pmax) in enumerate(specs):
        df = vestas if src == "vestas" else unison
        p = df[f"{src}_wtg{i:02d}_power_kw10m"].where(lambda s: (s >= 0) & (s <= pmax * 1.05))
        h = p.resample("h", label="right", closed="right").agg(["sum", "count"])
        TURB[tid] = (gidx, cap, h["sum"].where(h["count"] >= 6))
    rows = []
    for tid, (gidx, cap, energy) in TURB.items():
        e = energy.dropna(); idx = Xtr.index.intersection(e.index)
        if len(idx) == 0:
            continue
        Xg = Xtr.loc[idx].copy(); Xg["unit_id"] = tid; Xg["group_id"] = gidx
        rows.append((Xg, (e.loc[idx] / cap).clip(0, 1.2),
                     pd.Series(np.where(idx < "2023-01-01", 0.5, 1.0), index=idx), pd.Series(tid, index=idx)))
    Xpt, ypt, wpt, _ = (pd.concat(z) for z in zip(*rows))
    models = [lgb.LGBMRegressor(**{**LGB_BASE, "n_jobs": 8}, random_state=sd)
              .fit(Xpt, ypt, sample_weight=wpt, categorical_feature=["unit_id", "group_id"]) for sd in (42, 7, 13)]
    GT = {0: range(0, 6), 1: range(6, 12), 2: range(12, 17)}
    out = {}
    for gi, g in enumerate(TARGET_COLS):
        s = pd.Series(0.0, index=te_idx)
        for tid in GT[gi]:
            cap = TURB[tid][1]
            Xv = Xte.copy(); Xv["unit_id"] = tid; Xv["group_id"] = gi
            pr = np.mean([m.predict(Xv) for m in models], axis=0)
            s = s.add(pd.Series(np.clip(pr, 0, 1.2) * cap, index=te_idx), fill_value=0)
        out[g] = s.clip(0, CAPACITY_KWH[g])
    return out


def pooled_preds():
    pp = dict(num_leaves=31, min_child_samples=150, n_jobs=8)
    rows = []
    for gi, g in enumerate(TARGET_COLS):
        y = labels[g].dropna(); idx = Xtr.index.intersection(y.index)
        Xg = Xtr.loc[idx].copy(); Xg["group_id"] = gi
        rows.append((Xg, (y.loc[idx] / CAPACITY_KWH[g]),
                     pd.Series(np.where(idx < "2023-01-01", 0.5, 1.0), index=idx)))
    Xp, yp, wp = (pd.concat(z) for z in zip(*rows))
    models = [lgb.LGBMRegressor(**{**LGB_BASE, **pp}, random_state=s).fit(Xp, yp, sample_weight=wp, categorical_feature=["group_id"]) for s in (42, 7)]
    out = {}
    for gi, g in enumerate(TARGET_COLS):
        Xv = Xte.copy(); Xv["group_id"] = gi
        pr = np.mean([m.predict(Xv) for m in models], axis=0)
        out[g] = pd.Series(np.clip(pr, 0, 1.1) * CAPACITY_KWH[g], index=te_idx)
    return out


print("turbine member...", flush=True)
turb = turbine_preds()
print("pooled member...", flush=True)
pool = pooled_preds()
nn = pd.read_csv(f"{ROOT}/output/results/test_preds_nn.csv", index_col=0, parse_dates=True)
trf = {g: nn[f"trf_{g}"].reindex(te_idx) for g in TARGET_COLS}

# blend + postproc
W = (0.70, 0.15, 0.15)
base = {}
for g in TARGET_COLS:
    p = W[0] * turb[g] + W[1] * pool[g] + W[2] * trf[g]
    p = p.rolling(3, center=True, min_periods=1).mean()
    base[g] = p.clip(lower=FLOORS[g] * CAPACITY_KWH[g], upper=CAPACITY_KWH[g])

print("\nv11 raw mean cf:", {g: round(float((base[g] / CAPACITY_KWH[g]).mean()), 4) for g in TARGET_COLS})


def save(name, preds):
    sub = pd.read_csv(f"{ROOT}/sample_submission.csv", encoding="utf-8-sig", parse_dates=["forecast_kst_dtm"])
    for g in TARGET_COLS:
        sub[g] = preds[g].reindex(sub["forecast_kst_dtm"]).values
    assert sub[TARGET_COLS].isna().sum().sum() == 0
    sub.to_csv(f"{ROOT}/output/submission_{name}.csv", index=False, encoding="utf-8-sig")
    print(f"{name:22s} mean_cf={{{', '.join(f'{g[-1]}:{float((sub[g]/CAPACITY_KWH[g]).mean()):.4f}' for g in TARGET_COLS)}}}")


def scale_to_cf(preds, target_cf):
    """그룹별로 floor 위 예측을 스케일해 평균 cf를 target에 맞춤."""
    out = {}
    for g in TARGET_COLS:
        cap = CAPACITY_KWH[g]; fl = FLOORS[g] * cap
        p = preds[g].astype(float)
        excess = (p - fl).clip(lower=0)
        cur = float((p / cap).mean()); tgt = target_cf[g] * cap
        # solve k: mean(fl + k*excess) = tgt  -> k = (tgt - fl_mean_effective)... floor로 clip돼 근사 반복
        k = 1.0
        for _ in range(30):
            cand = (fl + k * excess).clip(fl, cap)
            m = float(cand.mean())
            if abs(m - tgt) < 1.0:
                break
            k *= tgt / max(m, 1.0)
        out[g] = (fl + k * excess).clip(fl, cap)
    return out


# 첫 제출: down50과 평균 일치 (정확도만 비교)
v11_matched = scale_to_cf(base, DOWN50_CF)
save("v11_matched50", v11_matched)

# v11 자체 down 사다리 (v11이 이기면 여기서 최적화)
def uniform(preds, rate):
    out = {}
    for g in TARGET_COLS:
        cap = CAPACITY_KWH[g]; fl = FLOORS[g] * cap
        p = preds[g].astype(float)
        out[g] = (fl + (p - fl).clip(lower=0) * (1 - rate)).clip(fl, cap)
    return out

for r, nm in [(0.0, "v11_down0"), (0.05, "v11_down50"), (0.08, "v11_down80"), (0.11, "v11_down110")]:
    save(nm, uniform(base, r))
