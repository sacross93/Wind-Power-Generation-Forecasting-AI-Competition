"""v12 — 외부 공개예보(ECMWF/ICON) 다양성 멤버. 규정준수(Open-Meteo previous_day2, 리키지 없음).

근거: ECMWF ws100이 제공 예보보다 스킬 높고(2024 spearman 0.785 vs GFS850 0.754), 제공 예보와
      상관 0.82~0.88로 '진짜 다양'(기존 내 모델들은 서로 0.99). within-2024에서 l1+external +0.0037.
      → 외부는 '대체'가 아니라 '다양성 멤버'로 앙상블. l1 목적함수(external이 도움된 쪽).

주의: external은 2024+만 존재(2022-23 NaN, LGBM 처리). 2025 test 전기간 존재. 전체학습→2025 예측.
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
from ext_features import load_external, EXT_COLS

ROOT = "/Users/ascentai/Desktop/code/study/practice2"
FLOORS = M.FLOORS
DOWN50_CF = {"kpx_group_1": 0.4416, "kpx_group_2": 0.4471, "kpx_group_3": 0.4091}
G4G5 = GROUPS["G4_500"] + GROUPS["G5_stab"]
TRAIN_END = pd.Timestamp("2025-01-01 01:00:00")
ext = load_external()


def build_X(split):
    base = M.feats(split); extra = build_extra(split)
    X = base.join(extra[G4G5].reindex(base.index))
    return X.join(ext[EXT_COLS].reindex(X.index))


def turbine_full(Xtr, Xte, params, seeds, clip=1.2, tau=210):
    TURB = M._turb_energy(); GT = {0: range(0, 6), 1: range(6, 12), 2: range(12, 17)}
    rows = []
    for tid, (gidx, cap, energy) in TURB.items():
        e = energy.dropna(); idx = Xtr.index.intersection(e.index)
        if len(idx) == 0:
            continue
        Xr = Xtr.loc[idx].copy(); Xr["unit_id"] = tid; Xr["group_id"] = gidx
        age = (TRAIN_END - pd.DatetimeIndex(idx)).days.astype(float)
        rows.append((Xr, (e.loc[idx] / cap).clip(0, clip), pd.Series(np.exp(-age / float(tau)), index=idx)))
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


print("features (train+test) + external...", flush=True)
Xtr = build_X("train"); Xte = build_X("test"); te_idx = Xte.index

print("v12 external member: turbine l1 + G4G5 + ECMWF/ICON, 5 seeds...", flush=True)
turb = turbine_full(Xtr, Xte, {"objective": "l1", "n_jobs": 8}, (42, 7, 13, 21, 99))
base = {}
for g in TARGET_COLS:
    p = turb[g].rolling(3, center=True, min_periods=1).mean()
    base[g] = p.clip(lower=FLOORS[g] * CAPACITY_KWH[g], upper=CAPACITY_KWH[g])
print("v12 raw mean cf:", {g: round(float((base[g] / CAPACITY_KWH[g]).mean()), 4) for g in TARGET_COLS})


def scale_to_cf(preds, target):
    out = {}
    for g in TARGET_COLS:
        cap = CAPACITY_KWH[g]; fl = FLOORS[g] * cap
        p = preds[g].astype(float); ex = (p - fl).clip(lower=0); tgt = target[g] * cap; k = 1.0
        for _ in range(40):
            m = float((fl + k * ex).clip(fl, cap).mean())
            if abs(m - tgt) < 1.0:
                break
            k *= tgt / max(m, 1.0)
        out[g] = (fl + k * ex).clip(fl, cap)
    return out


samp = pd.read_csv(f"{ROOT}/sample_submission.csv", encoding="utf-8-sig", parse_dates=["forecast_kst_dtm"])
def save(name, preds):
    sub = samp.copy()
    for g in TARGET_COLS:
        sub[g] = preds[g].reindex(sub["forecast_kst_dtm"]).values
    assert sub[TARGET_COLS].isna().sum().sum() == 0 and (sub[TARGET_COLS] < 0).sum().sum() == 0
    sub.to_csv(f"{ROOT}/output/submission_{name}.csv", index=False, encoding="utf-8-sig")
    print(f"{name:26s}", {g: round(float((sub[g] / CAPACITY_KWH[g]).mean()), 4) for g in TARGET_COLS})

# external member at down50 level (for clean ensembling)
v12 = scale_to_cf(base, DOWN50_CF)
save("v12_ext_matched50", v12)

# ensemble with current best (ens3_442): add external diversity at modest weights
ens = pd.read_csv(f"{ROOT}/output/submission_ens3_442.csv", encoding="utf-8-sig").set_index(samp["forecast_kst_dtm"])
ensd = {g: ens[g] for g in TARGET_COLS}
for w in [0.2, 0.3, 0.4]:
    blend = {g: (1 - w) * ensd[g].values + w * v12[g].reindex(samp["forecast_kst_dtm"]).values for g in TARGET_COLS}
    save(f"ens_ext{int(w*100)}", {g: pd.Series(blend[g], index=te_idx) for g in TARGET_COLS})
print("done", flush=True)
