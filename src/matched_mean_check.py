"""편향 무관 정확도 비교 (matched-mean / max-over-scale).

문제: 2024 홀드아웃은 '예측 올리기(lift)'를 보상 -> 어떤 모델이든 lift하면 foldB가 오른다.
      그래서 foldB 우열이 '정확도 개선'인지 '단순 상향편향'인지 구분 안 됨.

해법: 각 모델 예측에 균일 스케일 k를 걸어 스윕하고, 그 모델의 '최적 스케일에서의 foldB'를
      비교한다. 두 모델이 편향만 다르면 각자 최적화 후 foldB가 같아진다. foldB max가
      다르면 그건 '형태/정확도'의 차이다(편향 불변). => 진짜 정확도 순위.

이게 v11을 만들 가치가 있는지(=v4보다 정확한 베이스가 존재하는지)를 결정한다.
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.ensemble import HistGradientBoostingRegressor

from features import ROOT, build_features_v2, load_labels
from metric import CAPACITY_KWH, TARGET_COLS, group_metric
from harness import add_inter, LGB_BASE, FLOORS

VAL = pd.Timestamp("2024-01-01 01:00:00")
END = pd.Timestamp("2025-01-01 00:00:00")
labels = load_labels()


def pp(p, g):
    p = p.rolling(3, center=True, min_periods=1).mean()
    return p.clip(lower=FLOORS[g] * CAPACITY_KWH[g], upper=CAPACITY_KWH[g])


def score_scaled(preds, k):
    """예측 전체를 k배(floor 전) 후 후처리, foldB 총점."""
    nm, fi = [], []
    for g in TARGET_COLS:
        p = preds[g]; p = p[(p.index >= VAL) & (p.index <= END)]
        p = pp(p * k, g)
        y = labels[g].dropna().reindex(p.index).dropna()
        a, b, _ = group_metric(y.values, p.reindex(y.index).values, CAPACITY_KWH[g])
        nm.append(a); fi.append(b)
    return 0.5 * (1 - np.mean(nm)) + 0.5 * np.mean(fi), 1 - np.mean(nm), np.mean(fi)


def max_over_scale(preds, name):
    best = (1.0, -1, 0, 0)
    for k in np.arange(0.80, 1.201, 0.01):
        t, o, f = score_scaled(preds, k)
        if t > best[1]:
            best = (round(k, 2), t, o, f)
    print(f"{name:26s} max_foldB={best[1]:.5f} @k={best[0]:.2f}  (1-nMAE={best[2]:.5f} FICR={best[3]:.5f})")
    return best


# ---------- build members on foldB (train 2022-23 -> predict 2024) ----------
print("features...", flush=True)
X = add_inter(build_features_v2("train"))
va_idx = X.index[(X.index >= VAL) & (X.index <= END)]


def lgb_member(params, name, pooled=False):
    p_params = {**LGB_BASE, **params, "n_jobs": 6}
    if not pooled:
        out = {}
        for g in TARGET_COLS:
            y = labels[g].dropna(); idx = X.index.intersection(y.index); tr = idx[idx < VAL]
            pr = np.mean([lgb.LGBMRegressor(**p_params, random_state=s).fit(X.loc[tr], y.loc[tr] / CAPACITY_KWH[g]).predict(X.loc[va_idx]) for s in (42, 7)], axis=0)
            out[g] = pd.Series(np.clip(pr, 0, 1.1) * CAPACITY_KWH[g], index=va_idx)
        return out
    # pooled with group_id categorical, recency weight
    rows = []
    for gi, g in enumerate(TARGET_COLS):
        y = labels[g].dropna(); idx = X.index.intersection(y.index)
        Xg = X.loc[idx].copy(); Xg["group_id"] = gi
        w = pd.Series(np.where(idx < "2023-01-01", 0.5, 1.0), index=idx)
        rows.append((Xg, (y.loc[idx] / CAPACITY_KWH[g]), w, pd.Series(gi, index=idx)))
    Xp, yp, wp, gp = (pd.concat(z) for z in zip(*rows))
    tr = Xp.index < VAL
    models = [lgb.LGBMRegressor(**p_params, random_state=s).fit(Xp[tr], yp[tr], sample_weight=wp[tr], categorical_feature=["group_id"]) for s in (42, 7)]
    out = {}
    for gi, g in enumerate(TARGET_COLS):
        Xv = X.loc[va_idx].copy(); Xv["group_id"] = gi
        pr = np.mean([m.predict(Xv) for m in models], axis=0)
        out[g] = pd.Series(np.clip(pr, 0, 1.1) * CAPACITY_KWH[g], index=va_idx)
    return out


def hgb_member():
    out = {}
    for g in TARGET_COLS:
        y = labels[g].dropna(); idx = X.index.intersection(y.index); tr = idx[idx < VAL]
        m = HistGradientBoostingRegressor(loss="absolute_error", max_iter=600, learning_rate=0.05,
                                          max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=0.0)
        m.fit(X.loc[tr], y.loc[tr] / CAPACITY_KWH[g])
        out[g] = pd.Series(np.clip(m.predict(X.loc[va_idx]), 0, 1.1) * CAPACITY_KWH[g], index=va_idx)
    return out


def turbine_member():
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
        e = energy.dropna(); idx = X.index.intersection(e.index)
        if len(idx) == 0:
            continue
        Xg = X.loc[idx].copy(); Xg["unit_id"] = tid; Xg["group_id"] = gidx
        rows.append((Xg, (e.loc[idx] / cap).clip(0, 1.2), pd.Series(np.where(idx < "2023-01-01", 0.5, 1.0), index=idx),
                     pd.Series(tid, index=idx), pd.Series(idx, index=idx)))
    Xpt, ypt, wpt, tid_s, t_s = (pd.concat(z) for z in zip(*rows))
    trt = t_s < VAL
    models = [lgb.LGBMRegressor(**{**LGB_BASE, "n_jobs": 6}, random_state=sd).fit(Xpt[trt.values], ypt[trt.values], sample_weight=wpt[trt.values], categorical_feature=["unit_id", "group_id"]) for sd in (42, 7)]
    GT = {0: range(0, 6), 1: range(6, 12), 2: range(12, 17)}
    out = {}
    for gi, g in enumerate(TARGET_COLS):
        s = pd.Series(0.0, index=va_idx)
        for tid in GT[gi]:
            cap = TURB[tid][1]
            Xv = X.loc[va_idx].copy(); Xv["unit_id"] = tid; Xv["group_id"] = gi
            pr = np.mean([m.predict(Xv) for m in models], axis=0)
            s = s.add(pd.Series(np.clip(pr, 0, 1.2) * cap, index=va_idx), fill_value=0)
        out[g] = s.clip(0, CAPACITY_KWH[g])
    return out


print("baseline l1...", flush=True)
base = lgb_member({}, "baseline_l1")
print("regularized...", flush=True)
reg = lgb_member(dict(num_leaves=31, n_estimators=1200, colsample_bytree=0.9, subsample=0.7, min_child_samples=200), "reg")
print("pooled...", flush=True)
pool = lgb_member(dict(num_leaves=31, min_child_samples=150), "pooled", pooled=True)
print("hgb...", flush=True)
hgb = hgb_member()
print("turbine...", flush=True)
turb = turbine_member()

print("\n=== RAW foldB (default floor/smooth, k=1.0) ===")
for nm, pr in [("baseline_l1", base), ("reg", reg), ("pooled", pool), ("hgb", hgb), ("turbine", turb)]:
    t, o, f = score_scaled(pr, 1.0)
    print(f"{nm:26s} foldB={t:.5f} (1-nMAE={o:.5f} FICR={f:.5f})")

print("\n=== BIAS-INVARIANT accuracy (max over uniform scale k) ===")
res = {}
for nm, pr in [("baseline_l1", base), ("reg", reg), ("pooled", pool), ("hgb", hgb), ("turbine", turb)]:
    res[nm] = max_over_scale(pr, nm)

# blends at matched scale
print("\n=== blends (max over scale) ===")
def blend(ws, members):
    return {g: sum(w * m[g] for w, m in zip(ws, members)) for g in TARGET_COLS}
for label, ws, mem in [("0.5base+0.5pool", (0.5, 0.5), (base, pool)),
                       ("0.4base+0.4pool+0.2hgb", (0.4, 0.4, 0.2), (base, pool, hgb)),
                       ("0.34x3(base,pool,hgb)", (0.34, 0.33, 0.33), (base, pool, hgb))]:
    max_over_scale(blend(ws, mem), label)
