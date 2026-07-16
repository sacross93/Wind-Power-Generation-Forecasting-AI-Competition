"""Self-contained holdout harness (train 2022-2023 -> validate 2024 = foldB).

docs/13: fold A는 그룹3 학습 0건이라 신뢰 불가 -> foldB(2024)만 검증에 사용.
docs/12: 학습분포 조작(클리닝 등) 금지. 여기서는 '일반적으로 좋은 ML'만 비교한다.

용도: 모델/앙상블/후처리 변경을 2024 홀드아웃 총점으로 A/B. LB 대체가 아니라
      '명백한 개선/악화 선별'용. 최종 채택은 LB.
"""
import numpy as np
import pandas as pd
import lightgbm as lgb

from features import build_features_v2, load_labels, ROOT
from metric import CAPACITY_KWH, TARGET_COLS, group_metric

VAL = pd.Timestamp("2024-01-01 01:00:00")
FLOORS = {"kpx_group_1": 0.18, "kpx_group_2": 0.16, "kpx_group_3": 0.16}
LGB_BASE = dict(objective="l1", n_estimators=700, learning_rate=0.05, num_leaves=63,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
                min_child_samples=40, verbose=-1, n_jobs=8)


def add_inter(X):
    inter = {}
    for ws, sn, cs in [("ld_ws50max", "ld_wd_sin", "ld_wd_cos"),
                       ("ld_ws117", "ld_wd_sin", "ld_wd_cos"),
                       ("gf_ws850", "gf_wd850_sin", "gf_wd850_cos")]:
        inter[f"{ws}_x_sin"] = X[ws] * X[sn]
        inter[f"{ws}_x_cos"] = X[ws] * X[cs]
    return pd.concat([X, pd.DataFrame(inter)], axis=1)


def postprocess(p, g, smooth=True, floors=FLOORS):
    if smooth:
        p = p.rolling(3, center=True, min_periods=1).mean()
    return p.clip(lower=floors[g] * CAPACITY_KWH[g], upper=CAPACITY_KWH[g])


def score(preds_by_group, smooth=True, floors=FLOORS, verbose=False):
    """preds_by_group[g] = Series indexed by datetime (2024). foldB 총점."""
    labels = load_labels()
    nm, fi = [], []
    for g in TARGET_COLS:
        p = preds_by_group[g]
        p = p[p.index >= VAL]
        p = postprocess(p, g, smooth=smooth, floors=floors)
        y = labels[g].dropna().reindex(p.index).dropna()
        pv = p.reindex(y.index)
        a, b, n = group_metric(y.values, pv.values, CAPACITY_KWH[g])
        nm.append(a); fi.append(b)
        if verbose:
            print(f"  {g}: nMAE={a:.4f} FICR={b:.4f} n={n}")
    tot = 0.5 * (1 - np.mean(nm)) + 0.5 * np.mean(fi)
    return tot, 1 - np.mean(nm), np.mean(fi)


def train_lgb_foldB(X, params=None, seeds=(42, 7), ext_g3=False):
    """foldB LGB 예측 반환: dict[g] = Series(2024 예측 발전량)."""
    labels = load_labels()
    params = {**LGB_BASE, **(params or {})}
    out = {}
    for gi, g in enumerate(TARGET_COLS):
        y = labels[g].dropna()
        idx = X.index.intersection(y.index)
        tr = idx[idx < VAL]
        va = X.index[(X.index >= VAL) & (X.index <= "2025-01-01 00:00:00")]
        cf = (y.loc[tr] / CAPACITY_KWH[g])
        preds = []
        for s in seeds:
            m = lgb.LGBMRegressor(**params, random_state=s)
            m.fit(X.loc[tr], cf)
            preds.append(m.predict(X.loc[va]))
        p = np.clip(np.mean(preds, axis=0), 0, 1) * CAPACITY_KWH[g]
        out[g] = pd.Series(p, index=va)
    return out


if __name__ == "__main__":
    import time
    t = time.time()
    X = add_inter(build_features_v2("train"))
    print(f"features {time.time()-t:.1f}s", flush=True)
    t = time.time()
    lgb_p = train_lgb_foldB(X)
    print(f"lgb foldB train {time.time()-t:.1f}s", flush=True)
    tot, om, fi = score(lgb_p, verbose=True)
    print(f"LGB-only foldB: total={tot:.5f} 1-nMAE={om:.5f} FICR={fi:.5f}")
