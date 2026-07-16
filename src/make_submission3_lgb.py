"""3차 제출 1/3 — LightGBM 테스트 예측 (lightgbm 전용 프로세스).

  base : v2+inter, α{0.7,0.8,0.9} x 5시드 (그룹1·2용 + NN블렌드 베이스)
  ext  : base + 압축 외부 5피처 (그룹3용, X3/X4 검증 결과)
출력: output/results/test_preds_lgb.csv (base_*, ext_* 컬럼)
"""

import numpy as np
import pandas as pd
import lightgbm as lgb

from features import ROOT, build_features_v2, load_labels
from metric import CAPACITY_KWH, TARGET_COLS

SEEDS = (42, 7, 2026, 555, 91)
ALPHAS = [0.7, 0.8, 0.9]
LGB_P = dict(objective="quantile", n_estimators=800, learning_rate=0.05, num_leaves=63,
             subsample=0.8, subsample_freq=1, colsample_bytree=0.7, min_child_samples=40,
             verbose=-1, n_jobs=8)
labels = load_labels()


def add_inter(X):
    inter = {}
    for ws, sn, cs in [("ld_ws50max", "ld_wd_sin", "ld_wd_cos"), ("ld_ws117", "ld_wd_sin", "ld_wd_cos"),
                       ("gf_ws850", "gf_wd850_sin", "gf_wd850_cos")]:
        inter[f"{ws}_x_sin"] = X[ws] * X[sn]
        inter[f"{ws}_x_cos"] = X[ws] * X[cs]
    return pd.concat([X, pd.DataFrame(inter)], axis=1)


def add_ext(X):
    ec = pd.read_csv(f"{ROOT}/external/ecmwf.csv", index_col=0, parse_dates=True)
    ic = pd.read_csv(f"{ROOT}/external/icon.csv", index_col=0, parse_dates=True)
    e = pd.DataFrame(index=ec.index)
    e["ic_ws120"] = ic["wind_speed_120m"] / 3.6
    e["ic_ws120_cu"] = e["ic_ws120"] ** 3
    e["ec_ws100"] = ec["wind_speed_100m"] / 3.6
    e["ext_spread"] = e["ic_ws120"] - e["ec_ws100"]
    e["ic_gust"] = ic["wind_gusts_10m"] / 3.6
    return X.join(e.reindex(X.index))


print("피처 생성...", flush=True)
Xtr_b = add_inter(build_features_v2("train"))
Xte_b = add_inter(build_features_v2("test"))
Xtr_e = add_ext(Xtr_b)
Xte_e = add_ext(Xte_b)

out = pd.DataFrame(index=Xte_b.index)
for variant, Xtr, Xte in [("base", Xtr_b, Xte_b), ("ext", Xtr_e, Xte_e)]:
    rows_X, rows_y, rows_w = [], [], []
    for gi, g in enumerate(TARGET_COLS):
        y = labels[g].dropna()
        idx = Xtr.index.intersection(y.index)
        Xg = Xtr.loc[idx].copy()
        Xg["group_id"] = gi
        rows_X.append(Xg)
        rows_y.append(y.loc[idx] / CAPACITY_KWH[g])
        rows_w.append(pd.Series(np.where(idx < "2023-01-01", 0.5, 1.0), index=idx))
    Xp, yp, wp = pd.concat(rows_X), pd.concat(rows_y), pd.concat(rows_w)
    print(f"[{variant}] 학습 {len(Xp)}행 x {Xp.shape[1]}피처", flush=True)
    models = [(a, sd, lgb.LGBMRegressor(**LGB_P, alpha=a, random_state=sd)
               .fit(Xp, yp, sample_weight=wp, categorical_feature=["group_id"]))
              for a in ALPHAS for sd in SEEDS]
    for gi, g in enumerate(TARGET_COLS):
        Xt = Xte.copy()
        Xt["group_id"] = gi
        Xt = Xt[Xp.columns]
        pv = np.mean([m.predict(Xt) for _, _, m in models], axis=0)
        out[f"{variant}_{g}"] = np.clip(pv * CAPACITY_KWH[g], 0, CAPACITY_KWH[g])
        print(f"  {variant} {g} 완료", flush=True)

out.to_csv(f"{ROOT}/output/results/test_preds_lgb.csv")
print("saved -> output/results/test_preds_lgb.csv", flush=True)
