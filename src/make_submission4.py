"""4차 제출 — 물리 멤버 테스트 예측 + 4멤버 블렌드 (lightgbm 프로세스, torch 불필요).

레시피 (exp_round5b 합동 탐색, 양 폴드 제약 통과):
  g1/g2 : 0.75 x LGB(base) + 0.20 x TRF + 0.05 x PHYS
  g3    : 0.75 x LGB(ext)  + 0.20 x TRF + 0.05 x PHYS
  후처리: 3h 스무딩 -> floor(0.18/0.16/0.16) -> 클리핑
LGB/TRF 테스트 예측은 기존 산출물(test_preds_lgb.csv, test_preds_nn.csv) 재사용.
"""

import numpy as np
import pandas as pd
import lightgbm as lgb

from features import ROOT, build_features_v2, load_labels
from metric import CAPACITY_KWH, TARGET_COLS

W = {"lgb": 0.75, "trf": 0.20, "phys": 0.05}
FLOORS = {"kpx_group_1": 0.18, "kpx_group_2": 0.16, "kpx_group_3": 0.16}
labels = load_labels()


def add_inter(X):
    inter = {}
    for ws, sn, cs in [("ld_ws50max", "ld_wd_sin", "ld_wd_cos"), ("ld_ws117", "ld_wd_sin", "ld_wd_cos"),
                       ("gf_ws850", "gf_wd850_sin", "gf_wd850_cos")]:
        inter[f"{ws}_x_sin"] = X[ws] * X[sn]
        inter[f"{ws}_x_cos"] = X[ws] * X[cs]
    return pd.concat([X, pd.DataFrame(inter)], axis=1)


print("물리 멤버: 풍속 모델 학습 + 파워커브 (전체 train)", flush=True)
Xtr = add_inter(build_features_v2("train"))
Xte = add_inter(build_features_v2("test"))

vestas = pd.read_csv(f"{ROOT}/train/scada_vestas_train.csv", encoding="utf-8-sig",
                     parse_dates=["kst_dtm"]).set_index("kst_dtm")
unison = pd.read_csv(f"{ROOT}/train/scada_unison_train.csv", encoding="utf-8-sig",
                     parse_dates=["kst_dtm"]).set_index("kst_dtm")
ws_g = {
    "kpx_group_1": vestas[[f"vestas_wtg{i:02d}_ws" for i in range(1, 7)]].mean(axis=1),
    "kpx_group_2": vestas[[f"vestas_wtg{i:02d}_ws" for i in range(7, 13)]].mean(axis=1),
    "kpx_group_3": unison[[f"unison_wtg{i:02d}_ws" for i in range(1, 6)]].mean(axis=1),
}
ws_g = {g: s.resample("h", label="right", closed="right").mean() for g, s in ws_g.items()}

rows = []
for gi, g in enumerate(TARGET_COLS):
    t = ws_g[g].dropna()
    idx = Xtr.index.intersection(t.index)
    Xg = Xtr.loc[idx].copy()
    Xg["group_id"] = gi
    rows.append((Xg, t.loc[idx], pd.Series(np.where(idx < "2023-01-01", 0.5, 1.0), index=idx),
                 pd.Series(gi, index=idx)))
Xw, yw, ww, gw = (pd.concat(x) for x in zip(*rows))

WS_P = dict(objective="l1", n_estimators=600, learning_rate=0.05, num_leaves=63,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.7, min_child_samples=40,
            verbose=-1, n_jobs=8)
m_ws = lgb.LGBMRegressor(**WS_P, random_state=42)
m_ws.fit(Xw, yw, sample_weight=ww, categorical_feature=["group_id"])

rho_tr, rho_te = Xtr["air_density"], Xte["air_density"]
rho0 = float(rho_tr.mean())
bins = np.arange(0, 30.5, 0.5)

phys_te = {}
for gi, g in enumerate(TARGET_COLS):
    t = ws_g[g].dropna()
    idx = Xtr.index.intersection(t.index)
    ws_eff = t.loc[idx] * (rho_tr.loc[idx] / rho0) ** (1 / 3)
    cf = (labels[g] / CAPACITY_KWH[g]).reindex(idx)
    j = pd.DataFrame({"ws": ws_eff, "cf": cf}).dropna()
    pc = j.groupby(pd.cut(j["ws"], bins, labels=bins[:-1] + 0.25), observed=False)["cf"].median()
    pc = pc.astype(float).interpolate().fillna(0.0)
    Xt = Xte.copy()
    Xt["group_id"] = gi
    ws_hat = pd.Series(m_ws.predict(Xt[Xw.columns]), index=Xte.index)
    ws_hat_eff = ws_hat * (rho_te / rho0) ** (1 / 3)
    phys_te[g] = pd.Series(np.interp(ws_hat_eff, bins[:-1] + 0.25, pc.values),
                           index=Xte.index).clip(0, 1) * CAPACITY_KWH[g]
print("물리 멤버 테스트 예측 완료", flush=True)

# ---------------- 블렌드
lgbp = pd.read_csv(f"{ROOT}/output/results/test_preds_lgb.csv", index_col=0, parse_dates=True)
nnp = pd.read_csv(f"{ROOT}/output/results/test_preds_nn.csv", index_col=0, parse_dates=True)
sub = pd.read_csv(f"{ROOT}/sample_submission.csv", encoding="utf-8-sig", parse_dates=["forecast_kst_dtm"])

for g in TARGET_COLS:
    base = lgbp[("ext_" if g == "kpx_group_3" else "base_") + g]
    p = W["lgb"] * base + W["trf"] * nnp[f"trf_{g}"] + W["phys"] * phys_te[g]
    p = p.rolling(3, center=True, min_periods=1).mean()
    p = p.clip(lower=FLOORS[g] * CAPACITY_KWH[g], upper=CAPACITY_KWH[g])
    sub[g] = p.reindex(sub["forecast_kst_dtm"]).values

assert sub[TARGET_COLS].isna().sum().sum() == 0
sub.to_csv(f"{ROOT}/output/submission_v4.csv", index=False, encoding="utf-8-sig")
cfm = {g: round(float((sub[g] / CAPACITY_KWH[g]).mean()), 3) for g in TARGET_COLS}
print(f"submission_v4.csv 저장 (평균 이용률 {cfm})", flush=True)
