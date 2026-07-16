"""베이스라인 오차 분석 — "어디서, 왜 틀리는가"를 정량화.

가설 목록 (분석 전에 세운 것, docs/02의 관찰에서 도출):
  H1. 모델이 평균으로 수축(shrinkage)해서 고출력 구간을 과소예측한다.
      -> 실측 구간별 편향(bias) 확인. MAE 학습의 전형적 증상.
  H2. FICR 손실은 특정 구간(중~고출력)에 집중된다.
      -> 실측 구간별 '놓친 정산금' 분해.
  H3. 그룹3의 열세는 데이터 부족 때문이다.
      -> 그룹1을 1년치로만 학습하면 그룹3만큼 나빠지는지 반사실 실험.
  H4. 오차가 계절/풍속 구간별로 몰려 있다 (겨울 강풍 램프).
      -> 월별/풍속구간별 오차 분해.
  H5. 잔차에 아직 설명 가능한 신호가 남아있다 (피처 부족).
      -> 잔차 vs 주요 피처 상관.
"""

import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from features import ROOT, build_base_features, load_labels
from metric import CAPACITY_KWH, TARGET_COLS, group_metric

val = pd.read_csv(f"{ROOT}/output/results/baseline_val_predictions.csv",
                  index_col=0, parse_dates=[0])
out = {}

# ---------------------------------------------------------------- H1
print("=" * 70)
print("[H1] 실측 출력 구간별 편향 — 평균 수축 가설")
for g in TARGET_COLS:
    cap = CAPACITY_KWH[g]
    d = val[[g, f"{g}_pred"]].dropna()
    d.columns = ["y", "p"]
    d["cf_bin"] = pd.cut(d["y"] / cap, [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.01])
    stat = d.groupby("cf_bin", observed=True).apply(
        lambda s: pd.Series({
            "bias%cap": (s["p"] - s["y"]).mean() / cap * 100,
            "mae%cap": (s["p"] - s["y"]).abs().mean() / cap * 100,
            "n": len(s)}), include_groups=False).round(2)
    print(f"\n  {g}:")
    print(stat.to_string())
    stat.index = stat.index.astype(str)
    out.setdefault("bias_by_level", {})[g] = stat.to_dict()

# ---------------------------------------------------------------- H2
print("\n" + "=" * 70)
print("[H2] FICR 손실 분해 — 놓친 정산금이 어느 출력 구간에 있나")
for g in TARGET_COLS:
    cap = CAPACITY_KWH[g]
    d = val[[g, f"{g}_pred"]].dropna()
    d.columns = ["y", "p"]
    d = d[d["y"] >= 0.1 * cap]  # 평가 대상만
    err = (d["p"] - d["y"]).abs() / cap
    price = np.select([err <= 0.06, err <= 0.08], [4.0, 3.0], default=0.0)
    d["lost"] = d["y"] * (4.0 - price)  # 시간별 놓친 정산금
    d["cf_bin"] = pd.cut(d["y"] / cap, [0.1, 0.3, 0.5, 0.7, 0.9, 1.01])
    lost = d.groupby("cf_bin", observed=True)["lost"].sum()
    tot = (d["y"] * 4.0).sum()
    within6 = float((err <= 0.06).mean())
    within8 = float((err <= 0.08).mean())
    print(f"  {g}: 시간 중 오차<=6%인 비율 {within6:.1%}, <=8% {within8:.1%} | 손실 분포: "
          + ", ".join(f"{k}: {v/tot:.1%}" for k, v in lost.items()))
    out.setdefault("ficr_loss", {})[g] = {"within6": within6, "within8": within8,
                                          "loss_share": {str(k): round(float(v / tot), 4) for k, v in lost.items()}}

# ---------------------------------------------------------------- H3
print("\n" + "=" * 70)
print("[H3] 반사실 실험 — 그룹1을 '2023년 1년치'로만 학습하면?")
X_all = build_base_features("train")
labels = load_labels()
params = dict(objective="l1", n_estimators=600, learning_rate=0.05, num_leaves=63,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=42, verbose=-1)
g = "kpx_group_1"
y = labels[g].dropna()
idx = X_all.index.intersection(y.index)
X, yg = X_all.loc[idx], y.loc[idx]
va = idx >= "2024-01-01 01:00:00"
res = {}
for name, tr_mask in [
    ("3년(2022-23) 학습", (idx < "2024-01-01 01:00:00")),
    ("1년(2023) 학습", (idx >= "2023-01-01 01:00:00") & (idx < "2024-01-01 01:00:00")),
]:
    m = lgb.LGBMRegressor(**params)
    m.fit(X[tr_mask], yg[tr_mask])
    pred = np.clip(m.predict(X[va]), 0, CAPACITY_KWH[g])
    nmae, ficr, n = group_metric(yg[va].values, pred, CAPACITY_KWH[g])
    res[name] = {"nmae": round(float(nmae), 4), "ficr": round(float(ficr), 4)}
    print(f"  {name}: nMAE={nmae:.4f}, FICR={ficr:.4f}")
out["counterfactual_g1_1yr"] = res

# ---------------------------------------------------------------- H4
print("\n" + "=" * 70)
print("[H4] 월별 nMAE (평가 대상 시간대만)")
mon_tbl = {}
for g in TARGET_COLS:
    cap = CAPACITY_KWH[g]
    d = val[[g, f"{g}_pred"]].dropna()
    d.columns = ["y", "p"]
    d = d[d["y"] >= 0.1 * cap]
    mon = ((d["p"] - d["y"]).abs() / cap).groupby(d.index.month).mean().round(3)
    mon_tbl[g] = mon
print(pd.DataFrame(mon_tbl).to_string())
out["nmae_by_month"] = {g: {str(k): float(v) for k, v in s.items()} for g, s in mon_tbl.items()}

# ---------------------------------------------------------------- H5
print("\n" + "=" * 70)
print("[H5] 잔차에 남은 신호 — 잔차 vs 피처 상관 (그룹1, 평가 대상만)")
d = val[["kpx_group_1", "kpx_group_1_pred"]].dropna()
resid = (d["kpx_group_1_pred"] - d["kpx_group_1"])
Xv = X_all.reindex(resid.index)
corr = Xv.apply(lambda c: c.corr(resid)).abs().sort_values(ascending=False)
print(corr.head(10).round(3).to_string())
out["resid_feature_corr_top"] = corr.head(10).round(4).to_dict()

# 잔차 자기상관 (시간적으로 뭉쳐 틀리는가)
ac1 = resid.autocorr(1)
ac24 = resid.autocorr(24)
print(f"\n  잔차 자기상관 lag1={ac1:.3f}, lag24={ac24:.3f} (높으면 이벤트성 연속 오차)")
out["resid_autocorr"] = {"lag1": round(float(ac1), 4), "lag24": round(float(ac24), 4)}

with open(f"{ROOT}/output/results/error_analysis.json", "w") as f:
    json.dump(out, f, ensure_ascii=False, indent=2, default=str)
print("\nsaved -> output/results/error_analysis.json")
