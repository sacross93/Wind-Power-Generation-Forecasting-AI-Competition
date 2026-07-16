"""EDA 2단계: 바람-발전량 관계 (파워커브) 분석.

질문 목록:
  Q1. SCADA 10분 power를 시간 단위로 합치면 라벨(KPX 발전량)과 일치하는가?
      -> 일치한다면 "그룹 발전량 = 터빈 파워커브의 합"이므로 물리 기반 접근이 유효.
  Q2. 터빈별 파워커브 모양은? (cut-in, rated 풍속, cut-out 존재 여부)
  Q3. 풍향에 따라 파워커브가 달라지는가? (산악 지형 wake/터뷸런스 효과)
  Q4. SCADA 풍속의 그룹 내 터빈 간 상관은? (하나의 대표 풍속으로 요약 가능한가)

[분석 중 발견한 이상 신호와 해결 과정 — 히스토리]
  1차 실행에서 Q1 결과가 이상했다:
    - UNISON power 시간합 vs 라벨 corr = 0.9966 (정상)
    - VESTAS power 시간합 vs 라벨 corr = 0.001 (!!)
  가설 검증 순서:
    (a) vestas ws vs unison ws 동시간 corr = 0.963 -> 시간축은 정상
    (b) vestas ws vs 자기 power corr = 0.02 -> power 컬럼만 문제
    (c) power 값 범위 확인: min/max = ±51,770,425 (물리적으로 불가능한 이상치)
    (d) 유효범위 [0, 700]으로 필터 후 12터빈 행합 vs 라벨(g1+g2) corr = 0.9998 (!)
  결론: VESTAS power 값의 16.8%가 오염된 이상치. 필터링하면 완전히 유효한 데이터.
  단위도 확인: power_kw10m = "10분 구간 에너지(kWh)". V126 3.6MW -> 최대 600,
  U136 4.2MW -> 최대 700. 시간 발전량 = 6개 구간의 '합'(평균 아님).
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False

ROOT = "/Users/ascentai/Desktop/code/study/practice2"
CAP = {"kpx_group_1": 21600, "kpx_group_2": 21600, "kpx_group_3": 21000}

labels = pd.read_csv(f"{ROOT}/train/train_labels.csv", encoding="utf-8-sig", parse_dates=["kst_dtm"]).set_index("kst_dtm")
vestas = pd.read_csv(f"{ROOT}/train/scada_vestas_train.csv", encoding="utf-8-sig", parse_dates=["kst_dtm"]).set_index("kst_dtm")
unison = pd.read_csv(f"{ROOT}/train/scada_unison_train.csv", encoding="utf-8-sig", parse_dates=["kst_dtm"]).set_index("kst_dtm")

out = {}

# SCADA power 정제: 물리적 유효범위 밖 값(이상치 16.8%)을 NaN 처리
# power_kw10m = 10분 구간 에너지(kWh). 최대 = 정격출력/6 (V126: 600, U136: 700)
PMAX = {"vestas": 600.0, "unison": 700.0}
for df, key in [(vestas, "vestas"), (unison, "unison")]:
    pcols = df.filter(like="power").columns
    df[pcols] = df[pcols].where((df[pcols] >= 0) & (df[pcols] <= PMAX[key] * 1.05))

# ---------------------------------------------------------------- Q1
print("=" * 70)
print("[Q1] SCADA 시간 합계 vs KPX 라벨 일치 여부 (정제 후)")
# kst_dtm이 구간 종료 시각 -> 시각 h의 라벨 = (h-1, h] 구간 10분 에너지 6개의 '합'
g1_cols = [f"vestas_wtg{i:02d}_power_kw10m" for i in range(1, 7)]
g2_cols = [f"vestas_wtg{i:02d}_power_kw10m" for i in range(7, 13)]
g3_cols = [f"unison_wtg{i:02d}_power_kw10m" for i in range(1, 6)]

hourly = {}
for name, df, cols in [("kpx_group_1", vestas, g1_cols), ("kpx_group_2", vestas, g2_cols), ("kpx_group_3", unison, g3_cols)]:
    s = df[cols].sum(axis=1, min_count=len(cols))  # 단지 합계 (kWh/10분), 결측 있으면 NaN
    h = s.resample("h", label="right", closed="right").agg(["sum", "count"])
    energy = h["sum"]  # 시간 에너지(kWh) = 6개 구간 합
    energy[h["count"] < 6] = np.nan
    hourly[name] = energy

for g in CAP:
    cmp = pd.DataFrame({"label": labels[g], "scada": hourly[g]}).dropna()
    corr = cmp["label"].corr(cmp["scada"])
    mae_ratio = (cmp["label"] - cmp["scada"]).abs().mean() / CAP[g]
    ratio = (cmp["scada"] / cmp["label"].replace(0, np.nan)).median()
    print(f"  {g}: corr={corr:.4f}, |diff|/용량={mae_ratio:.4f}, scada/label 중앙비율={ratio:.3f}, n={len(cmp)}")
    out.setdefault("scada_vs_label", {})[g] = {"corr": round(float(corr), 4), "nmae_diff": round(float(mae_ratio), 4), "median_ratio": round(float(ratio), 4)}

# ---------------------------------------------------------------- Q2
print("\n" + "=" * 70)
print("[Q2] 파워커브 (그룹 대표: 터빈 평균 풍속 vs 그룹 발전량)")
g1_ws = vestas[[f"vestas_wtg{i:02d}_ws" for i in range(1, 7)]].mean(axis=1)
g2_ws = vestas[[f"vestas_wtg{i:02d}_ws" for i in range(7, 13)]].mean(axis=1)
g3_ws = unison[[f"unison_wtg{i:02d}_ws" for i in range(1, 6)]].mean(axis=1)

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
pc_table = {}
for ax, g, ws in zip(axes, CAP, [g1_ws, g2_ws, g3_ws]):
    ws_h = ws.resample("h", label="right", closed="right").mean()
    cmp = pd.DataFrame({"ws": ws_h, "p": labels[g] / CAP[g]}).dropna()
    ax.scatter(cmp["ws"], cmp["p"], s=1, alpha=0.15, color="steelblue")
    # binned median
    bins = np.arange(0, 26, 0.5)
    med = cmp.groupby(pd.cut(cmp["ws"], bins), observed=True)["p"].median()
    ctr = [b.mid for b in med.index]
    ax.plot(ctr, med.values, "r-", lw=2)
    ax.set_title(f"{g} 파워커브")
    ax.set_xlabel("SCADA 평균 풍속 (m/s)")
    ax.set_ylabel("이용률")
    pc_table[g] = pd.Series(med.values, index=[float(c) for c in ctr])
    # cut-in / rated 추정
    cut_in = next((c for c, v in zip(ctr, med.values) if v > 0.02), None)
    rated = next((c for c, v in zip(ctr, med.values) if v > 0.95), None)
    high = cmp[cmp["ws"] > 20]["p"]
    print(f"  {g}: cut-in≈{cut_in}, rated≈{rated} m/s, 풍속>20m/s 구간 평균 이용률={high.mean() if len(high) else float('nan'):.3f} (n={len(high)})")
    out.setdefault("power_curve", {})[g] = {"cut_in": cut_in, "rated_ws": rated, "n_over20": int(len(high))}
fig.tight_layout()
fig.savefig(f"{ROOT}/output/figures/eda02_power_curves.png", dpi=110)

# ---------------------------------------------------------------- Q3
print("\n" + "=" * 70)
print("[Q3] 풍향별 파워커브 차이 (그룹1, 풍속 6~10 m/s 구간의 이용률)")
wd1 = vestas[[f"vestas_wtg{i:02d}_wd" for i in range(1, 7)]].apply(
    lambda c: np.deg2rad(c)).apply(np.sin).mean(axis=1)  # 임시
# 제대로: 벡터 평균 풍향
sin_m = np.sin(np.deg2rad(vestas[[f"vestas_wtg{i:02d}_wd" for i in range(1, 7)]])).mean(axis=1)
cos_m = np.cos(np.deg2rad(vestas[[f"vestas_wtg{i:02d}_wd" for i in range(1, 7)]])).mean(axis=1)
wd1 = (np.rad2deg(np.arctan2(sin_m, cos_m)) + 360) % 360
df3 = pd.DataFrame({"ws": g1_ws.resample("h", label="right", closed="right").mean(),
                    "wd": pd.Series(wd1, index=vestas.index).resample("h", label="right", closed="right").mean(),
                    "p": labels["kpx_group_1"] / CAP["kpx_group_1"]}).dropna()
sel = df3[(df3["ws"] >= 6) & (df3["ws"] <= 10)]
sector = pd.cut(sel["wd"], bins=np.arange(0, 361, 45))
sec_stat = sel.groupby(sector, observed=True)["p"].agg(["mean", "count"]).round(3)
print(sec_stat.to_string())
out["direction_effect_6_10ms"] = {str(k): {"mean": float(v["mean"]), "n": int(v["count"])} for k, v in sec_stat.iterrows()}

# ---------------------------------------------------------------- Q4
print("\n" + "=" * 70)
print("[Q4] 그룹 내 터빈 풍속 상관 (10분 단위)")
for name, df, pre, rng in [("VESTAS", vestas, "vestas", range(1, 13)), ("UNISON", unison, "unison", range(1, 6))]:
    ws_cols = [f"{pre}_wtg{i:02d}_ws" for i in rng]
    c = df[ws_cols].corr()
    tri = c.values[np.triu_indices(len(ws_cols), 1)]
    print(f"  {name}: 터빈 간 풍속 상관 평균={tri.mean():.3f}, 최소={tri.min():.3f}")
    out.setdefault("intra_group_ws_corr", {})[name] = {"mean": round(float(tri.mean()), 4), "min": round(float(tri.min()), 4)}

# SCADA 결측 현황
print("\nSCADA 결측 비율:")
for name, df in [("vestas", vestas), ("unison", unison)]:
    na = df.filter(like="power").isna().mean().mean()
    print(f"  {name}: power 컬럼 평균 결측 {na:.1%}, 기간 {df.index.min()} ~ {df.index.max()}")
    out.setdefault("scada_missing", {})[name] = round(float(na), 4)

with open(f"{ROOT}/output/results/eda02_wind_power.json", "w") as f:
    json.dump(out, f, ensure_ascii=False, indent=2, default=str)
print("\nsaved -> output/results/eda02_wind_power.json, output/figures/eda02_*.png")
