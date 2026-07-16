"""EDA 1단계: 데이터 개요 — 품질, 결측, 타깃 분포, 계절성.

질문 목록 (분석 전에 세운 것):
  Q1. 라벨(발전량)의 결측/이상치는 어떤 패턴인가? 그룹3은 정말 2023년부터인가?
  Q2. 발전량 분포는 어떤 모양인가? (0 근처 몰림? 설비용량 포화?)
  Q3. '평가 대상 시간대'(실측 >= 설비용량 10%)가 전체의 몇 %인가? 계절별로 다른가?
  Q4. 그룹 간 발전량 상관은 얼마나 높은가? (같은 단지이므로 높을 것 예상)
  Q5. 계절/시간대별 패턴 — 겨울에 많이 발전하나? 야간/주간 차이는?
  Q6. 예보 데이터(LDAPS/GFS)에 결측 시간대가 있는가? test 기간 커버리지는 완전한가?
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.family"] = "AppleGothic"  # macOS 한글 폰트
plt.rcParams["axes.unicode_minus"] = False

ROOT = "/Users/ascentai/Desktop/code/study/practice2"
CAP = {"kpx_group_1": 21600, "kpx_group_2": 21600, "kpx_group_3": 21000}
GROUPS = list(CAP.keys())

out = {}

# ---------------------------------------------------------------- 라벨
labels = pd.read_csv(f"{ROOT}/train/train_labels.csv", encoding="utf-8-sig", parse_dates=["kst_dtm"])
labels = labels.set_index("kst_dtm").sort_index()

print("=" * 70)
print("[Q1] 라벨 결측/커버리지")
full_idx = pd.date_range(labels.index.min(), labels.index.max(), freq="h")
print(f"기간: {labels.index.min()} ~ {labels.index.max()}, 행수 {len(labels)}, 완전한 시간축이면 {len(full_idx)}")
out["label_rows"] = len(labels)
out["label_missing_by_group"] = {}
for g in GROUPS:
    miss = labels[g].isna()
    first_valid = labels[g].first_valid_index()
    # 유효 시작 이후의 결측만 '진짜 결측'으로 본다
    miss_after = labels.loc[first_valid:, g].isna()
    print(f"  {g}: 값 시작={first_valid}, NaN {miss.sum()}개 (시작 이후 {miss_after.sum()}개)")
    out["label_missing_by_group"][g] = {
        "first_valid": str(first_valid),
        "nan_total": int(miss.sum()),
        "nan_after_start": int(miss_after.sum()),
    }
    # 음수/설비용량 초과 체크
    neg = (labels[g] < 0).sum()
    over = (labels[g] > CAP[g]).sum()
    over_ratio = float(labels[g].max() / CAP[g])
    print(f"      음수 {neg}개, 설비용량 초과 {over}개, 최댓값/설비용량 = {over_ratio:.3f}")
    out["label_missing_by_group"][g]["negative"] = int(neg)
    out["label_missing_by_group"][g]["over_capacity"] = int(over)
    out["label_missing_by_group"][g]["max_over_cap_ratio"] = over_ratio

# 시작 이후 결측이 연속 구간인지
print("\n  시작 이후 결측의 연속 구간 (상위 5개):")
for g in GROUPS:
    s = labels[labels[g].first_valid_index():][g]
    na = s.isna()
    if na.sum() == 0:
        continue
    grp = (na != na.shift()).cumsum()
    runs = na.groupby(grp).agg(["sum", "size"])
    runs = runs[runs["sum"] > 0].nlargest(5, "size")
    starts = [str(s.index[(grp == i).values][0]) for i in runs.index]
    print(f"  {g}: {list(zip(starts, runs['size'].tolist()))}")

# ---------------------------------------------------------------- 분포
print("\n" + "=" * 70)
print("[Q2] 발전량 분포 (설비용량 대비 이용률 기준)")
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, g in zip(axes, GROUPS):
    cf = labels[g].dropna() / CAP[g]
    ax.hist(cf, bins=50, color="steelblue", edgecolor="none")
    ax.set_title(f"{g} 이용률 분포")
    ax.set_xlabel("발전량/설비용량")
    q = cf.quantile([0.25, 0.5, 0.75, 0.95]).round(3).to_dict()
    zero_ratio = float((cf < 0.01).mean())
    print(f"  {g}: 평균 이용률={cf.mean():.3f}, 중앙값={cf.median():.3f}, <1% 비율={zero_ratio:.1%}, 분위={q}")
    out.setdefault("capacity_factor", {})[g] = {
        "mean": round(float(cf.mean()), 4),
        "median": round(float(cf.median()), 4),
        "near_zero_ratio": round(zero_ratio, 4),
    }
fig.tight_layout()
fig.savefig(f"{ROOT}/output/figures/eda01_cf_hist.png", dpi=110)

# ---------------------------------------------------------------- 평가 대상 비율
print("\n" + "=" * 70)
print("[Q3] 평가 대상 시간대 (실측 >= 설비용량의 10%) 비율")
for g in GROUPS:
    s = labels[g].dropna()
    ratio = (s >= CAP[g] * 0.1).mean()
    print(f"  {g}: 전체의 {ratio:.1%}")
    out.setdefault("eval_target_ratio", {})[g] = round(float(ratio), 4)

monthly = {}
for g in GROUPS:
    s = labels[g].dropna()
    m = (s >= CAP[g] * 0.1).groupby(s.index.month).mean().round(3)
    monthly[g] = m
mon_df = pd.DataFrame(monthly)
print("\n  월별 평가 대상 비율:")
print(mon_df.to_string())
out["eval_target_ratio_by_month"] = mon_df.round(3).to_dict()

# ---------------------------------------------------------------- 그룹 상관
print("\n" + "=" * 70)
print("[Q4] 그룹 간 발전량 상관 (동시간대)")
corr = labels[GROUPS].corr()
print(corr.round(3).to_string())
out["group_corr"] = corr.round(4).to_dict()

# ---------------------------------------------------------------- 계절성
print("\n" + "=" * 70)
print("[Q5] 월별/시간별 평균 이용률")
cf_all = pd.DataFrame({g: labels[g] / CAP[g] for g in GROUPS})
by_month = cf_all.groupby(cf_all.index.month).mean().round(3)
by_hour = cf_all.groupby(cf_all.index.hour).mean().round(3)
print("  월별 평균 이용률:")
print(by_month.to_string())
print("  시간별 평균 이용률 (0~23시):")
print(by_hour.to_string())
out["cf_by_month"] = by_month.to_dict()

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
by_month.plot(ax=axes[0], marker="o")
axes[0].set_title("월별 평균 이용률")
axes[0].set_xlabel("월")
by_hour.plot(ax=axes[1], marker="o")
axes[1].set_title("시간별 평균 이용률")
axes[1].set_xlabel("시(hour)")
fig.tight_layout()
fig.savefig(f"{ROOT}/output/figures/eda01_seasonality.png", dpi=110)

# 연도별 (분포 변화 = 드리프트 확인)
by_year = cf_all.groupby(cf_all.index.year).mean().round(3)
print("  연도별 평균 이용률:")
print(by_year.to_string())
out["cf_by_year"] = by_year.to_dict()

# ---------------------------------------------------------------- 예보 데이터 커버리지
print("\n" + "=" * 70)
print("[Q6] 예보 데이터 커버리지/결측")
for name, path, n_grid in [
    ("ldaps_train", f"{ROOT}/train/ldaps_train.csv", 16),
    ("gfs_train", f"{ROOT}/train/gfs_train.csv", 9),
    ("ldaps_test", f"{ROOT}/test/ldaps_test.csv", 16),
    ("gfs_test", f"{ROOT}/test/gfs_test.csv", 9),
]:
    df = pd.read_csv(path, encoding="utf-8-sig", parse_dates=["forecast_kst_dtm"])
    ts = df["forecast_kst_dtm"]
    expected = pd.date_range(ts.min(), ts.max(), freq="h")
    n_missing_hours = len(expected) - ts.nunique()
    cnt = df.groupby("forecast_kst_dtm").size()
    bad_grid_hours = int((cnt != n_grid).sum())
    nan_cells = int(df.isna().sum().sum())
    nan_cols = df.isna().sum()
    nan_cols = nan_cols[nan_cols > 0]
    print(f"  {name}: {ts.min()}~{ts.max()}, 시간축 결측 {n_missing_hours}개, "
          f"격자 수 이상 시간대 {bad_grid_hours}개, NaN 셀 {nan_cells}개")
    if len(nan_cols):
        print(f"      NaN 있는 컬럼: {nan_cols.to_dict()}")
    out.setdefault("forecast_coverage", {})[name] = {
        "missing_hours": int(n_missing_hours),
        "bad_grid_hours": bad_grid_hours,
        "nan_cells": nan_cells,
    }

with open(f"{ROOT}/output/results/eda01_overview.json", "w") as f:
    json.dump(out, f, ensure_ascii=False, indent=2, default=str)
print("\nsaved -> output/results/eda01_overview.json, output/figures/eda01_*.png")
