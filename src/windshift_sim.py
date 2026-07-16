"""2025 메커니즘의 2024 시뮬레이션 — 보정 '함수형' 검증 (LB 제출 절약용).

문제: 2024 홀드아웃은 in-distribution이라 예측을 '올리는' 것이 이득 -> foldB 최적화가
      2025(예측을 '내려야' 유리)와 정반대. v9(lift 모델)가 이미 LB에서 v4에 패배해 확인됨.

아이디어: 2025 과대예측의 진짜 원인은 '2025 예보풍이 학습연도보다 셈'이다. 그 메커니즘을
      2024에서 재현한다: 2024 예보풍을 2025 수준(월별 비율)으로 부풀린 뒤, 실제 2024 발전량에
      대해 점수를 매긴다. 부풀린 예측은 과대예측이 되고, 이를 되돌리는 '보정 함수형'을 찾는다.

주의: 2025 풍속 증가가 전부 '허위(예보 아티팩트)'라는 가정에서의 상한 추정. 실제로는 일부
      진짜 증가이므로 필요한 보정은 이보다 작다(LB가 3%에서 아직 상승 중인 것과 정합적).
      -> 여기서 얻는 건 '최적 rate의 절대값'이 아니라 '보정 함수형(균일 vs 계절 vs 수준)'과
         '과대예측이 몰리는 구간'이다.
"""
import numpy as np
import pandas as pd
import lightgbm as lgb

from features import ROOT, load_labels, _wind_cols_ldaps, _wind_cols_gfs
from features import build_features_v2, add_time_features
from metric import CAPACITY_KWH, TARGET_COLS, group_metric
from harness import add_inter, LGB_BASE, FLOORS

VAL = pd.Timestamp("2024-01-01 01:00:00")
END = pd.Timestamp("2025-01-01 00:00:00")

# --- 월별 풍속 팽창비 (2025 / 학습연도평균)  --- 앞선 분석에서 계산됨
# GFS ws100 월별 2025 vs 2022-24 평균, LDAPS도 유사. 안전하게 GFS 기준 비율 사용.
def monthly_inflation():
    def load(split, src):
        f = f"{ROOT}/{split}/{src}_{split}.csv"
        d = pd.read_csv(f, encoding="utf-8-sig", parse_dates=["forecast_kst_dtm"])
        if src == "gfs":
            d["ws"] = np.hypot(d["heightAboveGround_100_100u"], d["heightAboveGround_100_100v"])
        g = d.groupby("forecast_kst_dtm")["ws"].mean()
        g = g.to_frame(); g["month"] = g.index.month; g["year"] = g.index.year
        return g
    tr = load("train", "gfs"); te = load("test", "gfs")
    base = tr[tr.year.isin([2022, 2023, 2024])].groupby("month")["ws"].mean()
    y25 = te[te.year == 2025].groupby("month")["ws"].mean()
    ratio = (y25 / base).clip(0.9, 1.6)
    return ratio  # index=month


def build_features_scaled(scale_by_month=None):
    """build_features_v2('train')와 동일하되, scale_by_month(month->k)가 주어지면
    2024 구간의 raw 풍속 성분을 월별 k배 팽창시켜 피처를 재구성한다."""
    ldaps = pd.read_csv(f"{ROOT}/train/ldaps_train.csv", encoding="utf-8-sig", parse_dates=["forecast_kst_dtm"])
    gfs = pd.read_csv(f"{ROOT}/train/gfs_train.csv", encoding="utf-8-sig", parse_dates=["forecast_kst_dtm"])
    if scale_by_month is not None:
        # 2024 구간만, 풍속 관련 raw 성분 전부를 월별 k배
        wind_cols_ld = ["heightAboveGround_10_10u", "heightAboveGround_10_10v",
                        "heightAboveGround_50_50MUmax", "heightAboveGround_50_50MUmin",
                        "heightAboveGround_50_50MVmax", "heightAboveGround_50_50MVmin",
                        "heightAboveGround_5_XBLWS", "heightAboveGround_5_YBLWS"]
        wind_cols_gf = ["heightAboveGround_10_10u", "heightAboveGround_10_10v",
                        "heightAboveGround_80_u", "heightAboveGround_80_v",
                        "heightAboveGround_100_100u", "heightAboveGround_100_100v",
                        "isobaricInhPa_850_u", "isobaricInhPa_850_v",
                        "isobaricInhPa_700_u", "isobaricInhPa_700_v", "surface_0_gust"]
        for df, cols in [(ldaps, wind_cols_ld), (gfs, wind_cols_gf)]:
            m = df["forecast_kst_dtm"].dt.month
            y = df["forecast_kst_dtm"].dt.year
            k = np.where(y == 2024, m.map(scale_by_month).astype(float).values, 1.0)
            for c in cols:
                if c in df.columns:
                    df[c] = df[c].values * k
    # 이후는 build_features_v2 내부 로직을 그대로 태우기 위해 임시 파일 우회 대신 직접 재현이
    # 번거로우므로, features.build_features_v2를 monkeypatch: raw를 넘겨 처리.
    return _features_from_raw(ldaps, gfs)


def _features_from_raw(ldaps, gfs):
    import features as F
    orig = F.load_raw
    F.load_raw = lambda split: (ldaps.copy(), gfs.copy())
    try:
        X = F.build_features_v2("train")
    finally:
        F.load_raw = orig
    return X


def train_predict(Xtr_full, ytr_idx_end, Xpred):
    labels = load_labels()
    out = {}
    for g in TARGET_COLS:
        y = labels[g].dropna()
        idx = Xtr_full.index.intersection(y.index)
        tr = idx[idx < VAL]
        cf = y.loc[tr] / CAPACITY_KWH[g]
        preds = []
        for s in (42, 7):
            m = lgb.LGBMRegressor(**{**LGB_BASE, "n_jobs": 6}, random_state=s)
            m.fit(Xtr_full.loc[tr], cf)
            preds.append(m.predict(Xpred))
        out[g] = pd.Series(np.clip(np.mean(preds, 0), 0, 1) * CAPACITY_KWH[g], index=Xpred.index)
    return out


def postproc(p, g, floors=FLOORS):
    p = p.rolling(3, center=True, min_periods=1).mean()
    return p.clip(lower=floors[g] * CAPACITY_KWH[g], upper=CAPACITY_KWH[g])


def shrink(p, g, rate):
    fl = FLOORS[g] * CAPACITY_KWH[g]
    return (fl + (p - fl).clip(lower=0) * (1 - rate)).clip(fl, CAPACITY_KWH[g])


def score(preds, rate=0.0, cold_rate=None, cold_months=(12, 1, 2, 3, 4), floors=FLOORS):
    labels = load_labels()
    nm, fi = [], []
    for g in TARGET_COLS:
        p = preds[g]; p = p[(p.index >= VAL) & (p.index <= END)]
        p = postproc(p, g, floors)
        if cold_rate is not None:
            mth = p.index.month
            r = np.where(np.isin(mth, cold_months), cold_rate, rate)
            fl = floors[g] * CAPACITY_KWH[g]
            p = pd.Series(np.clip(fl + np.clip(p.values - fl, 0, None) * (1 - r), fl, CAPACITY_KWH[g]), index=p.index)
        elif rate > 0:
            p = shrink(p, g, rate)
        y = labels[g].dropna().reindex(p.index).dropna()
        a, b, _ = group_metric(y.values, p.reindex(y.index).values, CAPACITY_KWH[g])
        nm.append(a); fi.append(b)
    return 0.5 * (1 - np.mean(nm)) + 0.5 * np.mean(fi), 1 - np.mean(nm), np.mean(fi)


def main():
    ratio = monthly_inflation()
    print("월별 풍속 팽창비(2025/학습평균):")
    print(ratio.round(3).to_string())
    print()

    X_real = add_inter(build_features_v2("train"))
    print("[real 2024 예보] 학습/예측...", flush=True)
    preds_real = train_predict(X_real, VAL, X_real.loc[(X_real.index >= VAL) & (X_real.index <= END)])

    X_infl = add_inter(build_features_scaled(scale_by_month=ratio.to_dict()))
    print("[inflated 2024 예보 -> 2025 수준] 예측...", flush=True)
    preds_infl = train_predict(X_infl, VAL, X_infl.loc[(X_infl.index >= VAL) & (X_infl.index <= END)])

    print("\n=== 실제 2024 예보로 예측한 기준 (보정 없음) ===")
    t, o, f = score(preds_real); print(f"  total={t:.5f} 1-nMAE={o:.5f} FICR={f:.5f}")

    print("\n=== 2025수준으로 부풀린 2024 예보 예측 (실제 2024 발전량 대비) ===")
    print("[균일 하향 rate 스윕]")
    best = (0, -1)
    for r in [0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.18, 0.22]:
        t, o, f = score(preds_infl, rate=r)
        flag = " <--" if t > best[1] else ""
        if t > best[1]: best = (r, t)
        print(f"  rate={r:4.2f}: total={t:.5f} 1-nMAE={o:.5f} FICR={f:.5f}{flag}")
    print(f"  -> 균일 최적 rate={best[0]} (total={best[1]:.5f})")

    print("\n[계절 하향: 겨울/봄(12-4월) cold_rate, 그외 warm=best_uniform/2]")
    warm = max(best[0] / 2, 0.0)
    for cr in [best[0], best[0] + 0.04, best[0] + 0.08, best[0] + 0.12]:
        t, o, f = score(preds_infl, rate=warm, cold_rate=cr)
        print(f"  cold={cr:4.2f} warm={warm:4.2f}: total={t:.5f} 1-nMAE={o:.5f} FICR={f:.5f}")

    # 과대예측이 어디에 몰리나: 월별/출력수준별 (inflated - real) 예측차
    print("\n[과대예측 집중 구간: 월별 평균 (inflated-real) 이용률 차]")
    diffs = {}
    for g in TARGET_COLS:
        pr = preds_real[g]; pi = preds_infl[g]
        d = ((pi - pr) / CAPACITY_KWH[g])
        d = d[(d.index >= VAL) & (d.index <= END)]
        diffs[g] = d.groupby(d.index.month).mean()
    dd = pd.DataFrame(diffs).round(3)
    print(dd.to_string())


if __name__ == "__main__":
    main()
