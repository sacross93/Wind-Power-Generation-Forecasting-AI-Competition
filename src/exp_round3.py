"""3라운드 실험 — 모델 계열 확장 + 미사용 신호(SCADA 풍속) 투입.

private 2차(0.62551) 진단:
  - fold B(0.6454) -> private(-0.020): 2025는 두 NWP 모두 중앙 풍속이 +0.5~0.9 m/s 높은
    "바람 많은 해". 분포보정(QM)은 실제 기상 신호까지 지워버리므로 기각.
  - 상위권과의 갭은 기본 정확도. 단일 GBDT 계열의 한계 -> 귀납 편향이 다른 모델을 앙상블.

실험:
  S1. SCADA 풍속 증류(distillation): NWP -> 실측 풍속 회귀(M_ws)를 먼저 학습하고
      그 예측을 발전량 모델의 피처로 (블록 OOF로 누수 차단, 폴드별 완전 중첩).
      근거: 우리가 가진 가장 밀도 높은 미사용 지도신호 (17터빈 x 3년 10분 단위).
  S2. MLP (pinball 0.7/0.8/0.9) — 표 피처, GBDT와 다른 매끄러운 함수족.
  S3. DayTransformer — 발령 블록 24h 시퀀스 어텐션. 이벤트 형상/램프를 직접 모델링.
  S4. 블렌드 가중 탐색 (이중 폴드, 양 폴드 개선 제약) + floor/스무딩 재조정.
"""

import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from features import ROOT, build_features_v2, load_labels
from metric import CAPACITY_KWH, TARGET_COLS, group_metric
from nn_models import DayTransformer, MLPQuantile

SEEDS_LGB = (42, 7, 2026)
SEEDS_NN = (42, 7)
ALPHAS = [0.7, 0.8, 0.9]
FOLDS = [("A", "2023-01-01 01:00:00", "2024-01-01 01:00:00"),
         ("B", "2024-01-01 01:00:00", "2026-01-01 01:00:00")]
LGB_P = dict(objective="quantile", n_estimators=800, learning_rate=0.05, num_leaves=63,
             subsample=0.8, subsample_freq=1, colsample_bytree=0.7, min_child_samples=40, verbose=-1)
labels = load_labels()
results = {}

print("피처 생성 (v2+상호작용)...", flush=True)
X = build_features_v2("train")
inter = {}
for ws, sn, cs in [("ld_ws50max", "ld_wd_sin", "ld_wd_cos"), ("ld_ws117", "ld_wd_sin", "ld_wd_cos"),
                   ("gf_ws850", "gf_wd850_sin", "gf_wd850_cos")]:
    inter[f"{ws}_x_sin"] = X[ws] * X[sn]
    inter[f"{ws}_x_cos"] = X[ws] * X[cs]
X = pd.concat([X, pd.DataFrame(inter)], axis=1)

# ---- SCADA 그룹 대표 풍속 (시간, 종료시각 라벨)
vestas = pd.read_csv(f"{ROOT}/train/scada_vestas_train.csv", encoding="utf-8-sig",
                     parse_dates=["kst_dtm"]).set_index("kst_dtm")
unison = pd.read_csv(f"{ROOT}/train/scada_unison_train.csv", encoding="utf-8-sig",
                     parse_dates=["kst_dtm"]).set_index("kst_dtm")
ws_obs = {
    "kpx_group_1": vestas[[f"vestas_wtg{i:02d}_ws" for i in range(1, 7)]].mean(axis=1),
    "kpx_group_2": vestas[[f"vestas_wtg{i:02d}_ws" for i in range(7, 13)]].mean(axis=1),
    "kpx_group_3": unison[[f"unison_wtg{i:02d}_ws" for i in range(1, 6)]].mean(axis=1),
}
ws_obs = {g: s.resample("h", label="right", closed="right").mean() for g, s in ws_obs.items()}


def stack_groups(X_feat, target_by_group):
    rows = []
    for gi, g in enumerate(TARGET_COLS):
        t = target_by_group[g].dropna()
        idx = X_feat.index.intersection(t.index)
        Xg = X_feat.loc[idx].copy()
        Xg["group_id"] = gi
        rows.append((Xg, t.loc[idx], pd.Series(np.where(idx < "2023-01-01", 0.5, 1.0), index=idx),
                     pd.Series(gi, index=idx), pd.Series(idx, index=idx)))
    return tuple(pd.concat(x) for x in zip(*rows))


def eval_dual(tag, pf):
    ss = {}
    for f, preds in pf.items():
        nmaes, ficrs = [], []
        for g in TARGET_COLS:
            y = labels[g].dropna().reindex(preds[g].index).dropna()
            if len(y) == 0:
                continue
            nmae, ficr, _ = group_metric(y.values, preds[g].reindex(y.index).values, CAPACITY_KWH[g])
            nmaes.append(nmae); ficrs.append(ficr)
        ss[f] = round(0.5 * (1 - np.mean(nmaes)) + 0.5 * np.mean(ficrs), 4)
    avg = float(np.mean(list(ss.values())))
    print(f"  [{tag}] A={ss.get('A', float('nan')):.4f} B={ss.get('B', float('nan')):.4f} 평균={avg:.4f}", flush=True)
    results[tag] = {**ss, "avg": round(avg, 4)}
    return avg


def post(preds, floors={"kpx_group_1": 0.18, "kpx_group_2": 0.16, "kpx_group_3": 0.16}, win=3):
    return {g: preds[g].rolling(win, center=True, min_periods=1).mean()
            .clip(lower=floors[g] * CAPACITY_KWH[g], upper=CAPACITY_KWH[g]) for g in TARGET_COLS}


# ================================================================ S1: SCADA 증류
print("\n[S1] SCADA 풍속 증류 피처", flush=True)
Xw, yw, ww, gw, tw = stack_groups(X, ws_obs)
WS_P = dict(objective="l1", n_estimators=600, learning_rate=0.05, num_leaves=63,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.7, min_child_samples=40, verbose=-1)


def distilled_feature(fold_val_start, fold_val_end):
    """fold-train 기간은 4블록 OOF, fold-val 기간은 fold-train 전체 학습 모델로 예측."""
    tr = tw < fold_val_start
    va = (tw >= fold_val_start) & (tw < fold_val_end)
    pred = pd.Series(np.nan, index=tw)
    # OOF (시간 블록)
    t_tr = tw[tr]
    blocks = pd.qcut(t_tr.rank(method="first"), 4, labels=False)
    for b in range(4):
        bi = (blocks == b).values
        m = lgb.LGBMRegressor(**WS_P, random_state=42)
        m.fit(Xw[tr][~bi], yw[tr][~bi], sample_weight=ww[tr][~bi], categorical_feature=["group_id"])
        pred.iloc[np.where(tr)[0][bi]] = m.predict(Xw[tr][bi])
    m = lgb.LGBMRegressor(**WS_P, random_state=42)
    m.fit(Xw[tr], yw[tr], sample_weight=ww[tr], categorical_feature=["group_id"])
    pred.iloc[np.where(va)[0]] = m.predict(Xw[va])
    return pred  # tw 순서의 Series


def run_lgb(Xp, yp, wp, gp, tp, s, e, extra=None, seeds=SEEDS_LGB):
    tr = tp < s
    va = (tp >= s) & (tp < e)
    Xin = Xp if extra is None else pd.concat([Xp, extra], axis=1)
    acc = None
    for a in ALPHAS:
        pv = np.mean([lgb.LGBMRegressor(**LGB_P, alpha=a, random_state=sd)
                      .fit(Xin[tr], yp[tr], sample_weight=wp[tr], categorical_feature=["group_id"])
                      .predict(Xin[va]) for sd in seeds], axis=0)
        acc = pv if acc is None else acc + pv
    pv = acc / len(ALPHAS)
    preds = {}
    for gi, g in enumerate(TARGET_COLS):
        m = (gp[va] == gi).values
        preds[g] = pd.Series(np.clip(pv[m] * CAPACITY_KWH[g], 0, CAPACITY_KWH[g]), index=tp[va][m])
    return preds


cf_by_group = {g: labels[g] / CAPACITY_KWH[g] for g in TARGET_COLS}
Xp, yp, wp, gp, tp = stack_groups(X, cf_by_group)

lgb_preds, lgb_s1_preds = {}, {}
for f, s, e in FOLDS:
    lgb_preds[f] = run_lgb(Xp, yp, wp, gp, tp, s, e)
    # 증류 피처: 발전량 스택(tp)과 풍속 스택(tw) 인덱스가 달라 시간+그룹 키로 매핑
    dw = distilled_feature(s, e)
    key_w = pd.MultiIndex.from_arrays([gw.values, tw.values])
    key_p = pd.MultiIndex.from_arrays([gp.values, tp.values])
    dmap = pd.Series(dw.values, index=key_w)
    pred_ws = pd.Series(dmap.reindex(key_p).values, index=Xp.index)
    extra = pd.DataFrame({"pred_ws": pred_ws, "pred_ws_cu": pred_ws ** 3,
                          "pred_ws_minus_nwp": pred_ws - Xp["ld_ws117"].values})
    lgb_s1_preds[f] = run_lgb(Xp, yp, wp, gp, tp, s, e, extra=extra)

eval_dual("LGB_base(재현)", {f: post(lgb_preds[f]) for f in lgb_preds})
eval_dual("S1_LGB+distill", {f: post(lgb_s1_preds[f]) for f in lgb_s1_preds})

# ================================================================ S2: MLP
print("\n[S2] MLP quantile", flush=True)
feat_cols = [c for c in Xp.columns if c != "group_id"]
mlp_preds = {}
for f, s, e in FOLDS:
    tr = (tp < s).values
    va = ((tp >= s) & (tp < e)).values
    ps = []
    for sd in SEEDS_NN:
        m = MLPQuantile(seed=sd).fit(Xp[feat_cols].values[tr], yp.values[tr].astype(np.float32),
                                     gp.values[tr], ww_ := wp.values[tr])
        ps.append(m.predict(Xp[feat_cols].values[va], gp.values[va]))
    pv = np.mean(ps, axis=0)
    mlp_preds[f] = {}
    for gi, g in enumerate(TARGET_COLS):
        mk = (gp[va] == gi).values
        mlp_preds[f][g] = pd.Series(np.clip(pv[mk] * CAPACITY_KWH[g], 0, CAPACITY_KWH[g]), index=tp[va][mk])
eval_dual("S2_MLP", {f: post(mlp_preds[f]) for f in mlp_preds})

# ================================================================ S3: DayTransformer
print("\n[S3] DayTransformer", flush=True)
# 발령 블록: (일, 24, F). 시각 h의 블록일 = (h - 1h).floor(D), 위치 = 그 안의 순서
hours = X.index
block_day = (hours - pd.Timedelta(hours=1)).floor("D")
pos = ((hours - pd.Timedelta(hours=1)) - block_day).total_seconds().astype(int) // 3600
days_sorted = np.sort(block_day.unique())
day_ix = pd.Series(np.arange(len(days_sorted)), index=days_sorted)
Xmat = X[feat_cols].values.astype(np.float32)
D = len(days_sorted)
F = len(feat_cols)
X_days = np.full((D, 24, F), np.nan, dtype=np.float32)
X_days[day_ix[block_day].values, pos] = Xmat

trf_preds = {}
for f, s, e in FOLDS:
    s_ts, e_ts = pd.Timestamp(s), pd.Timestamp(e)
    # 각 그룹의 (일,24) 타깃
    Xd_list, yd_list, gd_list, wd_list, meta = [], [], [], [], []
    for gi, g in enumerate(TARGET_COLS):
        cf = cf_by_group[g].reindex(hours)
        y_days = np.full((D, 24), np.nan, dtype=np.float32)
        y_days[day_ix[block_day].values, pos] = cf.values.astype(np.float32)
        Xd_list.append(X_days)
        yd_list.append(y_days)
        gd_list.append(np.full(D, gi))
        wd_list.append(np.where(days_sorted < np.datetime64("2023-01-01"), 0.5, 1.0))
        meta.append((gi, g))
    Xd = np.concatenate(Xd_list)
    yd = np.concatenate(yd_list)
    gd = np.concatenate(gd_list)
    wd = np.concatenate(wd_list)
    day3 = np.tile(days_sorted, 3)
    tr = day3 < np.datetime64(str(s_ts.date()))
    va = (day3 >= np.datetime64(str(s_ts.date()))) & (day3 < np.datetime64(str(e_ts.date())))
    tr &= ~np.isnan(yd).all(axis=1)  # 라벨 전무한 날 제외 (g3 2022)
    ps = []
    for sd in SEEDS_NN:
        m = DayTransformer(seed=sd).fit(Xd[tr], yd[tr], gd[tr], wd[tr])
        ps.append(m.predict(Xd[va], gd[va]))
    pv = np.mean(ps, axis=0)  # (n_va_days, 24)
    trf_preds[f] = {}
    va_days = day3[va]
    va_g = gd[va]
    for gi, g in enumerate(TARGET_COLS):
        mk = va_g == gi
        dsel = va_days[mk]
        pmat = pv[mk]
        idx_full = pd.DatetimeIndex(np.repeat(dsel, 24)) + pd.to_timedelta(np.tile(np.arange(24) + 1, mk.sum()), unit="h")
        ser = pd.Series(np.clip(pmat.reshape(-1) * CAPACITY_KWH[g], 0, CAPACITY_KWH[g]), index=idx_full)
        trf_preds[f][g] = ser.reindex(lgb_preds[f][g].index)
eval_dual("S3_Transformer", {f: post(trf_preds[f]) for f in trf_preds})

# ================================================================ S4: 블렌드 탐색
print("\n[S4] 블렌드 가중 탐색 (0.1 단위 심플렉스)", flush=True)
base = lgb_s1_preds if results["S1_LGB+distill"]["avg"] >= results["LGB_base(재현)"]["avg"] else lgb_preds
members = {"LGB": base, "MLP": mlp_preds, "TRF": trf_preds}
best = (None, -1)
for w_l in np.arange(0.3, 1.01, 0.1):
    for w_m in np.arange(0.0, 1.01 - w_l + 1e-9, 0.1):
        w_t = 1 - w_l - w_m
        if w_t < -1e-9:
            continue
        pf = {}
        for f in ["A", "B"]:
            pf[f] = {g: w_l * members["LGB"][f][g] + w_m * members["MLP"][f][g].reindex(members["LGB"][f][g].index)
                     + w_t * members["TRF"][f][g].reindex(members["LGB"][f][g].index) for g in TARGET_COLS}
        ss = {}
        for f, preds in {f: post(pf[f]) for f in pf}.items():
            nmaes, ficrs = [], []
            for g in TARGET_COLS:
                y = labels[g].dropna().reindex(preds[g].index).dropna()
                if len(y) == 0:
                    continue
                nmae, ficr, _ = group_metric(y.values, preds[g].reindex(y.index).values, CAPACITY_KWH[g])
                nmaes.append(nmae); ficrs.append(ficr)
            ss[f] = 0.5 * (1 - np.mean(nmaes)) + 0.5 * np.mean(ficrs)
        avg = (ss["A"] + ss["B"]) / 2
        if avg > best[1]:
            best = ((round(w_l, 1), round(w_m, 1), round(w_t, 1)), avg, ss)
print(f"  최적 가중 (LGB, MLP, TRF) = {best[0]}, A={best[2]['A']:.4f} B={best[2]['B']:.4f} 평균={best[1]:.4f}", flush=True)
results["S4_best_blend"] = {"weights": best[0], "A": round(best[2]["A"], 4),
                            "B": round(best[2]["B"], 4), "avg": round(best[1], 4)}
results["S4_lgb_variant"] = "distill" if base is lgb_s1_preds else "base"

# 폴드 예측 저장 (후속 미세조정용)
store = {}
for name, pf in [("lgb", base), ("mlp", mlp_preds), ("trf", trf_preds)]:
    store[name] = pd.concat({f: pd.DataFrame(pf[f]) for f in pf}, names=["fold", "kst_dtm"])
pd.concat(store, names=["model"]).to_parquet(f"{ROOT}/output/results/fold_preds_round3.parquet")

with open(f"{ROOT}/output/results/experiments_round3.json", "w") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print("\nsaved -> output/results/experiments_round3.json", flush=True)
