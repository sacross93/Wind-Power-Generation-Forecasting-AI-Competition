"""v4 성분 재고정 + 블렌드 후보 생성.

외부 데이터 추가 없이, 현재 저장소에 남아 있는 v4 계열 성분을 다시 파일로 고정한다.

주의:
  - `submission_v4.csv` 생성 이후 `features.py`, `test_preds_nn.csv`가 변경되었다.
  - 따라서 여기서 만드는 `v4_rebuilt`는 원래 LB v4의 완전 재현본이 아니라
    "현재 남아 있는 LGB/NN + 재생성 PHYS" 기준의 성분 탐색용이다.
  - 실제 champion은 계속 `submission_v4.csv` / `submission_v4_down2.csv`로 봐야 한다.

생성물:
  - output/results/test_preds_v4_components_rebuilt.csv
  - output/submission_v4_rebuilt.csv
  - output/submission_v4_comp_lgb80_trf15_phys05.csv
  - output/submission_v4_comp_lgb80_trf10_phys10.csv
  - output/submission_v4_comp_lgb70_trf20_phys10.csv
  - output/submission_v4_comp_lgb85_trf10_phys05_down2.csv
"""

import numpy as np
import pandas as pd
import lightgbm as lgb

from features import ROOT, build_features_v2, load_labels
from metric import CAPACITY_KWH, TARGET_COLS

FLOORS = {"kpx_group_1": 0.18, "kpx_group_2": 0.16, "kpx_group_3": 0.16}


def add_inter(X):
    inter = {}
    for ws, sn, cs in [
        ("ld_ws50max", "ld_wd_sin", "ld_wd_cos"),
        ("ld_ws117", "ld_wd_sin", "ld_wd_cos"),
        ("gf_ws850", "gf_wd850_sin", "gf_wd850_cos"),
    ]:
        inter[f"{ws}_x_sin"] = X[ws] * X[sn]
        inter[f"{ws}_x_cos"] = X[ws] * X[cs]
    return pd.concat([X, pd.DataFrame(inter, index=X.index)], axis=1)


def rebuild_phys_member(Xtr, Xte):
    labels = load_labels()
    vestas = pd.read_csv(
        f"{ROOT}/train/scada_vestas_train.csv",
        encoding="utf-8-sig",
        parse_dates=["kst_dtm"],
    ).set_index("kst_dtm")
    unison = pd.read_csv(
        f"{ROOT}/train/scada_unison_train.csv",
        encoding="utf-8-sig",
        parse_dates=["kst_dtm"],
    ).set_index("kst_dtm")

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
        rows.append(
            (
                Xg,
                t.loc[idx],
                pd.Series(np.where(idx < "2023-01-01", 0.5, 1.0), index=idx),
                pd.Series(gi, index=idx),
            )
        )
    Xw, yw, ww, _ = (pd.concat(x) for x in zip(*rows))

    ws_params = dict(
        objective="l1",
        n_estimators=600,
        learning_rate=0.05,
        num_leaves=63,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7,
        min_child_samples=40,
        verbose=-1,
        n_jobs=8,
    )
    model = lgb.LGBMRegressor(**ws_params, random_state=42)
    model.fit(Xw, yw, sample_weight=ww, categorical_feature=["group_id"])

    rho_tr = Xtr["air_density"]
    rho_te = Xte["air_density"]
    rho0 = float(rho_tr.mean())
    bins = np.arange(0, 30.5, 0.5)
    phys = {}

    for gi, g in enumerate(TARGET_COLS):
        t = ws_g[g].dropna()
        idx = Xtr.index.intersection(t.index)
        ws_eff = t.loc[idx] * (rho_tr.loc[idx] / rho0) ** (1 / 3)
        cf = (labels[g] / CAPACITY_KWH[g]).reindex(idx)
        joined = pd.DataFrame({"ws": ws_eff, "cf": cf}).dropna()
        pc = joined.groupby(
            pd.cut(joined["ws"], bins, labels=bins[:-1] + 0.25),
            observed=False,
        )["cf"].median()
        pc = pc.astype(float).interpolate().fillna(0.0)

        Xt = Xte.copy()
        Xt["group_id"] = gi
        ws_hat = pd.Series(model.predict(Xt[Xw.columns]), index=Xte.index)
        ws_hat_eff = ws_hat * (rho_te / rho0) ** (1 / 3)
        phys[g] = pd.Series(
            np.interp(ws_hat_eff, bins[:-1] + 0.25, pc.values),
            index=Xte.index,
        ).clip(0, 1) * CAPACITY_KWH[g]

    return pd.DataFrame(phys, index=Xte.index)


def postprocess(raw, shrink=0.0):
    out = raw.copy()
    for g in TARGET_COLS:
        floor = FLOORS[g] * CAPACITY_KWH[g]
        p = out[g].rolling(3, center=True, min_periods=1).mean()
        if shrink:
            p = floor + (p - floor).clip(lower=0) * (1.0 - shrink)
        out[g] = p.clip(lower=floor, upper=CAPACITY_KWH[g])
    return out


def save_submission(name, raw, sample, shrink=0.0):
    pred = postprocess(raw, shrink=shrink)
    sub = sample.copy()
    for g in TARGET_COLS:
        sub[g] = pred[g].reindex(sub["forecast_kst_dtm"]).values
    assert sub[TARGET_COLS].isna().sum().sum() == 0
    path = f"{ROOT}/output/submission_{name}.csv"
    sub.to_csv(path, index=False, encoding="utf-8-sig")
    means = {g: round(float((sub[g] / CAPACITY_KWH[g]).mean()), 4) for g in TARGET_COLS}
    print(f"{path} mean_cf={means}")


def main():
    print("피처/PHYS 재생성...", flush=True)
    Xtr = add_inter(build_features_v2("train"))
    Xte = add_inter(build_features_v2("test"))
    phys = rebuild_phys_member(Xtr, Xte)

    lgbp = pd.read_csv(f"{ROOT}/output/results/test_preds_lgb.csv", index_col=0, parse_dates=True)
    nnp = pd.read_csv(f"{ROOT}/output/results/test_preds_nn.csv", index_col=0, parse_dates=True)
    sample = pd.read_csv(
        f"{ROOT}/sample_submission.csv",
        encoding="utf-8-sig",
        parse_dates=["forecast_kst_dtm"],
    )

    comp = pd.DataFrame(index=Xte.index)
    for g in TARGET_COLS:
        comp[f"lgb_{g}"] = lgbp[("ext_" if g == "kpx_group_3" else "base_") + g]
        comp[f"trf_{g}"] = nnp[f"trf_{g}"]
        comp[f"phys_{g}"] = phys[g]
    comp.to_csv(f"{ROOT}/output/results/test_preds_v4_components_rebuilt.csv")

    variants = {
        "v4_rebuilt": (0.75, 0.20, 0.05, 0.00),
        "v4_comp_lgb80_trf15_phys05": (0.80, 0.15, 0.05, 0.00),
        "v4_comp_lgb80_trf10_phys10": (0.80, 0.10, 0.10, 0.00),
        "v4_comp_lgb70_trf20_phys10": (0.70, 0.20, 0.10, 0.00),
        "v4_comp_lgb85_trf10_phys05_down2": (0.85, 0.10, 0.05, 0.02),
    }

    for name, (wl, wt, wp, shrink) in variants.items():
        raw = pd.DataFrame(index=Xte.index)
        for g in TARGET_COLS:
            raw[g] = wl * comp[f"lgb_{g}"] + wt * comp[f"trf_{g}"] + wp * comp[f"phys_{g}"]
        save_submission(name, raw, sample, shrink=shrink)


if __name__ == "__main__":
    main()
