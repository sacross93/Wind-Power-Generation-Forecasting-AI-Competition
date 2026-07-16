"""XGB Optuna 모델 전체 학습 + v4/down 계열 블렌드 제출 생성.

전제:
  - `exp_xgb_optuna.py`로 best params를 찾고 `experiments_xgb_optuna.json`을 저장한다.
  - XGB 단독 foldB는 LGB와 비슷하지만 FICR이 약하므로 v4 대체가 아니라 블렌드 멤버로 사용한다.

생성물:
  - output/results/test_preds_xgb_optuna.csv
  - output/submission_xgb_optuna_down30.csv
  - output/submission_v4down30_xgb10.csv
  - output/submission_v4down30_xgb20.csv
  - output/submission_v4down40_xgb10.csv

실행:
  uv run --with xgboost --with optuna python src/make_xgb_optuna_submission.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from features import ROOT, build_features_v2, load_labels
from metric import CAPACITY_KWH, TARGET_COLS

FLOORS = {"kpx_group_1": 0.18, "kpx_group_2": 0.16, "kpx_group_3": 0.16}


def add_interactions(X):
    inter = {}
    for ws, sn, cs in [
        ("ld_ws50max", "ld_wd_sin", "ld_wd_cos"),
        ("ld_ws117", "ld_wd_sin", "ld_wd_cos"),
        ("gf_ws850", "gf_wd850_sin", "gf_wd850_cos"),
    ]:
        inter[f"{ws}_x_sin"] = X[ws] * X[sn]
        inter[f"{ws}_x_cos"] = X[ws] * X[cs]
    return pd.concat([X, pd.DataFrame(inter, index=X.index)], axis=1)


def make_pooled(X, labels):
    rows = []
    for gi, g in enumerate(TARGET_COLS):
        y = labels[g].dropna()
        idx = X.index.intersection(y.index)
        Xg = X.loc[idx].copy()
        Xg["group_id"] = gi
        rows.append(
            (
                Xg,
                y.loc[idx] / CAPACITY_KWH[g],
                pd.Series(np.where(idx < "2023-01-01", 0.5, 1.0), index=idx),
            )
        )
    return tuple(pd.concat(x) for x in zip(*rows))


def postprocess(raw, down):
    out = raw.copy()
    for g in TARGET_COLS:
        floor = FLOORS[g] * CAPACITY_KWH[g]
        p = out[g].rolling(3, center=True, min_periods=1).mean()
        if down:
            p = floor + (p - floor).clip(lower=0) * (1.0 - down)
        out[g] = p.clip(lower=floor, upper=CAPACITY_KWH[g])
    return out


def save_submission(name, pred, sample):
    sub = sample.copy()
    for g in TARGET_COLS:
        sub[g] = pred[g].reindex(sub["forecast_kst_dtm"]).values
    assert sub[TARGET_COLS].isna().sum().sum() == 0
    path = f"{ROOT}/output/submission_{name}.csv"
    sub.to_csv(path, index=False, encoding="utf-8-sig")
    means = {g: round(float((sub[g] / CAPACITY_KWH[g]).mean()), 4) for g in TARGET_COLS}
    print(f"{path} mean_cf={means}")


def main():
    result_path = Path(ROOT) / "output" / "results" / "experiments_xgb_optuna.json"
    with open(result_path) as f:
        exp = json.load(f)
    params = exp["best_params"]

    print("피처 생성...", flush=True)
    Xtr = add_interactions(build_features_v2("train"))
    Xte = add_interactions(build_features_v2("test"))
    labels = load_labels()
    Xp, yp, wp = make_pooled(Xtr, labels)

    model_params = {
        "objective": "reg:quantileerror",
        "quantile_alpha": params["quantile_alpha"],
        "tree_method": "hist",
        "eval_metric": "mae",
        "n_estimators": params["n_estimators"],
        "learning_rate": params["learning_rate"],
        "max_depth": params["max_depth"],
        "min_child_weight": params["min_child_weight"],
        "subsample": params["subsample"],
        "colsample_bytree": params["colsample_bytree"],
        "reg_alpha": params["reg_alpha"],
        "reg_lambda": params["reg_lambda"],
        "max_bin": params["max_bin"],
        "random_state": params.get("seed", 42),
        "n_jobs": params.get("n_jobs", 8),
    }
    model = xgb.XGBRegressor(**model_params)
    model.fit(Xp, yp, sample_weight=wp, verbose=False)

    xgb_raw = pd.DataFrame(index=Xte.index)
    for gi, g in enumerate(TARGET_COLS):
        Xt = Xte.copy()
        Xt["group_id"] = gi
        pred = model.predict(Xt[Xp.columns])
        xgb_raw[g] = np.clip(pred * CAPACITY_KWH[g], 0, CAPACITY_KWH[g])
    xgb_raw.to_csv(f"{ROOT}/output/results/test_preds_xgb_optuna.csv")

    sample = pd.read_csv(
        f"{ROOT}/sample_submission.csv",
        encoding="utf-8-sig",
        parse_dates=["forecast_kst_dtm"],
    )
    v4_down30 = pd.read_csv(
        f"{ROOT}/output/submission_v4_down30.csv",
        encoding="utf-8-sig",
        parse_dates=["forecast_kst_dtm"],
    ).set_index("forecast_kst_dtm")[TARGET_COLS]
    v4_down40 = pd.read_csv(
        f"{ROOT}/output/submission_v4_down40.csv",
        encoding="utf-8-sig",
        parse_dates=["forecast_kst_dtm"],
    ).set_index("forecast_kst_dtm")[TARGET_COLS]

    xgb_down30 = postprocess(xgb_raw, down=0.03)
    save_submission("xgb_optuna_down30", xgb_down30, sample)

    for w, base_name, base in [
        (0.10, "v4down30", v4_down30),
        (0.20, "v4down30", v4_down30),
        (0.10, "v4down40", v4_down40),
    ]:
        pred = pd.DataFrame(index=xgb_raw.index)
        for g in TARGET_COLS:
            pred[g] = (1.0 - w) * base[g].reindex(xgb_raw.index) + w * xgb_down30[g]
        save_submission(f"{base_name}_xgb{int(w * 100)}", pred, sample)


if __name__ == "__main__":
    main()
