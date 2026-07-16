"""XGBoost + Optuna 실험.

목적:
  - LightGBM을 XGBoost로 대체할 가치가 있는지 확인한다.
  - 단독 성능뿐 아니라 public LB에서 효과가 컸던 down 보정과 함께 평가한다.

설계:
  - 피처: build_features_v2 + wind direction interactions (v4 계열과 동일한 기본 피처)
  - 타깃: capacity factor
  - 검증: fold B(2024) 중심. fold A는 그룹3 학습 이슈가 있어 보조 참고로만 본다.
  - 목적함수: XGBoost reg:quantileerror(alpha=0.8)
  - Optuna: fold B total score 최대화, 후보마다 down00/down01/down02/down03/down04도 같이 탐색

실행:
  uv run --with xgboost --with optuna python src/exp_xgb_optuna.py --trials 30
"""

import argparse
import json
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import xgboost as xgb

from features import ROOT, build_features_v2, load_labels
from metric import CAPACITY_KWH, TARGET_COLS, group_metric


FOLDS = {
    "A": ("2023-01-01 01:00:00", "2024-01-01 01:00:00"),
    "B": ("2024-01-01 01:00:00", "2026-01-01 01:00:00"),
}
FLOORS = {"kpx_group_1": 0.18, "kpx_group_2": 0.16, "kpx_group_3": 0.16}
DOWNS = (0.00, 0.01, 0.02, 0.03, 0.04, 0.05)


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
                pd.Series(gi, index=idx),
                pd.Series(idx, index=idx),
            )
        )
    return tuple(pd.concat(x) for x in zip(*rows))


def postprocess(preds, down):
    out = {}
    for g in TARGET_COLS:
        floor = FLOORS[g] * CAPACITY_KWH[g]
        p = preds[g].rolling(3, center=True, min_periods=1).mean()
        if down:
            p = floor + (p - floor).clip(lower=0) * (1.0 - down)
        out[g] = p.clip(lower=floor, upper=CAPACITY_KWH[g])
    return out


def score_preds(preds, labels):
    nmaes, ficrs = [], []
    by_group = {}
    for g in TARGET_COLS:
        y = labels[g].dropna().reindex(preds[g].index).dropna()
        if len(y) == 0:
            continue
        nmae, ficr, n = group_metric(y.values, preds[g].reindex(y.index).values, CAPACITY_KWH[g])
        nmaes.append(nmae)
        ficrs.append(ficr)
        by_group[g] = {"1-nmae": 1 - float(nmae), "ficr": float(ficr), "n": int(n)}
    one = 1 - float(np.mean(nmaes))
    ficr = float(np.mean(ficrs))
    total = 0.5 * (one + ficr)
    return {"total": total, "1-nmae": one, "ficr": ficr, "by_group": by_group}


def train_predict(params, Xp, yp, wp, gp, tp, fold):
    start, end = FOLDS[fold]
    tr = tp < start
    va = (tp >= start) & (tp < end)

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
        "random_state": params["seed"],
        "n_jobs": params["n_jobs"],
    }
    model = xgb.XGBRegressor(**model_params)
    model.fit(Xp.loc[tr], yp.loc[tr], sample_weight=wp.loc[tr], verbose=False)
    pv = model.predict(Xp.loc[va])

    preds = {}
    tv = tp.loc[va]
    gv = gp.loc[va]
    for gi, g in enumerate(TARGET_COLS):
        m = (gv == gi).values
        preds[g] = pd.Series(
            np.clip(pv[m] * CAPACITY_KWH[g], 0, CAPACITY_KWH[g]),
            index=tv.loc[m],
        )
    return preds, model


def best_down_score(raw_preds, labels):
    scored = []
    for down in DOWNS:
        scored.append((down, score_preds(postprocess(raw_preds, down), labels)))
    return max(scored, key=lambda x: x[1]["total"]), scored


def suggest_params(trial, args):
    return {
        "quantile_alpha": trial.suggest_float("quantile_alpha", 0.68, 0.90),
        "n_estimators": trial.suggest_int("n_estimators", 350, 1100, step=150),
        "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.08, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 8),
        "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 30.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.65, 0.95),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.55, 0.95),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 3.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 20.0, log=True),
        "max_bin": trial.suggest_categorical("max_bin", [128, 256, 512]),
        "seed": args.seed,
        "n_jobs": args.n_jobs,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=8)
    args = parser.parse_args()

    out_dir = Path(ROOT) / "output" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("피처 생성...", flush=True)
    X = add_interactions(build_features_v2("train"))
    labels = load_labels()
    Xp, yp, wp, gp, tp = make_pooled(X, labels)
    print(f"pooled: {len(Xp)} rows x {Xp.shape[1]} features", flush=True)

    trials_log = []

    def objective(trial):
        params = suggest_params(trial, args)
        raw, _ = train_predict(params, Xp, yp, wp, gp, tp, "B")
        (best_down, best_score), all_scores = best_down_score(raw, labels)
        row = {
            "trial": trial.number,
            "params": params,
            "best_down": best_down,
            "foldB": best_score,
            "down_scores": [
                {"down": down, **score}
                for down, score in all_scores
            ],
        }
        trials_log.append(row)
        print(
            f"trial={trial.number:03d} total={best_score['total']:.5f} "
            f"1-nMAE={best_score['1-nmae']:.5f} FICR={best_score['ficr']:.5f} "
            f"down={best_down:.2f}",
            flush=True,
        )
        return best_score["total"]

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=args.seed),
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=8),
    )
    study.optimize(objective, n_trials=args.trials, show_progress_bar=False)

    best_params = {**study.best_trial.params, "seed": args.seed, "n_jobs": args.n_jobs}
    # Optuna categorical/int params come back in the right type, but fill any names from suggest_params.
    if "max_bin" not in best_params:
        best_params["max_bin"] = 256

    print("\n최고 파라미터 fold A/B 재평가...", flush=True)
    final = {"best_value": study.best_value, "best_params": best_params, "folds": {}, "trials": trials_log}
    final_preds = {}
    for fold in ["A", "B"]:
        raw, _ = train_predict(best_params, Xp, yp, wp, gp, tp, fold)
        (best_down, best_score), all_scores = best_down_score(raw, labels)
        final["folds"][fold] = {
            "best_down": best_down,
            "best_score": best_score,
            "down_scores": [{"down": down, **score} for down, score in all_scores],
        }
        final_preds[fold] = pd.DataFrame(raw)
        print(
            f"fold {fold}: total={best_score['total']:.5f} "
            f"1-nMAE={best_score['1-nmae']:.5f} FICR={best_score['ficr']:.5f} "
            f"down={best_down:.2f}",
            flush=True,
        )

    pd.concat(final_preds, names=["fold", "kst_dtm"]).to_parquet(out_dir / "fold_preds_xgb_optuna.parquet")
    with open(out_dir / "experiments_xgb_optuna.json", "w") as f:
        json.dump(final, f, ensure_ascii=False, indent=2)
    print("saved -> experiments_xgb_optuna.json, fold_preds_xgb_optuna.parquet", flush=True)


if __name__ == "__main__":
    main()
