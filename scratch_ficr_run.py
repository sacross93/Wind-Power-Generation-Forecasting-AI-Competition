import sys, time
sys.path.insert(0, '/Users/ascentai/Desktop/code/study/practice2')
sys.path.insert(0, '/Users/ascentai/Desktop/code/study/practice2/src')
import numpy as np, pandas as pd
import lightgbm as lgb
import members as M
from metric import CAPACITY_KWH, TARGET_COLS, group_metric
from scratch_combine import X_g4g5, bi_groups, base_tr, extra_tr
from scratch_ficr import make_ficr_obj, make_combo_obj

t0 = time.time()
def log(m): print(m, flush=True)

X24 = X_g4g5(base_tr, extra_tr)
TURB = M._turb_energy()
GT = {0: range(0, 6), 1: range(6, 12), 2: range(12, 17)}
SEEDS = (42, 7, 13)
VS24, VE24, TE24 = '2024-01-01 01:00:00', '2025-01-01 00:00:00', '2024-01-01 01:00:00'
VS23, VE23, TE23 = '2023-01-01 01:00:00', '2024-01-01 00:00:00', '2023-01-01 01:00:00'
G12 = ['kpx_group_1', 'kpx_group_2']
A24, A23 = 0.65094, 0.64885


def build(train_end, val_start, val_end, obj, seeds=SEEDS, clip=1.2, tau=210, X=X24,
          init="mean"):
    rows = []
    for tid, (gidx, cap, energy) in TURB.items():
        e = energy.dropna()
        idx = X.index.intersection(e.index)
        if len(idx) == 0:
            continue
        Xr = X.loc[idx].copy(); Xr['unit_id'] = tid; Xr['group_id'] = gidx
        cf = (e.loc[idx] / cap).clip(0, clip)
        age = (pd.Timestamp(train_end) - pd.DatetimeIndex(idx)).days.astype(float)
        w = pd.Series(np.exp(-age / float(tau)), index=idx)
        rows.append((Xr, cf, w, pd.Series(idx, index=idx)))
    Xpt, ypt, wpt, t_s = (pd.concat(z) for z in zip(*rows))
    trt = (t_s < train_end).values
    pp = {**M.LGB_BASE, 'objective': obj, 'n_jobs': 4}
    ytr, wtr = ypt[trt], wpt[trt]
    if init == "mean":
        c0 = float(np.average(ytr.values, weights=wtr.values))
    elif init is None:
        c0 = 0.0
    else:
        c0 = float(init)
    i0 = None if c0 == 0.0 else np.full(len(ytr), c0)
    models = [lgb.LGBMRegressor(**pp, random_state=sd).fit(
        Xpt[trt], ytr, sample_weight=wtr, init_score=i0,
        categorical_feature=['unit_id', 'group_id']) for sd in seeds]
    out = {}
    for gi, g in enumerate(TARGET_COLS):
        vp = X.index[(X.index >= val_start) & (X.index <= val_end)]
        s = pd.Series(0.0, index=vp)
        for tid in GT[gi]:
            cap = TURB[tid][1]
            Xv = X.loc[vp].copy(); Xv['unit_id'] = tid; Xv['group_id'] = gi
            pr = np.mean([m.predict(Xv) for m in models], axis=0) + c0
            s = s.add(pd.Series(np.clip(pr, 0, clip) * cap, index=vp), fill_value=0)
        out[g] = s.clip(0, CAPACITY_KWH[g])
    return out


def rep(name, preds):
    b = M.bias_invariant_score(preds)
    log(f"[24] {name:34s} bi={b[0]:.5f} @k={b[1]} (1-nMAE={b[2]:.5f} FICR={b[3]:.5f}) d_vsA={b[0]-A24:+.5f} [{time.time()-t0:.0f}s]")
    return b


_P = dict(pin_hess=1.0, alpha=0.70)
CONFIGS = [
    ("anchor b0 (ref)",          dict(beta=0.0, **_P)),
    ("combo dbl b0.3 s.02",      dict(beta=0.3, s=0.020, **_P)),
    ("combo dbl b0.6 s.02",      dict(beta=0.6, s=0.020, **_P)),
    ("combo dbl b1.0 s.02",      dict(beta=1.0, s=0.020, **_P)),
    ("combo dbl b1.5 s.02",      dict(beta=1.5, s=0.020, **_P)),
    ("combo dbl b1.0 s.03",      dict(beta=1.0, s=0.030, **_P)),
    ("combo dbl b1.0 s.015",     dict(beta=1.0, s=0.015, **_P)),
    ("combo single6 b1.0 s.02",  dict(beta=1.0, s=0.020, single=True, b1=0.06, **_P)),
    ("combo single8 b1.0 s.02",  dict(beta=1.0, s=0.020, single=True, b1=0.08, **_P)),
    ("combo dbl b1.0 awp0.5",    dict(beta=1.0, s=0.020, aw_pow=0.5, aw_floor=0.05, **_P)),
]

if __name__ == "__main__":
    log(f"start; X cols={X24.shape[1]}  A24={A24} A23={A23}")
    results = {}
    for name, kw in CONFIGS:
        obj = make_combo_obj(**kw)
        b = rep(name, build(TE24, VS24, VE24, obj, init="mean"))
        results[name] = (b, kw)
    # pick winner on 2024 bi
    win = max(results.items(), key=lambda kv: kv[1][0][0])
    log(f"WINNER 2024: {win[0]} bi={win[1][0][0]:.5f}")
    # robustness on 2023-g1g2
    obj = make_combo_obj(**win[1][1])
    p23 = build(TE23, VS23, VE23, obj)
    b23 = bi_groups(p23, VS23, VE23, G12)
    log(f"[23-g1g2] WINNER {win[0]}: bi={b23[0]:.5f} @k={b23[1]} (1-nMAE={b23[2]:.5f} FICR={b23[3]:.5f}) d_vsA={b23[0]-A23:+.5f}")
    log("DONE")
