"""LDAPS 16-grid HIGH-RES spatial/terrain features, keyed by forecast_kst_dtm.

Builds per-grid ws50max (features.py max-of-4 definition), per-grid mean u50/v50,
plus per-grid etc_0_blh / heightAboveGround_2_t / surface_0_sp / ld_gustspread.
Then derives:
  F1  spatial stats across the 16 grids (max, p90, p75, spread vs mean, argmax position)
  F1g cross-grid spatial gradients & curvature (E-W, N-S, laplacian)
  F2  terrain-aware (elevation-weighted wind, ridge-top vs valley, along/across-ridge components)
  F3  direction-conditioned: windward-grid wind given the mean wind direction
  F4  boundary-layer & stability from LDAPS grids interacted with hub wind

All operations are per-time (over the 16 grids at a single forecast_kst_dtm) -> forecast-only,
rule-compliant (no neighbor-time ops; no outcome/labels).
"""
import numpy as np, pandas as pd, sys, functools
sys.path.insert(0, '/Users/ascentai/Desktop/code/study/practice2/src')
from features import load_raw

# ---- fixed grid geometry (from the data; identical train/test) ----
_LAT = {1:37.3032,2:37.3027,3:37.3022,4:37.2899,5:37.2894,6:37.2888,7:37.2883,8:37.2878,
        9:37.2760,10:37.2755,11:37.2750,12:37.2745,13:37.2740,14:37.2617,15:37.2612,16:37.2607}
_LON = {1:128.9443,2:128.9617,3:128.9790,4:128.9263,5:128.9437,6:128.9610,7:128.9784,8:128.9958,
        9:128.9257,10:128.9430,11:128.9604,12:128.9778,13:128.9951,14:128.9424,15:128.9598,16:128.9771}
_H   = {1:992.625,2:936.5625,3:868.8125,4:926.5,5:997.625,6:1001.25,7:934.4375,8:869.4375,
        9:889.1875,10:966.6875,11:999.0625,12:959.75,13:896.25,14:956.625,15:967.875,16:933.75}
GIDS = list(range(1,17))

def _geom():
    lat0=np.mean(list(_LAT.values())); lon0=np.mean(list(_LON.values()))
    x=np.array([(_LON[g]-lon0)*np.cos(np.deg2rad(lat0))*111.32 for g in GIDS])
    y=np.array([(_LAT[g]-lat0)*111.32 for g in GIDS])
    h=np.array([_H[g] for g in GIDS])
    return x,y,h,lat0,lon0

def _ws50max_col(df):
    return np.maximum.reduce([
        np.hypot(df["heightAboveGround_50_50MUmax"], df["heightAboveGround_50_50MVmax"]),
        np.hypot(df["heightAboveGround_50_50MUmax"], df["heightAboveGround_50_50MVmin"]),
        np.hypot(df["heightAboveGround_50_50MUmin"], df["heightAboveGround_50_50MVmax"]),
        np.hypot(df["heightAboveGround_50_50MUmin"], df["heightAboveGround_50_50MVmin"]),
    ])

@functools.lru_cache(maxsize=2)
def _grids(split):
    """Return dict of (n_times x 16) matrices ordered by GIDS, plus the time index."""
    ldaps,_ = load_raw(split)
    ldaps = ldaps.copy()
    ldaps["ws50max"] = _ws50max_col(ldaps)
    ldaps["u50"] = (ldaps["heightAboveGround_50_50MUmax"]+ldaps["heightAboveGround_50_50MUmin"])/2
    ldaps["v50"] = (ldaps["heightAboveGround_50_50MVmax"]+ldaps["heightAboveGround_50_50MVmin"])/2
    ldaps["gustspread"] = np.hypot(
        ldaps["heightAboveGround_50_50MUmax"]-ldaps["heightAboveGround_50_50MUmin"],
        ldaps["heightAboveGround_50_50MVmax"]-ldaps["heightAboveGround_50_50MVmin"])
    cols = ["ws50max","u50","v50","gustspread","etc_0_blh","heightAboveGround_2_t","surface_0_sp"]
    mats = {}
    for c in cols:
        p = ldaps.pivot_table(index="forecast_kst_dtm", columns="grid_id", values=c)
        mats[c] = p[GIDS]  # order columns
    idx = mats["ws50max"].index
    return {c: mats[c].to_numpy() for c in cols}, idx

# ================= feature families =================
def build_ldaps_grid(split='train', families=('F1','F1g','F2','F3','F4')):
    mats, idx = _grids(split)
    x,y,h,lat0,lon0 = _geom()
    W = mats["ws50max"]            # (n,16)
    U = mats["u50"]; V = mats["v50"]
    BLH = mats["etc_0_blh"]; T2 = mats["heightAboveGround_2_t"]; SP = mats["surface_0_sp"]
    GS = mats["gustspread"]
    out = pd.DataFrame(index=idx)
    mean_w = np.nanmean(W, axis=1)
    # site-mean wind vector & direction (meteorological, dir wind comes FROM)
    um = np.nanmean(U, axis=1); vm = np.nanmean(V, axis=1)

    if 'F1' in families:
        out["ldg_max"]   = np.nanmax(W, axis=1)
        out["ldg_min"]   = np.nanmin(W, axis=1)
        out["ldg_p90"]   = np.nanpercentile(W, 90, axis=1)
        out["ldg_p75"]   = np.nanpercentile(W, 75, axis=1)
        out["ldg_p25"]   = np.nanpercentile(W, 25, axis=1)
        out["ldg_range"] = out["ldg_max"] - out["ldg_min"]
        out["ldg_p90_minus_mean"] = out["ldg_p90"] - mean_w   # terrain funneling
        out["ldg_max_minus_mean"] = out["ldg_max"] - mean_w
        out["ldg_cv"] = np.nanstd(W, axis=1) / np.clip(mean_w, 0.3, None)
        # windiest cell position (which grid funnels): argmax -> its x,y,h
        am = np.nanargmax(W, axis=1)
        out["ldg_argmax_x"] = x[am]
        out["ldg_argmax_y"] = y[am]
        out["ldg_argmax_h"] = h[am]
        # cube of high-percentile (power-curve on the funnel wind)
        out["ldg_p90_cu"] = out["ldg_p90"]**3

    if 'F1g' in families:
        # least-squares plane fit  W ~ a*x + b*y + c  per time -> spatial gradient (a,b)
        A = np.column_stack([x, y, np.ones_like(x)])          # (16,3)
        coef, *_ = np.linalg.lstsq(A, W.T, rcond=None)        # (3,n)
        gx, gy = coef[0], coef[1]                             # per time gradients (m/s per km)
        out["ldg_grad_x"] = gx
        out["ldg_grad_y"] = gy
        out["ldg_grad_mag"] = np.hypot(gx, gy)
        # gradient projected onto wind travel direction (wind blows toward -wd);
        # component of spatial wind increase along the flow (windward->leeward speedup)
        wsp = np.hypot(um, vm); wsp_c = np.clip(wsp, 0.3, None)
        # unit flow direction (direction wind is going) = -(from) = (u,v)/|.|  (u,v are toward)
        fx = um/wsp_c; fy = vm/wsp_c
        out["ldg_grad_alongflow"] = gx*fx + gy*fy
        out["ldg_grad_crossflow"] = gx*(-fy) + gy*(fx)
        # curvature: quadratic term (laplacian proxy) = mean of second differences
        # fit W ~ quadratic: use residual curvature = max+min-2*mean (simple bowl/dome sign)
        out["ldg_curv"] = np.nanmax(W,axis=1)+np.nanmin(W,axis=1)-2*mean_w

    if 'F2' in families:
        hw = h - h.min()                                      # elevation above lowest grid
        hw_n = hw/hw.sum()
        out["ldg_elevw_ws"] = W @ hw_n                        # elevation-weighted wind
        # ridge-top (top-5 highest) vs valley (bottom-5) mean wind
        top = np.argsort(h)[-5:]; bot = np.argsort(h)[:5]
        top_w = np.nanmean(W[:,top],axis=1); bot_w = np.nanmean(W[:,bot],axis=1)
        out["ldg_ridge_ws"] = top_w
        out["ldg_ridge_valley_diff"] = top_w - bot_w
        out["ldg_ridge_ws_cu"] = top_w**3
        # ridge axis via PCA of grid positions weighted by elevation anomaly (crest line)
        hp = np.clip(h - h.mean(), 0, None); hp = hp/hp.sum()
        cx = np.sum(hp*x); cy = np.sum(hp*y)
        cov = np.zeros((2,2))
        for i in range(16):
            d = np.array([x[i]-cx, y[i]-cy]); cov += hp[i]*np.outer(d,d)
        evals, evecs = np.linalg.eigh(cov)
        ridge = evecs[:,np.argmax(evals)]                     # along-ridge unit vector
        across = np.array([-ridge[1], ridge[0]])              # across-ridge (up/down slope)
        # decompose site-mean wind vector into along / across ridge
        out["ldg_wind_alongridge"] = um*ridge[0] + vm*ridge[1]
        out["ldg_wind_acrossridge"] = um*across[0] + vm*across[1]
        out["ldg_acrossridge_abs"] = np.abs(out["ldg_wind_acrossridge"])  # perpendicular flow -> orographic speedup

    if 'F3' in families:
        # direction-conditioned windward-grid wind:
        # project each grid position onto the upwind axis (-flow), pick most-windward grids' wind.
        wsp = np.hypot(um, vm); wsp_c = np.clip(wsp,0.3,None)
        # upwind unit vector (points toward where wind comes FROM) = -(u,v)/|.|
        ux = -um/wsp_c; uy = -vm/wsp_c
        proj = np.outer(ux, x) + np.outer(uy, y)              # (n,16) larger = more upwind
        # weight grids toward upwind side (softmax over projection)
        pw = proj - proj.max(axis=1, keepdims=True)
        ew = np.exp(pw); ew = ew/ew.sum(axis=1, keepdims=True)
        out["ldg_windward_ws"] = np.nansum(W*ew, axis=1)
        # leeward similarly
        pw2 = -proj - (-proj).max(axis=1, keepdims=True)
        ew2 = np.exp(pw2); ew2 = ew2/ew2.sum(axis=1, keepdims=True)
        out["ldg_leeward_ws"] = np.nansum(W*ew2, axis=1)
        out["ldg_wind_wl_diff"] = out["ldg_windward_ws"] - out["ldg_leeward_ws"]
        out["ldg_windward_ws_cu"] = out["ldg_windward_ws"]**3

    if 'F4' in families:
        out["ldg_blh_mean"] = np.nanmean(BLH, axis=1)
        out["ldg_blh_min"]  = np.nanmin(BLH, axis=1)
        out["ldg_blh_x_ws"] = np.nanmean(BLH, axis=1) * mean_w
        out["ldg_gustspread_mean"] = np.nanmean(GS, axis=1)
        out["ldg_gustspread_x_ws"] = np.nanmean(GS, axis=1) * mean_w
        # potential-temp-ish stability proxy: 2m T spread across grids (terrain-driven) & T vs sp
        out["ldg_t2_gridstd"] = np.nanstd(T2, axis=1)
        rho = np.nanmean(SP,axis=1)/(287.05*np.nanmean(T2,axis=1))
        out["ldg_rho_x_ws3"] = rho * mean_w**3               # air-density corrected power proxy
        out["ldg_blh_low_x_ws"] = (np.nanmean(BLH,axis=1) < 200).astype(float) * mean_w  # shallow BL, decoupled

    return out

FAM_COLS = {}
def fam_cols(fam):
    return list(build_ldaps_grid('train', families=(fam,)).columns)
