"""Derive candidate rule-compliant forecast features from raw LDAPS/GFS,
keyed by forecast_kst_dtm (grid-mean). Returns a DataFrame you join onto X2."""
import numpy as np, pandas as pd, sys
sys.path.insert(0,'/Users/ascentai/Desktop/code/study/practice2/src')
from features import load_raw

LN = np.log

def build_extra(split='train'):
    ldaps, gfs = load_raw(split)
    g = gfs
    # per-row wind speeds
    ws80  = np.hypot(g["heightAboveGround_80_u"],  g["heightAboveGround_80_v"])
    ws100 = np.hypot(g["heightAboveGround_100_100u"], g["heightAboveGround_100_100v"])
    ws10g = np.hypot(g["heightAboveGround_10_10u"], g["heightAboveGround_10_10v"])
    ws850 = np.hypot(g["isobaricInhPa_850_u"], g["isobaricInhPa_850_v"])
    ws700 = np.hypot(g["isobaricInhPa_700_u"], g["isobaricInhPa_700_v"])
    ws500 = np.hypot(g["isobaricInhPa_500_u"], g["isobaricInhPa_500_v"])
    # ---- Group 1: hub-height (117m) log-law from GFS 80 & 100 ----
    # ws(z) ~ a*ln(z) ; slope from (80,100); extrapolate to 117
    slope = (ws100 - ws80) / (LN(100.) - LN(80.))
    ws_hub = ws80 + slope * (LN(117.) - LN(80.))
    ws_hub = ws_hub.clip(lower=0.0)
    # wind direction at 100m (hub proxy)
    u100, v100 = g["heightAboveGround_100_100u"], g["heightAboveGround_100_100v"]
    wd100 = (np.rad2deg(np.arctan2(-u100, -v100)) + 360) % 360
    gdf = pd.DataFrame({
        "t": g["forecast_kst_dtm"],
        "gf_ws_hub": ws_hub,
        "gf_ws100_": ws100,
        "gf_ws80_": ws80,
        "gf_ws500": ws500,
        "gh500": g["isobaricInhPa_500_gh"],
        "t500": g["isobaricInhPa_500_t"],
        "t850": g["isobaricInhPa_850_t"],
        "t2m": g["heightAboveGround_2_2t"],
        "ws850": ws850, "ws700": ws700, "ws10g": ws10g,
        "gust": g["surface_0_gust"],
        "u100": u100, "v100": v100,
        "vrate": g["planetaryBoundaryLayer_0_VRATE"],
        "prmsl": g["meanSea_0_prmsl"],
    })
    gm = gdf.groupby("t").mean()
    # LDAPS blh grid-mean
    lgm = ldaps.groupby("forecast_kst_dtm")[["etc_0_blh"]].mean().rename(columns={"etc_0_blh":"ld_blh"})
    X = gm.join(lgm, how="outer")

    out = pd.DataFrame(index=X.index)
    # G1: hub log-law
    out["gf_ws_hub"] = X["gf_ws_hub"]
    out["gf_ws_hub_cu"] = X["gf_ws_hub"]**3
    out["gf_ws_hub_sq"] = X["gf_ws_hub"]**2
    # G2: gf100 direct + consensus
    out["gf_ws100_cu"] = X["gf_ws100_"]**3
    out["gf_shear_100_80"] = X["gf_ws100_"] - X["gf_ws80_"]
    # G3: wind direction from grid-mean u/v100 (consistent dominant dir)
    wd = (np.rad2deg(np.arctan2(-X["u100"], -X["v100"])) + 360) % 360
    out["gf_wd100_sin"] = np.sin(np.deg2rad(wd))
    out["gf_wd100_cos"] = np.cos(np.deg2rad(wd))
    # sector-binned (8 sectors) sin/cos of bin center
    sec = (np.floor((wd + 22.5) / 45.0).astype(int) % 8)
    sc = sec * 45.0
    out["gf_wdsec_sin"] = np.sin(np.deg2rad(sc))
    out["gf_wdsec_cos"] = np.cos(np.deg2rad(sc))
    out["gf_hub_x_wsin"] = X["gf_ws_hub"] * out["gf_wd100_sin"]
    out["gf_hub_x_wcos"] = X["gf_ws_hub"] * out["gf_wd100_cos"]
    # G4: 500hPa synoptic
    out["gf_gh500"] = X["gh500"]
    out["gf_ws500"] = X["gf_ws500"]
    out["gf_shear_500_850"] = X["gf_ws500"] - X["ws850"]
    block = (X.index - pd.Timedelta(hours=1)).floor("D")
    out["gf_gh500_tend"] = X["gh500"].groupby(block).diff()
    out["gf_gh500_day_mean"] = X["gh500"].groupby(block).transform("mean")
    out["gf_prmsl_tend"] = X["prmsl"].groupby(block).diff()
    # G5: stability / turbulence
    out["gf_lapse_500_850"] = X["t850"] - X["t500"]
    out["gf_stab_850_2m"] = X["t850"] - X["t2m"]
    out["gf_gust_ratio100"] = X["gust"] / X["gf_ws100_"].clip(lower=0.3)
    out["gf_vrate"] = X["vrate"]
    out["ld_blh_x_hub"] = X["ld_blh"] * X["gf_ws_hub"]
    out["gf_vrate_x_hub"] = X["vrate"] * X["gf_ws_hub"]
    return out

# feature groups mapping
GROUPS = {
    "G1_hub": ["gf_ws_hub","gf_ws_hub_cu","gf_ws_hub_sq"],
    "G2_gf100": ["gf_ws100_cu","gf_shear_100_80"],
    "G3_wdir": ["gf_wd100_sin","gf_wd100_cos","gf_wdsec_sin","gf_wdsec_cos","gf_hub_x_wsin","gf_hub_x_wcos"],
    "G4_500": ["gf_gh500","gf_ws500","gf_shear_500_850","gf_gh500_tend","gf_gh500_day_mean","gf_prmsl_tend"],
    "G5_stab": ["gf_lapse_500_850","gf_stab_850_2m","gf_gust_ratio100","gf_vrate","ld_blh_x_hub","gf_vrate_x_hub"],
}
