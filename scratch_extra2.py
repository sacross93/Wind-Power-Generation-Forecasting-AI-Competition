"""Second-wave forecast features on top of G4/G5.
Grid-mean per forecast_kst_dtm; block-group neighbor ops with
block=(index-1h).floor('D'). Forecast-only (no labels)."""
import numpy as np, pandas as pd, sys
sys.path.insert(0,'/Users/ascentai/Desktop/code/study/practice2/src')
from features import load_raw

def build_extra2(split='train'):
    ldaps, gfs = load_raw(split)
    g = gfs
    ws80  = np.hypot(g["heightAboveGround_80_u"],  g["heightAboveGround_80_v"])
    ws100 = np.hypot(g["heightAboveGround_100_100u"], g["heightAboveGround_100_100v"])
    ws850 = np.hypot(g["isobaricInhPa_850_u"], g["isobaricInhPa_850_v"])
    ws700 = np.hypot(g["isobaricInhPa_700_u"], g["isobaricInhPa_700_v"])
    ws500 = np.hypot(g["isobaricInhPa_500_u"], g["isobaricInhPa_500_v"])
    wspbl = np.hypot(g["planetaryBoundaryLayer_0_u"], g["planetaryBoundaryLayer_0_v"])
    # hub log-law (same as build_extra)
    slope = (ws100 - ws80) / (np.log(100.) - np.log(80.))
    ws_hub = (ws80 + slope*(np.log(117.)-np.log(80.))).clip(lower=0.0)

    gdf = pd.DataFrame({
        "t": g["forecast_kst_dtm"],
        "ws100": ws100, "ws850": ws850, "ws700": ws700, "ws500": ws500,
        "ws_hub": ws_hub, "wspbl": wspbl,
        "dswrf": g["surface_0_dswrf"], "dlwrf": g["surface_0_dlwrf"],
        "lcc": g["lowCloudLayer_0_lcc"], "mcc": g["middleCloudLayer_0_mcc"],
        "hcc": g["highCloudLayer_0_hcc"], "tcc": g["atmosphere_0_tcc"],
        "prate": g["surface_0_prate"], "t2m": g["heightAboveGround_2_2t"],
        "r2": g["heightAboveGround_2_2r"],
    })
    gm  = gdf.groupby("t").mean()
    gsd = gdf.groupby("t")[["ws100","ws850","ws_hub"]].std()   # cross-grid dispersion

    # LDAPS radiation / thermal / precip grid-means
    ldf = pd.DataFrame({
        "t": ldaps["forecast_kst_dtm"],
        "NDNSW": ldaps["surface_0_NDNSW"], "NDNLW": ldaps["surface_0_NDNLW"],
        "SWDIR": ldaps["heightAboveGround_2_SWDIR"], "SWDIF": ldaps["heightAboveGround_2_SWDIF"],
        "lcc": ldaps["etc_0_lcc"], "mcc": ldaps["etc_0_mcc"], "hcc": ldaps["etc_0_hcc"],
        "ncpcp": ldaps["surface_0_ncpcp"], "lssrate": ldaps["surface_0_lssrate"],
        "snol": ldaps["surface_0_snol"],
        "t2": ldaps["heightAboveGround_2_t"], "r2": ldaps["heightAboveGround_2_r"],
    })
    # LDAPS hub-ish wind (ws50max grid) for consensus
    ld_u50 = (ldaps["heightAboveGround_50_50MUmax"]+ldaps["heightAboveGround_50_50MUmin"])/2
    ld_v50 = (ldaps["heightAboveGround_50_50MVmax"]+ldaps["heightAboveGround_50_50MVmin"])/2
    ldf["ld_ws50"] = np.hypot(ld_u50, ld_v50)
    lm = ldf.groupby("t").mean()

    idx = gm.index
    out = pd.DataFrame(index=idx)
    block = (idx - pd.Timedelta(hours=1)).floor("D")

    # ---- H1: LDAPS radiation / thermal diurnal + cloud ----
    out[" h1_NDNSW".strip()] = lm["NDNSW"]
    out["h1_NDNLW"] = lm["NDNLW"]
    out["h1_SWDIR"] = lm["SWDIR"]
    out["h1_SWDIF"] = lm["SWDIF"]
    out["h1_lcc"] = lm["lcc"]; out["h1_mcc"] = lm["mcc"]; out["h1_hcc"] = lm["hcc"]
    hs = np.sin(2*np.pi*idx.hour/24); hc = np.cos(2*np.pi*idx.hour/24)
    out["h1_swdir_x_hub"] = lm["SWDIR"].values * gm["ws_hub"].values
    out["h1_ndnsw_x_hub"] = lm["NDNSW"].values * gm["ws_hub"].values

    # ---- H2: precip / icing ----
    out["h2_ncpcp"] = lm["ncpcp"]; out["h2_lssrate"] = lm["lssrate"]; out["h2_snol"] = lm["snol"]
    out["h2_gf_prate"] = gm["prate"]
    tC = lm["t2"] - 273.15
    out["h2_icing"] = ((tC>-3)&(tC<2)&(lm["r2"]>90)).astype(float)
    out["h2_icing_x_hub"] = out["h2_icing"] * gm["ws_hub"].values

    # ---- H3: GFS 700 wind + vertical curvature + PBL ----
    out["h3_ws700"] = gm["ws700"]
    out["h3_curv"] = gm["ws850"] - 2*gm["ws700"] + gm["ws500"]   # profile curvature
    out["h3_shear_850_700"] = gm["ws850"] - gm["ws700"]
    out["h3_shear_700_500"] = gm["ws700"] - gm["ws500"]
    out["h3_wspbl"] = gm["wspbl"]
    out["h3_pbl_x_hub"] = gm["wspbl"] * gm["ws_hub"]

    # ---- H4: grid dispersion + LDAPS-GFS consensus ----
    out["h4_std_ws100"] = gsd["ws100"]
    out["h4_std_ws850"] = gsd["ws850"]
    out["h4_std_hub"] = gsd["ws_hub"]
    cons = gm["ws_hub"] - lm["ld_ws50"].reindex(idx)
    out["h4_consensus"] = cons
    out["h4_consensus_abs"] = cons.abs()
    out["h4_ld_ws50"] = lm["ld_ws50"].reindex(idx)

    # ---- H5: day-block aggregates of hub wind (regime context) ----
    hub = gm["ws_hub"]
    out["h5_day_max"] = hub.groupby(block).transform("max")
    out["h5_day_mean"] = hub.groupby(block).transform("mean")
    out["h5_day_std"] = hub.groupby(block).transform("std")
    out["h5_hub_minus_daymean"] = hub.values - out["h5_day_mean"].values

    return out

GROUPS2 = {
    "H1_rad":  ["h1_NDNSW","h1_NDNLW","h1_SWDIR","h1_SWDIF","h1_lcc","h1_mcc","h1_hcc","h1_swdir_x_hub","h1_ndnsw_x_hub"],
    "H2_icing":["h2_ncpcp","h2_lssrate","h2_snol","h2_gf_prate","h2_icing","h2_icing_x_hub"],
    "H3_vprof":["h3_ws700","h3_curv","h3_shear_850_700","h3_shear_700_500","h3_wspbl","h3_pbl_x_hub"],
    "H4_disp": ["h4_std_ws100","h4_std_ws850","h4_std_hub","h4_consensus","h4_consensus_abs","h4_ld_ws50"],
    "H5_regime":["h5_day_max","h5_day_mean","h5_day_std","h5_hub_minus_daymean"],
}

if __name__=="__main__":
    e=build_extra2('train')
    print(e.shape)
    print(e.describe().T[["mean","std","min","max"]])
    print("nan frac:\n", e.isna().mean())
