"""Candidate LDAPS/GFS feature groups NOT in recipe A, grid-mean keyed by
forecast_kst_dtm. Rule-compliant: forecast-only, tendencies use block=(idx-1h).floor('D')."""
import numpy as np, pandas as pd, sys
sys.path.insert(0,'/Users/ascentai/Desktop/code/study/practice2/src')
from features import load_raw


def build_lever(split='train'):
    ldaps, gfs = load_raw(split)
    lg = ldaps.groupby('forecast_kst_dtm')
    gg = gfs.groupby('forecast_kst_dtm')
    out = pd.DataFrame(index=lg.mean(numeric_only=True).index)

    # ---- RAD: LDAPS radiation + GFS radiation (grid-mean) ----
    for c in ['surface_0_NDNSW','surface_0_NDNLW','heightAboveGround_2_SWDIR','heightAboveGround_2_SWDIF']:
        out['ld_'+c.split('_')[-1]] = lg[c].mean()
    gr = gg[['surface_0_dswrf','surface_0_dlwrf']].mean()
    out['gf_dswrf'] = gr['surface_0_dswrf']; out['gf_dlwrf'] = gr['surface_0_dlwrf']

    # ---- CLD: clouds not in A (hcc, mcc from ldaps; gf cloud layers) ----
    out['ld_hcc'] = lg['etc_0_hcc'].mean()
    out['ld_mcc'] = lg['etc_0_mcc'].mean()
    gc = gg[['lowCloudLayer_0_lcc','middleCloudLayer_0_mcc','highCloudLayer_0_hcc']].mean()
    out['gf_lcc'] = gc['lowCloudLayer_0_lcc']; out['gf_mcc'] = gc['middleCloudLayer_0_mcc']
    out['gf_hcc'] = gc['highCloudLayer_0_hcc']

    # ---- HUM: humidity not in A ----
    out['ld_q2m'] = lg['heightAboveGround_2_q'].mean()
    gh = gg[['heightAboveGround_2_2sh','heightAboveGround_2_2d','isobaricInhPa_850_r']].mean()
    out['gf_q2m'] = gh['heightAboveGround_2_2sh']
    out['gf_dpt_dep'] = gg['heightAboveGround_2_2t'].mean() - gh['heightAboveGround_2_2d']
    out['gf_r850'] = gh['isobaricInhPa_850_r']

    # ---- PRECIP / icing ----
    lp = lg[['surface_0_lssrate','surface_0_ncpcp']].mean()
    out['ld_lssrate'] = lp['surface_0_lssrate']; out['ld_ncpcp'] = lp['surface_0_ncpcp']
    out['gf_tp'] = gg['surface_0_tp'].mean()
    # sharper icing: T in [-8,2]C and RH>90 (magnitude, not binary)
    t2 = lg['heightAboveGround_2_t'].mean() - 273.15
    r2 = lg['heightAboveGround_2_r'].mean()
    out['ld_icing_mag'] = (np.clip(1 - np.abs(t2 + 3)/5, 0, 1) * np.clip((r2-85)/15, 0, 1))

    # ---- BLW5: 5m boundary-layer wind as extra low-level wind ----
    blws = np.hypot(ldaps['heightAboveGround_5_XBLWS'], ldaps['heightAboveGround_5_YBLWS'])
    tmp = pd.DataFrame({'t': ldaps['forecast_kst_dtm'], 'blws': blws,
                        'x': ldaps['heightAboveGround_5_XBLWS'], 'y': ldaps['heightAboveGround_5_YBLWS']})
    tg = tmp.groupby('t')
    out['ld_blws5'] = tg['blws'].mean()
    out['ld_blws5_cu'] = out['ld_blws5']**3
    wd = (np.rad2deg(np.arctan2(-tg['x'].mean(), -tg['y'].mean())) + 360) % 360
    out['ld_blws5_wdsin'] = np.sin(np.deg2rad(wd)); out['ld_blws5_wdcos'] = np.cos(np.deg2rad(wd))
    ws50 = np.hypot((ldaps['heightAboveGround_50_50MUmax']+ldaps['heightAboveGround_50_50MUmin'])/2,
                    (ldaps['heightAboveGround_50_50MVmax']+ldaps['heightAboveGround_50_50MVmin'])/2)
    ws50m = pd.Series(ws50.values, index=ldaps['forecast_kst_dtm'].values).groupby(level=0).mean()
    out['ld_blws5_shear'] = ws50m.reindex(out.index) - out['ld_blws5']

    # ---- PTEND: surface pressure / prmsl tendency (block-grouped) ----
    sp = lg['surface_0_sp'].mean()
    prmsl = lg['meanSea_0_prmsl'].mean()
    block = (out.index - pd.Timedelta(hours=1)).floor('D')
    out['ld_sp_tend'] = sp.groupby(block).diff()
    out['ld_prmsl'] = prmsl
    out['ld_prmsl_tend'] = prmsl.groupby(block).diff()
    out['ld_prmsl_tend3'] = prmsl.groupby(block).diff(3)

    # ---- GPBL: GFS planetary boundary-layer wind speed ----
    pblws = np.hypot(gfs['planetaryBoundaryLayer_0_u'], gfs['planetaryBoundaryLayer_0_v'])
    out['gf_pblws'] = pd.Series(pblws.values, index=gfs['forecast_kst_dtm'].values).groupby(level=0).mean()
    out['gf_pblws_cu'] = out['gf_pblws']**3

    return out


LGROUPS = {
    'RAD':   ['ld_NDNSW','ld_NDNLW','ld_SWDIR','ld_SWDIF','gf_dswrf','gf_dlwrf'],
    'CLD':   ['ld_hcc','ld_mcc','gf_lcc','gf_mcc','gf_hcc'],
    'HUM':   ['ld_q2m','gf_q2m','gf_dpt_dep','gf_r850'],
    'PRECIP':['ld_lssrate','ld_ncpcp','gf_tp','ld_icing_mag'],
    'BLW5':  ['ld_blws5','ld_blws5_cu','ld_blws5_wdsin','ld_blws5_wdcos','ld_blws5_shear'],
    'PTEND': ['ld_sp_tend','ld_prmsl','ld_prmsl_tend','ld_prmsl_tend3'],
    'GPBL':  ['gf_pblws','gf_pblws_cu'],
}
