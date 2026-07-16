import scratch_lever as L
from scratch_lever import log
import time
A24=0.65094; A23=0.64885
L2={'objective':'regression','n_jobs':4}

def rob(name,**kw):
    r=L.build(L.TE23,L.VS23,L.VE23,**kw)
    b=L.bi_groups(r['preds'],L.VS23,L.VE23,L.G12)
    log(f"[23-g1g2] {name:34s} bi={b[0]:.5f} @k={b[1]} dvsA={b[0]-A23:+.5f} [{time.time()-L.t0:.0f}s]")
    return b[0]

log("=== gate-check 2024-positive configs on 2023-g1g2 ===")
rob("tau400", params=L.QP,clip=1.2,tau=400)
rob("log1p tau240", params=L.QP,clip=1.2,tau=240,logt=True)
rob("tau300", params=L.QP,clip=1.2,tau=300)

log("=== LEVER 2: monotone under L2 (only obj that allows it) ===")
r=L.build(L.TE24,L.VS24,L.VE24,params=L2,clip=1.2,tau=240); L.rep("L2 tau240 (mono ref)",r,A24)
r=L.build(L.TE24,L.VS24,L.VE24,params=L2,clip=1.2,tau=240,mono=L.HUB_PRIMARY); L.rep("L2 mono primary tau240",r,A24)
r=L.build(L.TE24,L.VS24,L.VE24,params=L2,clip=1.2,tau=240,mono=L.HUB_PRIMARY+L.GRID_WS); L.rep("L2 mono prim+grid tau240",r,A24)
log("=== BATCH3 DONE ===")
