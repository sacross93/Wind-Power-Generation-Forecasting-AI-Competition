import sys,time
sys.path.insert(0,'/Users/ascentai/Desktop/code/study/practice2')
sys.path.insert(0,'/Users/ascentai/Desktop/code/study/practice2/src')
import members as M
from scratch_combine import turbine_combo, X_g4g5, base_tr, extra_tr
from scratch_extra2 import build_extra2

t0=time.time()
X0=X_g4g5(base_tr,extra_tr)
e2=build_extra2('train')
VS,VE='2024-01-01 01:00:00','2025-01-01 00:00:00'; TE='2024-01-01 01:00:00'
QP={'objective':'quantile','alpha':0.70,'n_jobs':4}
SEEDS=(42,7,13); A_BASE=0.65094

def run(name,cols):
    Xg=X0.join(e2[cols].reindex(X0.index)) if cols else X0
    p=turbine_combo(TE,VS,VE,params=QP,seeds=SEEDS,X=Xg,clip=1.2,tau=210)
    bi=M.bias_invariant_score(p)
    print(f"{name:20s} bi2024={bi[0]:.5f} @k={bi[1]} d={bi[0]-A_BASE:+.5f} [{time.time()-t0:.0f}s]",flush=True)
    return bi[0]

VARS={
 'curv_only':['h3_curv','h3_shear_850_700','h3_shear_700_500'],
 'pbl_only':['h3_wspbl','h3_pbl_x_hub'],
 'ws700_only':['h3_ws700'],
 'curv+pbl':['h3_curv','h3_shear_850_700','h3_shear_700_500','h3_wspbl','h3_pbl_x_hub'],
 'curv+ws700':['h3_ws700','h3_curv','h3_shear_850_700','h3_shear_700_500'],
 'noshear':['h3_ws700','h3_curv','h3_wspbl','h3_pbl_x_hub'],
}
which=sys.argv[1] if len(sys.argv)>1 else 'all'
for n,c in VARS.items():
    if which in ('all',n): run(n,c)
print("done",flush=True)
