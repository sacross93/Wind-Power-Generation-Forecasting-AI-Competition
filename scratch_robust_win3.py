import sys,time
sys.path.insert(0,'/Users/ascentai/Desktop/code/study/practice2')
sys.path.insert(0,'/Users/ascentai/Desktop/code/study/practice2/src')
import members as M
from scratch_combine import turbine_combo, X_g4g5, bi_groups, base_tr, extra_tr
from scratch_extra2 import build_extra2

t0=time.time()
X0=X_g4g5(base_tr,extra_tr)
e2=build_extra2('train')
WIN3=['h3_curv','h3_shear_850_700','h3_shear_700_500','h3_wspbl','h3_pbl_x_hub']
Xw=X0.join(e2[WIN3].reindex(X0.index))
VS23,VE23='2023-01-01 01:00:00','2024-01-01 00:00:00'; TE23='2023-01-01 01:00:00'
G12=['kpx_group_1','kpx_group_2']
QP={'objective':'quantile','alpha':0.70,'n_jobs':4}; SEEDS=(42,7,13)

for name,X in [('A(G4G5)',X0),('WIN3',Xw)]:
    p=turbine_combo(TE23,VS23,VE23,params=QP,seeds=SEEDS,X=X,clip=1.2,tau=210)
    bi=bi_groups(p,VS23,VE23,G12)
    print(f"{name:10s} 2023-g1g2={bi[0]:.5f} @k={bi[1]} (1-nMAE={bi[2]:.5f} FICR={bi[3]:.5f}) d_vsA={bi[0]-0.64885:+.5f} [{time.time()-t0:.0f}s]",flush=True)
print("done",flush=True)
