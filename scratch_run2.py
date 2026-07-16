import sys, time; sys.path.insert(0,'/Users/ascentai/Desktop/code/study/practice2/src')
sys.path.insert(0,'/Users/ascentai/Desktop/code/study/practice2')
import members as M
from scratch_extra import build_extra, GROUPS
VS,VE='2024-01-01 01:00:00','2025-01-01 00:00:00'
TE='2024-01-01 01:00:00'
extra = build_extra('train')
base = M.feats('train')

# combos to test; edit COMBOS after seeing single-group results
COMBOS = eval(sys.argv[1]) if len(sys.argv)>1 else {
    "G1": ["G1_hub"],
}

def run(name, groupkeys):
    cols=[]; [cols.extend(GROUPS[g]) for g in groupkeys]
    X2 = base.copy().join(extra[cols].reindex(base.index))
    t0=time.time()
    p = M.turbine(TE, VS, VE, params={'n_jobs':4}, X=X2)
    bi = M.bias_invariant_score(p)
    print(f"{name:22s} biFoldB={bi[0]:.5f} @k={bi[1]} (1-nMAE={bi[2]:.5f} FICR={bi[3]:.5f}) d={bi[0]-0.64119:+.5f} [{time.time()-t0:.0f}s]", flush=True)

for name, gks in COMBOS.items():
    run(name, gks)
