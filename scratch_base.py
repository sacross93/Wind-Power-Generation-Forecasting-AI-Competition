import sys, time; sys.path.insert(0,'/Users/ascentai/Desktop/code/study/practice2/src')
import members as M
VS,VE='2024-01-01 01:00:00','2025-01-01 00:00:00'
t0=time.time()
preds = M.turbine('2024-01-01 01:00:00', VS, VE, params={'n_jobs':4})
bi = M.bias_invariant_score(preds)
print("turbine base", bi, "t=%.0f"%(time.time()-t0), flush=True)
