import math, time
import numpy as np
from scipy.stats import qmc
from scipy.optimize import differential_evolution
import param_search as ps

LO = np.array([2.0, 0.01, 0.01, 0.005])     # alpha_deg, d_init, d_land, dy_stop
HI = np.array([25.0, 0.12, 0.12, 0.04])
KE_TOT = 0.5 * 0.15 * (1.6 ** 2 + 2 * 9.81 * 0.22)   # kinetic energy of all 3 masses at touchdown [J]
snap_threshold = 0.002

def run(p):
    r = ps.simulate_fall(math.radians(p[0]), p[1], p[2], p[3])
    r["snapped"] = r["rel_end"] > snap_threshold      
    return r

def objective(p):
    r = run(p)
    if not r["snapped"]:
        return 1e6
    return -r["free_gain"]

t0 = time.time()
pts = qmc.scale(qmc.Sobol(d=4, seed=0).random(512), LO, HI)
rows = [(p, run(p)) for p in pts]
snap = [(p, r) for p, r in rows if r["snapped"]]
print(f"screen: 512 evals in {time.time()-t0:.0f}s; snapped {len(snap)}/512")
for lo, hi in [(0.005, 0.01), (0.01, 0.02), (0.02, 0.03), (0.03, 0.04)]:
    sub = [(p, r) for p, r in snap if lo <= p[3] < hi]
    if sub:
        p, r = max(sub, key=lambda pr: pr[1]["free_gain"])
        print(f"  dy_stop in [{lo},{hi}): n={len(sub):3d} best free_gain={r['free_gain']:.4f} J at alpha={p[0]:.1f} d_init={p[1]:.3f} d={p[2]:.3f} dy_stop={p[3]:.4f}")

t0 = time.time()
res = differential_evolution(objective, list(zip(LO, HI)), maxiter=25, popsize=12, seed=1, tol=1e-8, polish=False)
r = run(res.x)
print(f"DE: {time.time()-t0:.0f}s nfev={res.nfev}")
print("best params: alpha=%.2f deg, d_init=%.4f, d=%.4f, dy_stop=%.4f" % tuple(res.x))
print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
print(f"E_final / KE_touchdown = {r['E_final']/KE_TOT:.2f}   (must stay < 1)")
print(f"Free gain {r['free_gain']} and rel_end {r['rel_end']}")
