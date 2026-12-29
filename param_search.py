"""Fixed-parameter fall for the torsion-free truss + dy_stop model (config_1/physics_1/dynamics_1).
L0 and dy_stop are made RUNTIME INPUTS of the step function, so searching over them needs no rebuilds."""

import math, time
from itertools import product
import numpy as np
import casadi as ca
from engine.dynamics import build_regen_jumper, MorphTopology, make_morph_x0, morph_elastic_energy, stable_well_rel
from engine.physics import _ode_expr

KS = 900.0
template = build_regen_jumper(ks_truss=KS, use_tors_springs=False)
topo = MorphTopology(template)

for i in topo.outer:                     
    template.nodes[i].y_group = 1

DT_PHYS = 0.0005
N_SUB = 60
N_METER = 12
DT_C = DT_PHYS * N_SUB
G = 9.81
C_Y = 2 * topo.center + 1
O_Y = [2 * i + 1 for i in topo.outer]
snap_threshold = 0.002

def _build():
    n = len(template.nodes)
    x = ca.MX.sym("x", 4 * n)
    d_prev, d_next = ca.MX.sym("d_prev"), ca.MX.sym("d_next")
    L0, dy_stop = ca.MX.sym("L0"), ca.MX.sym("dy_stop")
    template.dy_stop_max = dy_stop                       # symbolic -> runtime input
    u0, eps = ca.MX(0.0), 1e-3
    E_at = lambda s, d: morph_elastic_energy(template, topo, s, 0.0, d, L0_fixed=L0)
    def f(s, d):
        return _ode_expr(template, s, u0,
                         pos_override={i: (sg * d, s[2 * i + 1]) for i, sg in topo.foot_signs.items()},
                         L0_override={j: L0 for j in topo.truss_idxs})
    
    base, rem = divmod(N_SUB, N_METER)
    xk = x
    d_lo = d_prev
    Wpos = ca.MX(0.0)
    Wnet = ca.MX(0.0)

    for i in range(1, N_METER + 1):
        d_hi = d_prev + (d_next - d_prev) * i / N_METER
        dW = E_at(xk, d_hi) - E_at(xk, d_lo)
        Wnet += dW
        Wpos += 0.5 * (dW + ca.sqrt(dW * dW + eps * eps) - eps)
        for _ in range(base + (1 if i <= rem else 0)):
            k1 = f(xk, d_hi) 
            k2 = f(xk + DT_PHYS / 2 * k1, d_hi)
            k3 = f(xk + DT_PHYS / 2 * k2, d_hi)
            k4 = f(xk + DT_PHYS * k3, d_hi)
            xk = xk + DT_PHYS / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        d_lo = d_hi

    F = ca.Function("step", [x, d_prev, d_next, L0, dy_stop], [xk, Wpos, Wnet])
    d = ca.MX.sym("d")
    Efn = ca.Function("E", [x, d, L0], [morph_elastic_energy(template, topo, x, 0.0, d, L0_fixed=L0)])
    template.dy_stop_max = 0.02
    return F, Efn

F_step, E_fn = _build()

def simulate_fall(alpha, d_init, d_test, dy_stop, foot_h=0.22, v_fall=-1.6, T=0.45):
    L0 = d_init / math.cos(alpha)            
    h = d_init * math.tan(alpha)            

    # #because now the two wells are symmetrical, sometimes the lower well is the 2nd one, so we should put the smaller one for the position
    rel = stable_well_rel(template, topo, alpha, d_test, which="low", L0_fixed=L0)
    if rel > 0:
        rel = stable_well_rel(template, topo, alpha, d_test, which="high", L0_fixed=L0)
    x = make_morph_x0(template, d=d_test, center_y=foot_h, outer_y=foot_h - rel,
                      center_vy=v_fall, outer_vy=v_fall, topo=topo)

    E0 = float(E_fn(x, d_test, L0))
    d_prev = d_test
    W = 0.0
    rels = [x[C_Y] - np.mean(x[O_Y])]
    Es =  [E0]

    for k in range(int(T / DT_C)):
        out = F_step(x, d_prev, d_test, L0, dy_stop)
        x = np.array(out[0]).flatten()
        W += float(out[1])
        d_prev = d_test
        rels.append(x[C_Y] - np.mean(x[O_Y]))
        Es.append(float(E_fn(x, d_test, L0)))

    rels = np.array(rels)
    Es = np.array(Es)

    rel_end = float(np.mean(rels[-3:]))
    E_end = float(np.mean(Es[-3:]))

    return dict(snapped=rel_end > snap_threshold, progress=float((rels.max() + h) / h), rel_end=rel_end,
                E_final=E_end, E_init=E0, W_pos=W, free_gain=E_end - E0 - W,
                E_pred_stop=KS * (L0 - math.hypot(d_test, dy_stop)) ** 2,
                barrier=KS * (L0 - d_test) ** 2, settle_std=float(np.std(Es[-5:])))

