"""The jump / restore / jump+restore task variants mentioned in tasks.py.
Drop this file next to engine/tasks.py (i.e. engine/tasks_extra.py) and use:

    from engine.tasks_extra import task_jump, task_restore, task_jump_restore

Same TaskSpec / make_morph_mpc machinery as task_hop; the engine's MPC context already
exposes every weight these objectives use (Q, Q2, R_eff, R_work, R_kin, sigma).
"""

from __future__ import annotations

import math

import casadi as ca

from .dynamics import make_morph_x0, stable_well_rel
from .tasks import TaskSpec, _flip_guess
import numpy as np


# ---------------------------------------------------------------------------
# T1 — JUMP to apex height h
# ---------------------------------------------------------------------------

def task_jump(target_h: float = 0.16, N: int = 20, alpha0_deg: float = 0.0,
              d0: float = 0.06, dy_stop: float = 0.01, rel_extra: float = 0.0005, mass: float = 0.15) -> TaskSpec:
    # Start in the HIGH-energy (shallow / loaded) stable well of E(dy) — the snap releases that
    # stored energy for the jump.  (NOT the unstable flat point dy=0.)
    def make_x0(template, topo):
        return make_morph_x0(template, d=d0, center_y=0.0, outer_y=-(dy_stop + rel_extra), topo=topo)

    def objective(c):
        gauss = ca.exp(-((c.com_smoothmax - c.target) ** 2) / (2 * c.sigma ** 2))
        effort = c.R_eff * (ca.sumsqr(ca.diff(c.alpha)) + ca.sumsqr(ca.diff(c.d)) + ca.sumsqr(ca.diff(c.stop)))
        work = c.R_launch * c.W_launch/(mass * 9.81 * target_h)                # energy use: as little as possible
        reach = ca.fmin(c.com_smoothmax, c.target)
        return -c.Q * gauss -c.Q2 * reach + c.Q2 * c.E_el_apex + effort + work

    def constraints(c):
        return [(c.d[0], d0 - 1e-4, d0 + 1e-4), 
                (c.stop[0], dy_stop - 1e-4, dy_stop + 1e-4)]

    # flipped jumper: hold alpha low, then flip HIGH to fling the body up / press the foot down
    return TaskSpec("jump", N, target_h, make_x0, objective,
                    cut_at_apex=False, alpha0_deg=alpha0_deg, d0=d0, dy=dy_stop,
                    guess=None, constraints=constraints)


# ---------------------------------------------------------------------------
# T2 — RESTORE: capture the fall energy from a buckled, airborne, falling start
# ---------------------------------------------------------------------------

def task_restore(topo, N: int = 20, foot_h: float = 0.22, v_fall: float = -1.6,
                 d0: float = 0.09, alpha0_deg: float = 30.0, L0_fixed: float = None,
                 motor_work: float = 2.0, snap_threshold: float = 0.002) -> TaskSpec:
    # Airborne + falling: the foot (centre) starts at foot_h, the body (outer pair) above it,
    # everything descending at v_fall.  On landing the foot hits the ground first and the impact
    # should compress/buckle the truss — captured into the elastic store.
    def make_x0(template, topo):
        # airborne + falling, in the LOW-energy (relaxed) well; the landing impact loads it up
        rel = stable_well_rel(template, topo, math.radians(alpha0_deg), d0, which="low", L0_fixed=L0_fixed)
        if rel > 0:
            rel = stable_well_rel(template, topo, math.radians(alpha0_deg), d0, which="high", L0_fixed=L0_fixed)

        return make_morph_x0(template, d=d0, center_y=foot_h, outer_y=foot_h - rel,
                             center_vy=v_fall, outer_vy=v_fall, topo=topo)

    def objective(c):
        # maximize elastic energy gained during the fall without coming from the motors; penalize leftover kinetic energy
        # (energy that bounced away instead of being captured) + morph effort.
        effort = c.R_eff * ca.sumsqr(ca.diff(c.d))

        M = 3                                                    # stored energy = mean of the last 3 steps
        E_end = ca.sum1(ca.vertcat(*c.E_el[-M:])) / M
        gain = E_end - c.E_el_initial
        work = motor_work * c.morph_work_pos                       # motor energy (positive part)
        effort = c.R_eff * ca.sumsqr(ca.diff(c.d))               # smooth d(t)
        n_out = len(topo.outer)
        outer_y = sum(c.x_final[2 * i + 1] for i in topo.outer) / n_out
        rel_final = c.x_final[2 * topo.center + 1] - outer_y
        snap_pen = 1e5 * ca.fmax(0, snap_threshold - rel_final) ** 2      # smooth push to snap
        return -c.Q2 * (gain - work) + c.R_kin * c.KE_final + effort + snap_pen
    

    def constraints(c):
        cons = []

        center_y = c.x_final[2 * topo.center + 1]
        cons.append((center_y, -0.05, 0.05))  # metres

        cons.append((c.d[0], d0 - 1e-4, d0 + 1e-4))

        return cons

    def _guess(alpha0_deg, d0):
        def g(N):
            alpha = np.full(N, math.radians(alpha0_deg))
            d = np.full(N, d0)
            return np.concatenate([alpha, d])
        return g

    return TaskSpec("restore", N, 0.0, make_x0, objective,
                    alpha0_deg=alpha0_deg, d0=d0, guess=_guess(alpha0_deg, d0), constraints=constraints)


# ---------------------------------------------------------------------------
# T3 — JUMP + RESTORE: the full cycle in one horizon
# ---------------------------------------------------------------------------

def task_jump_restore(topo, target_h: float = 0.16, N: int = 20, alpha0_deg: float = 0.0,
              d0: float = 0.06, dy_stop: float = 0.01, mass: float = 0.15,
              rel_extra: float = 0.0005) -> TaskSpec:
    
    def make_x0(template, topo):
        return make_morph_x0(template, d=d0, center_y=0.0, outer_y=-(dy_stop + rel_extra), topo=topo)

    def rel_final_of(c):
        outer_y = sum(c.x_final[2 * i + 1] for i in topo.outer) / len(topo.outer)
        return c.x_final[2 * topo.center + 1] - outer_y

    def objective(c):
        effort = ca.sumsqr(ca.diff(c.d)) / 0.003**2 + ca.sumsqr(ca.diff(c.stop)) / 0.003**2

        M = 3                                                    # stored energy = mean of the last 3 steps
        E_end = ca.sum1(ca.vertcat(*c.E_el[-M:])) / M
        score = (E_end - 2*c.morph_work_pos)/(mass*9.81*target_h)

        rel_rest = dy_stop + rel_extra 
        rest_pen = ((rel_final_of(c) - rel_rest)/0.01)**2
        cycle_pen = ((c.stop[-1] -dy_stop)/0.01)**2

        eps = 1e-3
        z_reach = (target_h - 0.005 - c.com_smoothmax) / 0.01
        reached =  (0.5 * (z_reach + ca.sqrt(z_reach*z_reach + eps*eps)))**2

        return (-10 * score + 0.03 * effort + 1.0 * c.KE_final / (mass * 9.81 * target_h)
                + 5 * cycle_pen + 5 * rest_pen + 10 * reached)

    def constraints(c):
        cons = []

        cons.append((c.d[0], d0 - 1e-4, d0 + 1e-4))

        cons.append((c.stop[0], dy_stop - 1e-4, dy_stop + 1e-4))

        center_y = c.x_final[2 * topo.center + 1]
        cons.append((center_y, -0.05, 0.05)) 

        return cons

    return TaskSpec("jump_restore", N, target_h, make_x0, objective,
                    cut_at_apex=False, alpha0_deg=alpha0_deg, d0=d0, dy=dy_stop,
                    guess=None, constraints=constraints)


TASKS = {"jump": task_jump, "restore": task_restore, "jump_restore": task_jump_restore}
