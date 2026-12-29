"""The actual physics, written symbolically in CasADi (so we can both simulate it and hand it to
the optimizer). Spring forces + a smoothed ground contact, integrated with RK4. You won't need to
touch this — _ode_expr is the force assembly dynamics.py builds the morph model on top of.

State is a flat vector: [x0,y0, x1,y1, ... | vx0,vy0, vx1,vy1, ...] = 4*n_nodes.
Index it with get_pos(state, i) / get_vel(state, i), never by hand.
"""

from __future__ import annotations

import numpy as np
import casadi as ca

from .config import RobotConfig

_EPS = 1e-6

# Smoothing for ground-contact fmax — replaces ca.fmax(0, x) with a C²-smooth
# approximation so IPOPT gets well-defined second derivatives.
# Value: smooth_max(0, ε) = ε/2 ≈ 0.05 N — negligible vs F_max=15 N.
# Transition width: |x| < ε covers only ~12 μm penetration (kg=8000, ε=0.1 N).
_CONTACT_SMOOTH_EPS = 0.1   # Newtons


def _smooth_max_zero(x: ca.MX) -> ca.MX:
    """C²-smooth approximation of max(0, x).

    smooth_max(x) = (x + sqrt(x² + ε²)) / 2
    Error at x=0: ε/2.  For |x| ≫ ε the error vanishes.
    """
    eps = _CONTACT_SMOOTH_EPS
    return (x + ca.sqrt(x * x + eps * eps)) / 2


def _ode_expr(config: RobotConfig, x: ca.MX, u: ca.MX,
              *, pos_override=None, L0_override=None, theta0_override=None,
              dy_stop_override=None) -> ca.MX:
    """Return x_dot as a raw MX expression — NOT wrapped in a Function.

    Using raw expressions (rather than Function call-nodes) inside the RK4
    loop avoids the nested-call expansion issue that causes CasADi to silently
    return the input unchanged when evaluating numerically.

    The optional overrides make geometry SYMBOLIC (the morph actuator — regen_hop):
      ``pos_override[i]``    → (x_expr, y_expr) used instead of the state for node i
                              (feet are slaved to ±d, so their x is the symbolic d);
      ``L0_override[j]``     → rest length of spring j  (truss L0 = sqrt(d²+h_apex²));
      ``theta0_override[k]`` → rest angle of torsional spring k  (θ0 = ∓α).
    Defaults (None) reproduce the baked-config behaviour exactly — the existing
    callers (build_ode / build_rk4_step) are unaffected.
    """
    n = len(config.nodes)
    po = pos_override or {}
    L0o = L0_override or {}
    th0o = theta0_override or {}

    # clamp control
    act_spring  = next((s  for s  in config.springs if s.is_actuated),  None)
    act_node_cfg= next((nd for nd in config.nodes   if nd.is_actuated), None)
    F_max = float(act_spring.F_max if act_spring else
                  (act_node_cfg.F_max if act_node_cfg else 0.0))
    u_c = ca.fmin(ca.fmax(u, -F_max), F_max)

    def pos(i):
        return po[i] if i in po else (x[2 * i], x[2 * i + 1])

    def vel(i):
        return x[2 * n + 2 * i], x[2 * n + 2 * i + 1]

    Fx = [ca.MX(0.0)] * n
    Fy = [ca.MX(0.0)] * n

    # Step 1 — gravity
    for i, node in enumerate(config.nodes):
        if not node.is_fixed:
            Fy[i] = Fy[i] - node.mass * config.g

    # Step 2 — spring-damper (+ spring actuator)
    for j, spring in enumerate(config.springs):
        ni, nk = spring.node_i, spring.node_k
        xi, yi   = pos(ni);  xk, yk   = pos(nk)
        vxi, vyi = vel(ni);  vxk, vyk = vel(nk)

        dx = xk - xi
        dy = yk - yi
        l  = ca.sqrt(dx*dx + dy*dy + _EPS**2)
        ex = dx / l
        ey = dy / l

        l_dot = (vxk - vxi)*ex + (vyk - vyi)*ey
        F_mag = spring.ks * (l - L0o.get(j, spring.L0)) + spring.bs * l_dot

        Fx[ni] = Fx[ni] + F_mag * ex
        Fy[ni] = Fy[ni] + F_mag * ey
        Fx[nk] = Fx[nk] - F_mag * ex
        Fy[nk] = Fy[nk] - F_mag * ey

        if spring.is_actuated:
            Fx[ni] = Fx[ni] - u_c * ex
            Fy[ni] = Fy[ni] - u_c * ey
            Fx[nk] = Fx[nk] + u_c * ex
            Fy[nk] = Fy[nk] + u_c * ey

    # Step 2b — external node actuator
    if act_node_cfg is not None:
        act_node_idx = next(
            i for i, nd in enumerate(config.nodes) if nd.is_actuated
        )
        if act_node_cfg.actuator_axis == "y":
            Fy[act_node_idx] = Fy[act_node_idx] + u_c
        else:
            Fx[act_node_idx] = Fx[act_node_idx] + u_c

    # Step 2c — torsional (angular) springs: M = −(k_θ(θ−θ0) + b_θ·θ̇) distributed to
    # the three nodes.  θ = atan2(cross, dot) of (ref−vertex) vs (arm−vertex) — the SAME
    # convention as config.signed_angle / energy.torsional_energy.  The Cartesian node
    # forces are the energy gradient  F_z = −∂U/∂z = −k_θ(θ−θ0)·∂θ/∂z  (+ the damping
    # term), so the dynamics integrate exactly the conservative force the quasi-static
    # double-well characterization maps.  (Empty list ⇒ no-op: linear/snap unaffected.)
    for ti, t in enumerate(config.torsional_springs):
        Vx, Vy = pos(t.vertex)
        Rx, Ry = pos(t.ref)
        Ax, Ay = pos(t.arm)
        vVx, vVy = vel(t.vertex)
        vRx, vRy = vel(t.ref)
        vAx, vAy = vel(t.arm)

        bx, by = Rx - Vx, Ry - Vy            # reference segment (vertex→ref)
        ax, ay = Ax - Vx, Ay - Vy            # arm segment (vertex→arm)
        theta = ca.atan2(bx * ay - by * ax, bx * ax + by * ay)

        a2 = ax * ax + ay * ay + _EPS**2
        b2 = bx * bx + by * by + _EPS**2
        # ∂θ/∂node: the arm endpoint rotates +CCW about the vertex (gA ⟂ arm); the ref
        # endpoint enters with the opposite sense (gR ⟂ ref); the vertex closes the
        # triple so the three gradients sum to zero (angle is translation-invariant).
        gAx, gAy = -ay / a2,  ax / a2
        gRx, gRy =  by / b2, -bx / b2
        gVx, gVy = -(gAx + gRx), -(gAy + gRy)

        theta_dot = (gAx * vAx + gAy * vAy
                     + gRx * vRx + gRy * vRy
                     + gVx * vVx + gVy * vVy)
        M = -(t.k_theta * (theta - th0o.get(ti, t.theta0)) + t.b_theta * theta_dot)

        Fx[t.arm]    = Fx[t.arm]    + M * gAx
        Fy[t.arm]    = Fy[t.arm]    + M * gAy
        Fx[t.ref]    = Fx[t.ref]    + M * gRx
        Fy[t.ref]    = Fy[t.ref]    + M * gRy
        Fx[t.vertex] = Fx[t.vertex] + M * gVx
        Fy[t.vertex] = Fy[t.vertex] + M * gVy

    # Step 3 — ground contact: smooth_max(0, -kg*y - bg*vy)
    # Uses C²-smooth approximation instead of ca.fmax so IPOPT's Hessian is
    # well-defined everywhere (ca.fmax gives a kink at 0 → Hessian discontinuity
    # → oscillating line-search).  Approximation error < ε/2 = 0.05 N at y=0.
    for i, node in enumerate(config.nodes):
        if node.is_contact:
            _, yi  = pos(i)
            _, vyi = vel(i)
            fc = _smooth_max_zero(-config.kg * yi - config.bg * vyi)
            Fy[i] = Fy[i] + fc

    # Step 3c - stop contact: smooth_max(0, -ks*(y_center-y_outer) - bs*(vy_center - vy_outer))
    #Find the outer and the center nodes with initial x0
    outer = []
    for i, node in enumerate(config.nodes):
        if abs(node.x0) > 1e-8:
            outer.append(i)
        if abs(node.x0) <= 1e-8:
            center = i

    dy_stop = config.dy_stop_max if dy_stop_override is None else dy_stop_override
    if dy_stop is not None:
        y_outer_mean = sum(pos(i)[1] for i in outer)/len(outer)
        vy_outer_mean = sum(vel(i)[1] for i in outer)/len(outer)
        dy = pos(center)[1] - y_outer_mean
        dvy = vel(center)[1] - vy_outer_mean
        f_stop = _smooth_max_zero((dy - dy_stop)*config.k_stop + dvy*config.b_stop)
        Fy[center] = Fy[center] - f_stop

        for i in outer:
            Fy[i] = Fy[i] + f_stop/len(outer)

    # Step 3b — shared y-groups
    groups: dict[int, list[int]] = {}
    for i, node in enumerate(config.nodes):
        if node.y_group >= 0:
            groups.setdefault(node.y_group, []).append(i)

    group_ay: dict[int, ca.MX] = {}
    for g, members in groups.items():
        gFy = sum(Fy[i] for i in members)
        gM  = sum(config.nodes[i].mass for i in members)
        group_ay[g] = gFy / gM

    # Step 4 — accelerations
    ax_list = []
    ay_list = []
    for i, node in enumerate(config.nodes):
        if node.is_fixed:
            ax_list.append(ca.MX(0.0))
            ay_list.append(ca.MX(0.0))
        else:
            ax_list.append(ca.MX(0.0) if node.lock_x else Fx[i] / node.mass)
            ay_list.append(
                group_ay[node.y_group] if node.y_group >= 0
                else Fy[i] / node.mass
            )

    # Assemble x_dot = [velocities | accelerations]
    rows = []
    for i in range(n):
        rows.append(x[2*n + 2*i])       # vx_i
        rows.append(x[2*n + 2*i + 1])   # vy_i
    for i in range(n):
        rows.append(ax_list[i])
        rows.append(ay_list[i])

    return ca.vertcat(*rows)


def build_ode(config: RobotConfig) -> ca.Function:
    """Return CasADi f(x, u) -> x_dot matching dynamics.py."""
    n     = len(config.nodes)
    x     = ca.MX.sym("x", 4 * n)
    u     = ca.MX.sym("u")
    x_dot = _ode_expr(config, x, u)
    return ca.Function("ode", [x, u], [x_dot], ["x", "u"], ["x_dot"])


def build_rk4_step(
    config:     RobotConfig,
    dt_physics: float = 0.0005,
    n_substeps: int   = 20,
) -> ca.Function:
    """Return CasADi F(x, u) -> x_next matching PogoSimulator exactly.

    Uses n_substeps RK4 steps of dt_physics each.  The raw MX expressions
    (via _ode_expr) are inlined directly — no nested Function call-nodes —
    so the graph evaluates correctly both symbolically and numerically.

    Default: 20 × 0.0005 s = 0.01 s per action step (= PogoSimulator.dt_rl).
    Contact spring stability: |omega * dt_physics| = 400 * 0.0005 = 0.2 ≪ 2.8.
    """
    n  = len(config.nodes)
    x  = ca.MX.sym("x", 4 * n)
    u  = ca.MX.sym("u")

    xk = x
    for _ in range(n_substeps):
        k1 = _ode_expr(config, xk,                       u)
        k2 = _ode_expr(config, xk + dt_physics/2 * k1,  u)
        k3 = _ode_expr(config, xk + dt_physics/2 * k2,  u)
        k4 = _ode_expr(config, xk + dt_physics    * k3, u)
        xk = xk + dt_physics / 6 * (k1 + 2*k2 + 2*k3 + k4)

    return ca.Function("rk4", [x, u], [xk], ["x", "u"], ["x_next"])


# ---------------------------------------------------------------------------
# State-vector helpers  (numpy, used by simulator / record / env)
# ---------------------------------------------------------------------------

def get_pos(state: np.ndarray, i: int) -> np.ndarray:
    """Return (x, y) position of node i from flat state vector."""
    return state[2 * i : 2 * i + 2]


def get_vel(state: np.ndarray, i: int) -> np.ndarray:
    """Return (vx, vy) velocity of node i from flat state vector."""
    n = len(state) // 4
    return state[2 * n + 2 * i : 2 * n + 2 * i + 2]


def make_x0(config: RobotConfig) -> np.ndarray:
    """Zero-velocity initial state from node rest positions."""
    n = len(config.nodes)
    state = np.zeros(4 * n, dtype=np.float64)
    for i, nd in enumerate(config.nodes):
        state[2 * i]     = nd.x0
        state[2 * i + 1] = nd.y0
    return state
