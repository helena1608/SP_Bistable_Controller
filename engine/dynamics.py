"""The hopper model with our two control knobs baked in as runtime inputs.

The mechanism: two "body" nodes and one "foot" node, joined by two truss springs and two torsion
springs (a von Mises truss). No propulsion motor at all — energy only goes in by MORPHING the rest
shape, via:
  alpha = torsion rest angle (theta0 = -/+alpha)
  d     = outer half-separation (feet slaved to +/- d, truss rest length L0 = sqrt(d^2 + h^2))

build_regen_jumper() gives you the model. build_morph_rk4_step[/_metered]() give you a CasADi step
F(x, alpha, d) -> x_next that the optimizer and any sim call once per control step. The _metered one
also returns how much motor work the morph did (honestly split, so pumping the spring at rest costs
what it stores). build_morph_energy_fn() is just the elastic energy E(x, alpha, d).
"""

from __future__ import annotations

import numpy as np
import casadi as ca

from .config import (
    RobotConfig, NodeConfig, SpringConfig, TorsionalSpringConfig,
)
from .physics import _ode_expr, _smooth_max_zero


# Dynamic torsion strength (the morph actuator).  The static double-well *figures* use
# k_theta≈0.1 (just enough to visibly tilt the well).  The FLIPPED hopper has high launch
# leverage (the torsion swings the body about the foot), so it needs only a modest value:
# ≈0.4 gives a clean ~0.1 m hop; ≈1.0 overshoots to ~1 m.  (The non-flipped apex-up geometry
# is ~10× less effective and needs ≈1.0 for the same height — see git history / status notes.)
DEFAULT_K_THETA = 0.4


def build_regen_jumper(d: float = 0.06, h: float = 0.06, ks_truss: float = 500.0,
                       bs_truss: float = 2.0, k_theta: float = DEFAULT_K_THETA,
                       b_theta: float = 0.0, mass: float = 0.05, dy_stop: float = 0.02, use_tors_springs: bool = False) -> RobotConfig:
    """FLIPPED snap_torsion for the regenerative HOPPER (the chosen mechanism).

    The CENTER node is the ground **foot** (contact, at the bottom, on the centreline) and
    the two OUTER nodes are the **body** that flies up.  The snap-through's 'down' motion
    is the foot pressing into the ground (a physical push-off latch) and the body's landing
    compresses the truss *above* the ground — so BOTH wells are accessible, unlike the
    apex-up characterization geometry whose down-well sits underground.

    Layout (rest):  body 0,1 at (±d, h)   |   foot 2 at (0, 0) on the ground.
    θ0 and L0 are overridden by the morph controls at runtime, so rest_theta is a placeholder.
    """
    nodes = [
        NodeConfig(x0=-d,  y0=h,   mass=mass, is_contact=False, lock_x=True),  # 0 body L
        NodeConfig(x0=d,   y0=h,   mass=mass, is_contact=False, lock_x=True),  # 1 body R
        NodeConfig(x0=0.0, y0=0.0, mass=mass, is_contact=True,  lock_x=True),  # 2 foot (ground)
    ]
    springs = [
        SpringConfig(node_i=0, node_k=2, ks=ks_truss, bs=bs_truss),
        SpringConfig(node_i=1, node_k=2, ks=ks_truss, bs=bs_truss),
    ]
    if use_tors_springs:
        tors = [
            TorsionalSpringConfig(vertex=0, ref=1, arm=2, k_theta=k_theta, b_theta=b_theta, rest_theta=0.0),
            TorsionalSpringConfig(vertex=1, ref=0, arm=2, k_theta=k_theta, b_theta=b_theta, rest_theta=0.0),
        ]
    else:
        tors = []
    #--------------ADDED dy_stop ------------------------------------------
    return RobotConfig(nodes=nodes, springs=springs, torsional_springs=tors, dy_stop_max=dy_stop)


def regen_template(k_theta: float = DEFAULT_K_THETA, d: float = 0.06,
                   h: float = 0.06, ks_truss: float = 500.0, **kw) -> RobotConfig:
    """Canonical template for the regenerative hopper dynamics/MPC (the flipped jumper)."""
    return build_regen_jumper(d=d, h=h, ks_truss=ks_truss, k_theta=k_theta, **kw)


# ---------------------------------------------------------------------------
# Topology of the snap_torsion core (derived, not hard-coded by index)
# ---------------------------------------------------------------------------

class MorphTopology:
    """Which nodes/springs the morph controls map onto, derived from a template config.

    feet         contact nodes (slaved to ±d)        apex   the lock_x non-contact node
    foot_signs   {node: −1 left / +1 right}          h_apex apex rest height (sets L0)
    truss_idxs   foot↔apex axial springs (L0 ← d)
    torsion_signs{torsion: −1 left / +1 right}       (θ0 = sign·α)
    """

    def __init__(self, template: RobotConfig, h_apex: float | None = None):
        eps = 1e-9
        outer = [i for i, nd in enumerate(template.nodes) if abs(nd.x0) > eps]
        if len(outer) != 2:
            raise ValueError(f"expected 2 outer (±d) nodes, found {len(outer)}")
        center = next(i for i, nd in enumerate(template.nodes) if abs(nd.x0) <= eps)
        # Roles are GEOMETRIC, not contact-based, so this works for both layouts:
        #   characterization  — outer pair = contact feet (bottom), center = apex (top)
        #   regen hopper      — outer pair = body (top),  center = foot/contact (bottom)
        self.outer = outer            # the morph-d-slaved nodes (x → ±d)
        self.center = center          # the truss/torsion hub on the centreline
        self.feet = outer             # back-compat alias (the ±d-slaved pair)
        self.apex = center            # back-compat alias (the hub)
        self.contact = next((i for i, nd in enumerate(template.nodes) if nd.is_contact), center)
        self.foot_signs = {i: (-1.0 if template.nodes[i].x0 < 0 else 1.0) for i in outer}
        self.truss_idxs = [j for j, sp in enumerate(template.springs)
                           if sp.node_i in outer or sp.node_k in outer]
        self.torsion_signs = {k: (-1.0 if template.nodes[t.vertex].x0 < 0 else 1.0)
                              for k, t in enumerate(template.torsional_springs)}
        self.h_apex = float(abs(template.nodes[center].y0 - template.nodes[outer[0]].y0)
                            if h_apex is None else h_apex)


# ---------------------------------------------------------------------------
# Morph RK4 step  F(x, alpha, d) -> x_next
# ---------------------------------------------------------------------------

def build_morph_rk4_step(
    template: RobotConfig,
    dt_physics: float = 0.0005,
    n_substeps: int = 10,
    *,
    h_apex: float | None = None,
    topo: MorphTopology | None = None,
    L0_fixed: float | None = None,
) -> ca.Function:
    """CasADi ``F(x, alpha, d) -> x_next`` for the snap_torsion core under morph control.

    The template carries the *physical* params (masses, ks, bs, k_theta, b_theta, g, kg,
    bg); only the geometry (feet x, truss L0, torsional θ0) is made symbolic in ``(α, d)``.
    ``dt_control = n_substeps · dt_physics`` (default 10 × 0.0005 = 0.005 s — short, for
    near-continuous morph control of the fast snap).
    """
    topo = topo or MorphTopology(template, h_apex)
    n = len(template.nodes)
    x = ca.MX.sym("x", 4 * n)
    alpha = ca.MX.sym("alpha")
    d = ca.MX.sym("d")
    u0 = ca.MX(0.0)                                   # morph-only: no force actuator

    # ADDED BY ME------------------------------------------------------------------
    if L0_fixed is None:
        L0 = ca.sqrt(d * d + topo.h_apex ** 2)           # truss relaxed at current separation
    else:
        L0 = L0_fixed
    # -----------------------------------------------------------------------------------
    L0_override = {j: L0 for j in topo.truss_idxs}
    theta0_override = {k: s * alpha for k, s in topo.torsion_signs.items()}

    def overrides(state_expr):
        # feet x slaved to ±d; feet y taken from the (current substep) state
        pos_override = {i: (s * d, state_expr[2 * i + 1])
                        for i, s in topo.foot_signs.items()}
        return dict(pos_override=pos_override,
                    L0_override=L0_override, theta0_override=theta0_override)

    def f(s):
        return _ode_expr(template, s, u0, **overrides(s))

    xk = x
    for _ in range(n_substeps):
        k1 = f(xk)
        k2 = f(xk + dt_physics / 2 * k1)
        k3 = f(xk + dt_physics / 2 * k2)
        k4 = f(xk + dt_physics * k3)
        xk = xk + dt_physics / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    return ca.Function("rk4_morph", [x, alpha, d], [xk],
                       ["x", "alpha", "d"], ["x_next"])


def build_morph_rk4_step_metered(
    template: RobotConfig,
    dt_physics: float = 0.0005,
    n_substeps: int = 60,
    *,
    n_meter: int = 12,
    h_apex: float | None = None,
    topo: MorphTopology | None = None,
    L0_fixed: float | None = None,
) -> ca.Function:
    """Metered morph step ``F(x, a_prev, d_prev, a_next, d_next) -> (x_next, dW_pos, dW_net)``.

    Unlike ``build_morph_rk4_step`` (which holds ``(α,d)`` constant for the whole control step
    and lets the *next* call's frozen-state finite difference approximate the motor work), this
    step **ramps** the morph linearly from ``(a_prev,d_prev)`` to ``(a_next,d_next)`` across the
    substeps and accumulates the morph work as a **fine path integral**:

        dW_k = E_el(x_k, α_k, d_k) − E_el(x_k, α_{k-1}, d_{k-1})     (control change at frozen state)

    summed over ``n_meter`` morph increments (each followed by the physics substeps under the new
    control).  This removes the half-step temporal slack of the coarse metering, so a **closed
    ``(α,d)`` loop at a (near-)static state nets ≈0** — i.e. post-landing parametric *pumping*
    earns no free stored energy.  ``dW_pos`` accumulates the **positive** part per increment
    (non-regenerative motor: energy spent is not recovered when the store relaxes); ``dW_net`` is
    the signed total.

    ``n_meter`` morph increments share the ``n_substeps`` physics substeps (≈ ``n_substeps/n_meter``
    each); the metering error is ``O(dt_c / n_meter)``.
    """
    topo = topo or MorphTopology(template, h_apex)
    n = len(template.nodes)
    x = ca.MX.sym("x", 4 * n)
    a_prev = ca.MX.sym("a_prev"); d_prev = ca.MX.sym("d_prev"); stop_prev = ca.MX.sym("stop_prev")
    a_next = ca.MX.sym("a_next"); d_next = ca.MX.sym("d_next"); stop_next = ca.MX.sym("stop_next")
    u0 = ca.MX(0.0)                                   # morph-only: no force actuator
    eps = 1e-4                                        # smooth-relu width (matches tasks._smooth_relu)
    # initial eps = 1e-3

    c_idx = 2 * topo.center + 1
    o_idx = [2 * i + 1 for i in topo.outer]
    k_stop = template.k_stop

    def E_stop(state, stop):
        rel = state[c_idx] - sum(state[i] for i in o_idx)/len(o_idx)
        pen = _smooth_max_zero((rel - stop) * k_stop) / k_stop     # same smoothing as the force, in metres
        return 0.5 * k_stop * pen * pen

    def E_at(state, alpha, d, stop):
        return morph_elastic_energy(template, topo, state, alpha, d, L0_fixed=L0_fixed) + E_stop(state, stop)

    def f(s, alpha, d, stop):                              # one ODE eval under control (alpha, d)
        # ADDED BY ME------------------------------------------------------------------
        if L0_fixed is None:
            L0 = ca.sqrt(d * d + topo.h_apex ** 2)           # truss relaxed at current separation
        else:
            L0 = L0_fixed
        # -----------------------------------------------------------------------------------
        L0_override = {j: L0 for j in topo.truss_idxs}
        theta0_override = {k: sg * alpha for k, sg in topo.torsion_signs.items()}
        pos_override = {i: (sg * d, s[2 * i + 1]) for i, sg in topo.foot_signs.items()}
        return _ode_expr(template, s, u0, pos_override=pos_override,
                         L0_override=L0_override, theta0_override=theta0_override,
                         dy_stop_override=stop)

    n_meter = max(1, min(n_substeps, n_meter))
    base, rem = divmod(n_substeps, n_meter)

    xk = x
    a_lo, d_lo, stop_lo = a_prev, d_prev, stop_prev
    Wpos = ca.MX(0.0)
    Wnet = ca.MX(0.0)
    for i in range(1, n_meter + 1):
        frac = i / n_meter
        a_hi = a_prev + (a_next - a_prev) * frac
        d_hi = d_prev + (d_next - d_prev) * frac
        stop_hi = stop_prev + (stop_next - stop_prev) * frac
        dW = E_at(xk, a_hi, d_hi, stop_hi) - E_at(xk, a_lo, d_lo, stop_lo)      # motor work at frozen state x_k
        Wnet = Wnet + dW
        # smooth-relu (non-regenerative), ZERO-SHIFTED: the bare hyperbola 0.5(dW+sqrt(dW²+eps²))
        # evaluates to eps/2 at dW=0, i.e. 0.5 mJ of PHANTOM positive work per increment — ~0.5·eps·
        # n_meter·N per trajectory (hundreds of mJ) even under constant control. Subtracting eps
        # makes W_pos exactly 0 at rest with identical gradients/smoothness (IPOPT-safe); the
        # residual is a ≤eps/2 underestimate only on actively-working increments.
        Wpos = Wpos + 0.5 * (dW + ca.sqrt(dW * dW + eps * eps) - eps)
        steps = base + (1 if i <= rem else 0)                # spread the physics substeps
        for _ in range(steps):
            k1 = f(xk, a_hi, d_hi, stop_hi)
            k2 = f(xk + dt_physics / 2 * k1, a_hi, d_hi, stop_hi)
            k3 = f(xk + dt_physics / 2 * k2, a_hi, d_hi, stop_hi)
            k4 = f(xk + dt_physics * k3, a_hi, d_hi, stop_hi)
            xk = xk + dt_physics / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        a_lo, d_lo, stop_lo = a_hi, d_hi, stop_hi

    return ca.Function("rk4_morph_metered",
                       [x, a_prev, d_prev, stop_prev, a_next, d_next, stop_next], [xk, Wpos, Wnet],
                       ["x", "a_prev", "d_prev", "stop_prev", "a_next", "d_next", "stop_next"],
                       ["x_next", "dW_pos", "dW_net"])


# ---------------------------------------------------------------------------
# Initial conditions (settable: feet y, d, apex y, velocities)
# ---------------------------------------------------------------------------

def make_morph_x0(
    template: RobotConfig,
    *,
    d: float,
    outer_y: float | None = None,
    center_y: float | None = None,
    outer_vy: float = 0.0,
    center_vy: float = 0.0,
    topo: MorphTopology | None = None,
) -> np.ndarray:
    """Flat state with settable initial conditions (layout-agnostic).

    Outer (±d-slaved) nodes at ``(±d, outer_y)`` with velocity ``outer_vy``; the centre node
    on the centreline at ``(0, center_y)`` with velocity ``center_vy``.  ``None`` defaults to
    the template's rest ``y0``.  For the regen hopper the centre is the foot and the outer
    pair is the body, so e.g. an airborne fall = both y raised and both vy < 0.
    """
    topo = topo or MorphTopology(template, None)
    n = len(template.nodes)
    s = np.zeros(4 * n, dtype=float)
    oy = template.nodes[topo.outer[0]].y0 if outer_y is None else outer_y
    cy = template.nodes[topo.center].y0 if center_y is None else center_y
    for i in topo.outer:
        s[2 * i] = topo.foot_signs[i] * d
        s[2 * i + 1] = oy
        s[2 * n + 2 * i + 1] = outer_vy
    s[2 * topo.center] = 0.0
    s[2 * topo.center + 1] = cy
    s[2 * n + 2 * topo.center + 1] = center_vy
    return s


# ---------------------------------------------------------------------------
# Symbolic elastic energy E_el(x, alpha, d) — for energy-aware MPC objectives
# and exact post-solve morph-work metering (= ΔE_el at frozen state).
# ---------------------------------------------------------------------------

def morph_elastic_energy(template: RobotConfig, topo: MorphTopology, x, alpha, d, L0_fixed: float | None = None,
):
    """Symbolic Σ axial ½ks(l−L0(d))² + Σ torsional ½k_θ(θ∓α)²  (feet slaved to ±d).

    Matches ``pogo.models.energy.total_elastic_energy`` at any fixed ``(α,d)``; works on
    both ``ca.MX`` (NLP) and numeric inputs.
    """
    def pos(i):
        if i in topo.foot_signs:
            return topo.foot_signs[i] * d, x[2 * i + 1]
        return x[2 * i], x[2 * i + 1]

    # ADDED BY ME------------------------------------------------------------------
    if L0_fixed is None:
        L0 = ca.sqrt(d * d + topo.h_apex ** 2)           # truss relaxed at current separation
    else:
        L0 = L0_fixed
    # -----------------------------------------------------------------------------------
    E = ca.MX(0.0)
    for j, sp in enumerate(template.springs):
        xi, yi = pos(sp.node_i)
        xk, yk = pos(sp.node_k)
        l = ca.sqrt((xk - xi) ** 2 + (yk - yi) ** 2 + 1e-12)
        L0j = L0 if j in topo.truss_idxs else sp.L0
        E = E + 0.5 * sp.ks * (l - L0j) ** 2
    for k, t in enumerate(template.torsional_springs):
        Vx, Vy = pos(t.vertex); Rx, Ry = pos(t.ref); Ax, Ay = pos(t.arm)
        bx, by = Rx - Vx, Ry - Vy
        ax, ay = Ax - Vx, Ay - Vy
        theta = ca.atan2(bx * ay - by * ax, bx * ax + by * ay)
        E = E + 0.5 * t.k_theta * (theta - topo.torsion_signs[k] * alpha) ** 2
    return E


def build_morph_energy_fn(template: RobotConfig, *, h_apex: float | None = None,
                          topo: MorphTopology | None = None,
                          L0_fixed: float | None = None) -> ca.Function:
    """CasADi ``E_el(x, alpha, d) -> scalar`` elastic energy for the morph model."""
    topo = topo or MorphTopology(template, h_apex)
    n = len(template.nodes)
    x = ca.MX.sym("x", 4 * n)
    alpha = ca.MX.sym("alpha")
    d = ca.MX.sym("d")
    return ca.Function("E_el", [x, alpha, d],
                       [morph_elastic_energy(template, topo, x, alpha, d, L0_fixed)],
                       ["x", "alpha", "d"], ["E_el"])


def stable_well_rel(template: RobotConfig, topo: MorphTopology, alpha: float, d: float,
                    which: str = "high", span: float = 0.13, n: int = 261, L0_fixed: float | None = None,) -> float:
    """Δy = y_foot − y_body at a stable well of E(Δy), selected by ENERGY.

    The body is held at its rest height and the foot swept, so Δy = the swept offset.
    ``which="high"`` → the higher-energy (shallow / metastable) well — the LOADED state that
    stores energy to release for a jump;  ``which="low"`` → the lower-energy (deep / relaxed)
    well.  Returns an actual local minimum (never the unstable flat point Δy=0); if monostable
    it returns the single well.
    """
    import numpy as _np
    E_fn = build_morph_energy_fn(template, topo=topo, L0_fixed=L0_fixed)
    h = topo.h_apex
    base = _np.zeros(4 * len(template.nodes))
    for i in topo.outer:
        base[2 * i] = topo.foot_signs[i] * d
        base[2 * i + 1] = h
    rel = _np.linspace(-span, span, n)
    E = _np.empty(n)
    for k, r in enumerate(rel):
        s = base.copy(); s[2 * topo.center + 1] = h + r
        E[k] = float(E_fn(s, alpha, d))
    mins = [k for k in range(1, n - 1) if E[k] <= E[k - 1] and E[k] <= E[k + 1]]
    if not mins:
        return float(rel[int(_np.argmin(E))])               # degenerate → global min
    pick = max if which == "high" else min                  # shallow/loaded vs deep/relaxed
    return float(rel[pick(mins, key=lambda k: E[k])])

