"""The data classes that describe a jumper: its nodes (point masses), axial springs and torsional
springs, plus the ground/gravity params. RobotConfig.__post_init__ derives the rest lengths/angles
and checks the one invariant we rely on (at most one actuator). You build these programmatically in
dynamics.py — no YAML in this cut-down copy.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def signed_angle(p_ref, p_vertex, p_arm) -> float:
    """Signed angle [rad] from the reference segment (vertex→ref) to the arm
    segment (vertex→arm), via atan2(cross, dot).  Matches springable's angular
    convention (ducarme/springable).  Inputs are (x, y) pairs."""
    bx, by = p_ref[0] - p_vertex[0], p_ref[1] - p_vertex[1]
    ax, ay = p_arm[0] - p_vertex[0], p_arm[1] - p_vertex[1]
    return float(np.arctan2(bx * ay - by * ax, bx * ax + by * ay))


@dataclass
class NodeConfig:
    x0: float
    y0: float
    mass: float
    is_contact: bool = False
    is_fixed: bool = False
    # --- DOF constraints (defaults leave the node unconstrained → 2-node jumper unchanged) ---
    lock_x: bool = False
    """Freeze the node's x-DOF — it can only move in y.  (x-velocity must be 0 at reset.)"""
    y_group: int = -1
    """Shared vertical-DOF id.  Nodes with the same y_group (>=0) move together in y:
    their y-forces are summed and divided by their combined mass so they share one
    acceleration (a rigid y-link).  -1 = independent.  Members may start at DIFFERENT
    y0 — the offset is preserved exactly (shared a_y + equal reset velocity), so a
    raised body node can ride rigidly above an outer foot pair."""
    # --- External (node) actuator — alternative to an actuated spring ---
    is_actuated: bool = False
    """If True, the control force u is applied directly to this node (external actuator)."""
    F_max: float = 0.0
    """Actuator force budget (N) when is_actuated — u is clamped to [-F_max, F_max]."""
    actuator_axis: str = "y"
    """Axis of the external actuator force ('x' or 'y')."""


@dataclass
class SpringConfig:
    node_i: int
    node_k: int
    ks: float
    bs: float
    is_actuated: bool = False
    F_max: float = 0.0
    L0: float = field(init=False, default=0.0)  # derived in RobotConfig.__post_init__


@dataclass
class TorsionalSpringConfig:
    """Three-node angular (rotational) spring — springable convention.

    Resists rotation of the *arm* segment (vertex→arm) away from its rest angle,
    measured from the *reference* segment (vertex→ref).  Energy is
    ½·k_theta·(θ−θ0)² with θ = signed_angle(ref, vertex, arm).  For the torsional
    snap-through the vertex is an outer node, ref the other outer node (the inward
    baseline), and arm the centre node — giving mirrored rest angles by symmetry.
    """
    vertex: int           # rotation centre (the outer node)
    ref:    int           # reference-segment endpoint (other outer node)
    arm:    int           # arm-segment endpoint (centre node)
    k_theta: float        # angular stiffness [N·m/rad]
    b_theta: float = 0.0  # angular damping [N·m·s/rad] (used by the dynamics later)
    is_actuated: bool = False
    F_max: float = 0.0    # torque budget [N·m] when actuated
    rest_theta: float | None = None   # explicit rest angle [rad]; None → derive from geometry
    theta0: float = field(init=False, default=float("nan"))  # resolved rest angle


@dataclass
class RobotConfig:
    nodes: list[NodeConfig]
    springs: list[SpringConfig]
    torsional_springs: list[TorsionalSpringConfig] = field(default_factory=list)
    g: float = 9.81
    kg: float = 8000.0
    bg: float = 10.0
    #--------------------------------- ADD FOR THE STOP OF dy --------------------------------------
    k_stop: float = 8000.0
    b_stop: float = 10.0
    dy_stop_max: float = 0.02


    def __post_init__(self) -> None:
        # Order matters: check indices/self-loops before deriving L0, masses/actuated after.
        self._validate_structure()
        self._derive_rest_lengths()
        self._derive_torsion_rest_angles()
        self._validate_physics()

    def _validate_structure(self) -> None:
        n = len(self.nodes)
        for j, spring in enumerate(self.springs):
            if not (0 <= spring.node_i < n):
                raise ValueError(
                    f"Spring {j}: node_i={spring.node_i} out of range [0, {n - 1}]"
                )
            if not (0 <= spring.node_k < n):
                raise ValueError(
                    f"Spring {j}: node_k={spring.node_k} out of range [0, {n - 1}]"
                )
            if spring.node_i == spring.node_k:
                raise ValueError(f"Spring {j} connects node {spring.node_i} to itself")

        for j, t in enumerate(self.torsional_springs):
            for name, idx in (("vertex", t.vertex), ("ref", t.ref), ("arm", t.arm)):
                if not (0 <= idx < n):
                    raise ValueError(
                        f"Torsional spring {j}: {name}={idx} out of range [0, {n - 1}]"
                    )
            if len({t.vertex, t.ref, t.arm}) != 3:
                raise ValueError(
                    f"Torsional spring {j} needs three distinct nodes "
                    f"(vertex={t.vertex}, ref={t.ref}, arm={t.arm})"
                )

    def _derive_rest_lengths(self) -> None:
        for spring in self.springs:
            r_i = np.array([self.nodes[spring.node_i].x0, self.nodes[spring.node_i].y0])
            r_k = np.array([self.nodes[spring.node_k].x0, self.nodes[spring.node_k].y0])
            spring.L0 = float(np.linalg.norm(r_k - r_i))
            if spring.L0 < 1e-6:
                raise ValueError(
                    f"Spring ({spring.node_i}→{spring.node_k}) has zero rest length — "
                    "nodes are at the same position"
                )

    def _derive_torsion_rest_angles(self) -> None:
        for t in self.torsional_springs:
            if t.rest_theta is not None:          # explicit override (e.g. rest pointing down)
                t.theta0 = float(t.rest_theta)
                continue
            pv = (self.nodes[t.vertex].x0, self.nodes[t.vertex].y0)
            pr = (self.nodes[t.ref].x0,    self.nodes[t.ref].y0)
            pa = (self.nodes[t.arm].x0,    self.nodes[t.arm].y0)
            t.theta0 = signed_angle(pr, pv, pa)

    def _validate_physics(self) -> None:
        for i, node in enumerate(self.nodes):
            if not node.is_fixed and node.mass <= 0:
                raise ValueError(f"Node {i} has non-positive mass {node.mass}")

        # Exactly one actuator total — either a single actuated spring (linear jumper)
        # or a single externally-actuated node (snap-through driver).
        spring_act = sum(1 for s in self.springs if s.is_actuated)
        node_act = sum(1 for nd in self.nodes if nd.is_actuated)
        torsion_act = sum(1 for t in self.torsional_springs if t.is_actuated)
        # At most one actuator for now. A PASSIVE structure (zero actuators) is
        # valid — e.g. the torsional snap-through CORE used for quasi-static
        # double-well characterization (the apex node is prescribed kinematically).
        # Driven jumpers (linear, snap) still carry exactly one.
        # TODO: relax the upper bound to >1 when the outer-node distance (or a
        # torsional spring) becomes a second actuated DOF (planned).
        n_act = spring_act + node_act + torsion_act
        if n_act > 1:
            raise ValueError(
                "At most one actuator allowed for now; found "
                f"{spring_act} spring(s), {node_act} node(s), "
                f"{torsion_act} torsional spring(s). Multi-actuator support "
                "(planned for the actuated outer-distance DOF) is not enabled yet."
            )

        # An externally-actuated node needs a valid axis and a positive force budget.
        for i, node in enumerate(self.nodes):
            if node.is_actuated:
                if node.actuator_axis not in ("x", "y"):
                    raise ValueError(
                        f"Node {i}: actuator_axis must be 'x' or 'y', got {node.actuator_axis!r}"
                    )
                if node.F_max <= 0:
                    raise ValueError(f"Node {i} is actuated but has non-positive F_max {node.F_max}")

        # Shared-y groups move via a SHARED ACCELERATION (member y-forces summed ÷
        # combined mass), so members MAY start at different y0: each integrates the
        # same a_y from the same (zero) reset velocity, so the initial vertical offset
        # is preserved exactly.  This is what lets a raised body node ride rigidly above
        # an outer foot pair (snap-through internal drive) — no y0-equality check needed.
