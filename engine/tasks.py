"""What we ask the optimizer to do. A TaskSpec bundles: where to start (make_x0), how many
control steps (N), the target height, the objective (from rewards.py), any hard constraints, and
a warm-start guess. There's really one task that matters here — task_hop, a single jump-and-catch
cycle. (The repo has jump / restore / jump+restore variants too; left them out to keep this small.)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import casadi as ca

from .dynamics import make_morph_x0, stable_well_rel
from .rewards import HOP_REWARDS


@dataclass
class TaskSpec:
    name: str
    N: int                       # horizon (number of control steps)
    target_h: float              # apex target [m] (0 if not used)
    make_x0: Callable            # (template, topo) -> flat initial state
    objective: Callable          # (ctx) -> casadi scalar to minimise
    cut_at_apex: bool = False     # chop the returned trajectory at the CoM peak
    alpha0_deg: float = 60.0      # initial-guess / IC rest angle
    d0: float = 0.06              # initial-guess / IC half-separation [m]
    dy: float | None = None
    guess: Callable | None = None         # (cfg, N) -> w0  warm start
    constraints: Callable | None = None   # (ctx) -> [(expr, lo, hi), ...]  hard constraints


def _smooth_relu(z, eps=1e-3):
    return 0.5 * (z + ca.sqrt(z * z + eps * eps))


def _flip_guess(a_hi_deg, a_lo_deg, d0, frac_hold=0.12):
    """Warm start: hold alpha for a bit (load), then flip it to fire the snap."""
    def g(cfg, N):
        t_sw = max(2, int(frac_hold * N))
        a = np.where(np.arange(N) < t_sw, math.radians(a_hi_deg), math.radians(a_lo_deg))
        return np.concatenate([a, np.full(N, d0)])
    return g


def task_hop(target_h: float = 0.20, N: int = 40, alpha0_deg: float = 25.0, d0: float = 0.03,
             reward: str = "minwork", periodic_hard: bool = False,
             eps_periodic: float = 2e-3) -> TaskSpec:
    """One closed jump-and-catch cycle. Start loaded in the high (shallow) well; the optimizer must
    reach apex target_h (a HARD constraint) and can optionally be asked to return toward the loaded
    start (periodicity). Objective is a pure-energy reward from rewards.py — the snap timing is left
    for the NLP to find."""
    def make_x0(template, topo):
        rel = stable_well_rel(template, topo, math.radians(alpha0_deg), d0, which="high")
        return make_morph_x0(template, d=d0, center_y=0.0, outer_y=-rel, topo=topo)

    def constraints(c):
        cons = [(c.com_smoothmax - c.target, 0.0, 0.05)]               # apex in [target, target+5cm]
        if periodic_hard:
            cons.append((ca.sumsqr(c.x_final - c.x0), 0.0, eps_periodic))   # come back to the start
        return cons

    return TaskSpec("hop", N, target_h, make_x0, HOP_REWARDS[reward],
                    alpha0_deg=alpha0_deg, d0=d0,
                    guess=_flip_guess(alpha0_deg, alpha0_deg + 25.0, d0),
                    constraints=constraints)
