"""Sweeps the two knobs (alpha, d) and works out, per setting, how much energy the spring can
release when it snaps and whether it's even bistable. compute_grids() gives you the arrays;
heatmap.py just colours them in. Nothing here draws — kept it pure numbers on purpose.
"""

from __future__ import annotations

import numpy as np

from .dynamics import build_regen_jumper, build_morph_energy_fn, MorphTopology


def _wells(E):
    # local minima of E along the swept coordinate = the stable wells
    return [k for k in range(1, len(E) - 1) if E[k] <= E[k - 1] and E[k] <= E[k + 1]]


def landscape_metrics(E_fn, topo, alpha, d, rel_grid, screening, m_outer=0.0, g=9.81):
    """For one (alpha, d): (#stable wells, releasable energy [mJ], snap barrier [mJ]).

    dy = y_foot - y_body. Foot pinned on the ground, body swings to y=-dy, so gravity tilts the
    landscape (E += m_outer*g*y_body = -m_outer*g*dy). Pass m_outer=0 for the pure-elastic version.
    """
    base = np.zeros(4 * (max(max(topo.outer), topo.center) + 1))
    base[2 * topo.center + 1] = 0.0                      # foot on the ground
    for i in topo.outer:
        base[2 * i] = topo.foot_signs[i] * d            # body at +/- d
    E = np.empty(len(rel_grid))
    for k, rel in enumerate(rel_grid):
        s = base.copy()
        for i in topo.outer:
            s[2 * i + 1] = -rel
        E[k] = float(E_fn(s, alpha, d)) - m_outer * g * rel
    mins = _wells(E)
    if len(mins) < 2:
        return (1 if len(mins) == 1 else 0), np.nan, np.nan   # monostable -> nothing to release
    mins = sorted(mins, key=lambda k: E[k])
    lo, hi = mins[0], mins[1]                            # deepest, second-deepest
    a, b = sorted((lo, hi))
    barrier = float(E[a:b + 1].max())
    if screening:
        return E[hi], E[lo], barrier
    else:
        return 2, (E[hi] - E[lo]) * 1e3, (barrier - E[hi]) * 1e3


def compute_grids(distances, angles, ks, k_theta, h=0.06, span=0.13, nrel=261, gravity=True):
    """Sweep 2d (distances [m]) x alpha (angles [deg]) -> dict of (n_angles, n_dist) arrays:
    release [mJ], n_stable, trigger [mJ]."""
    tmpl = build_regen_jumper(d=0.06, h=h, ks_truss=ks, k_theta=k_theta)
    topo = MorphTopology(tmpl)
    E_fn = build_morph_energy_fn(tmpl, topo=topo)
    m_outer = sum(tmpl.nodes[i].mass for i in topo.outer) if gravity else 0.0
    rel_grid = np.linspace(-span, span, nrel)
    nA, nD = len(angles), len(distances)
    rel = np.full((nA, nD), np.nan)
    nst = np.zeros((nA, nD))
    trig = np.full((nA, nD), np.nan)
    for ia, alpha in enumerate(angles):
        for idx, dist in enumerate(distances):
            ns, r, t = landscape_metrics(E_fn, topo, np.radians(alpha), dist / 2.0,
                                         rel_grid, m_outer=m_outer)
            nst[ia, idx] = ns; rel[ia, idx] = r; trig[ia, idx] = t
    return {"release": rel, "n_stable": nst, "trigger": trig}
