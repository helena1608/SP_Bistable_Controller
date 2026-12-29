"""The objectives the MPC can minimise for a hop. Pick one by name from task_hop(reward=...).

All are f(ctx) -> casadi expr. The context ctx comes from mpc.py and gives you the useful
quantities already split at the CoM apex:
  W_launch     motor work BEFORE the apex   (cost of jumping to h)
  W_capture    motor work AFTER  the apex   (cost of catching the fall)
  capture_free (E_el_final - E_el_apex) - W_capture   (energy stored from the fall FOR FREE)
  KE_final, Mgh, alpha, d, ...

The honest bit: pumping the spring after landing raises E_el_final and W_capture by the same
amount, so capture_free doesn't move -> post-landing pumping earns nothing, in every reward here.
"""

from __future__ import annotations

import casadi as ca


def _gauss(c):
    return ca.exp(-((c.com_smoothmax - c.target) ** 2) / (2 * c.sigma ** 2))


def _effort(c):
    # keep the controls smooth (don't jitter alpha/d around)
    return c.R_eff * (ca.sumsqr(ca.diff(c.alpha)) + ca.sumsqr(ca.diff(c.d)))


def hop_minwork(c):
    """Cheapest hop: least total motor work to reach h and settle."""
    return c.R_launch * (c.W_launch + c.W_capture) + c.R_kin * c.KE_final + _effort(c)


def hop_cot(c):
    """Cost-of-transport flavour: motor energy in per unit weight-height, minus a free-capture credit."""
    return (c.Q2 * (c.W_launch + c.W_capture) / c.Mgh
            - c.Q_cap * c.capture_free / c.Mgh + c.R_kin * c.KE_final + _effort(c))


def hop_efficiency(c):
    """Maximise capture efficiency (free stored energy as a fraction of the landing energy ~Mgh)."""
    return (-c.Q2 * c.capture_free / c.Mgh + c.R_launch * c.W_launch
            + c.R_post * c.W_capture + c.R_kin * c.KE_final + _effort(c))


def hop_work_loss(c):
    """Motor work and leftover KE as separate terms, minus a free-capture credit."""
    return (c.R_work * (c.W_launch + c.W_capture) + c.R_kin * c.KE_final
            - c.Q_cap * c.capture_free + _effort(c))


def hop_recycle(c):
    """The one I use most: reach h cheaply, then store the most free fall-energy for the least
    capture work, and settle. R_post makes spending capture morph energy strictly costly, so the
    optimizer stops itself from pointlessly pumping the spring after landing."""
    return (c.R_launch * c.W_launch - c.Q_cap * c.capture_free
            + c.R_post * c.W_capture + c.R_kin * c.KE_final + _effort(c))


HOP_REWARDS = {
    "minwork": hop_minwork, "cot": hop_cot, "efficiency": hop_efficiency,
    "work_loss": hop_work_loss, "recycle": hop_recycle,
}
