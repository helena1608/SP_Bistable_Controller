"""The trajectory optimizer. Decision variables are the control sequence (d_k, stop_k); it rolls
the physics forward symbolically and hands the whole thing to IPOPT to minimise whatever objective
the task hands it, subject to box + slew-rate limits on the controls (that slew limit is the
"how fast can the motor morph" knob — the LaMSA slow-load/fast-release idea).

Use it as: make_morph_mpc(template, task, cfg).solve() -> MorphTraj (the state/control trajectory
plus an energy ledger: apex height, motor work in, captured elastic energy, etc).

There's a single-shooting version (MorphMpc) and a multiple-shooting one (MorphColloc); pick via
cfg.transcription. Single shooting is the simple default. Heads up: a cold solve can land in a
rubbish local min, so in practice you warm-start it / try a few guesses (see optimize_trajectory.py).
"""

from __future__ import annotations

import math
import time
import types
from dataclasses import dataclass, field

import numpy as np
import casadi as ca

from .config import RobotConfig
from .dynamics import (
    build_morph_rk4_step, build_morph_rk4_step_metered, build_morph_energy_fn,
    MorphTopology,
)
from .tasks import TaskSpec, _smooth_relu


@dataclass
class MorphMpcConfig:
    # discretisation -------------------------------------------------------
    dt_physics: float = 0.0005
    n_substeps: int = 60                 # dt_c = 0.03 s (fine 0.5 ms physics; coarse morph control)
    # morph bounds ---------------------------------------------------------
    alpha_min_deg: float = 0.0
    alpha_max_deg: float = 90.0
    d_min: float = 0.02                  # half-separation  (2d = 4 cm)
    d_max: float = 0.10                  # half-separation  (2d = 20 cm)
    stop_min: float = 0.005
    stop_max: float = 0.02
    alpha_rate_max_deg: float = 600.0    # deg/s  slew (physical motor speed; anti-jitter; LaMSA knob)
    #d_rate_max: float = 0.4              # m/s    slew limit
    d_rate_max: float = 0.2
    stop_rate_max: float = 0.6
    # objective weights ----------------------------------------------------
    sigma: float = 0.02                  # apex Gaussian width [m]
    beta: float = 300.0                  # smooth-max sharpness [1/m]  (also the apex-softmax sharpness)
    Q: float = 500.0                     # apex-reach weight
    Q2: float = 200.0                    # captured-elastic-energy weight
    Q_cap: float = 200.0                 # NET-capture weight (free fall-energy stored; honest reward)
    R_launch: float = 120.0              # launch-phase morph-work penalty — reach h cheaply
    R_post: float = 50.0                 # capture-phase morph-work penalty — capture with the LEAST morph
                                         # energy (cleans up reward-neutral post-landing morphing)
    R_eff: float = 12.0                  # morph-smoothness (Δα²+Δd²) weight — kill jitter, initially 12
    R_work: float = 10.0                 # morph-work (energy-use) penalty — do it cheaply
    R_kin: float = 50.0                  # leftover-KE penalty weight (restore)
    R_foot: float = 200.0                # foot-at-ground (settle on the ground) weight
    R_state: float = 150.0               # closed-cycle (return to the loaded start) weight — latch the store
    # phase split (launch vs capture) -------------------------------------
    n_meter: int = 12                    # morph-ramp increments per control step (exact work metering)
    apex_gate_sharpness: float = 2.0     # sigmoid sharpness [1/step] of the at-apex launch/capture split
    # transcription --------------------------------------------------------
    transcription: str = "single"        # "single" (shooting) | "multiple" (collocation, MorphColloc)
    exact_hessian: bool = False          # exact sparse Hessian (multiple-shooting needs it; L-BFGS oscillates)
    mu_strategy: str = "monotone"        # IPOPT barrier update: "monotone" | "adaptive"
    linear_solver: str = "mumps"         # "mumps" (default) | "ma57" (if HSL linked; falls back to mumps)
    # solver ---------------------------------------------------------------
    ipopt_max_iter: int = 250
    ipopt_tol: float = 1e-4
    ipopt_print: int = 0
    lbfgs_memory: int = 30
    ipopt_log: str = ""
    ipopt_max_cpu_time: float = 0.0
    ipopt_extra: dict = field(default_factory=dict)

    @property
    def dt_c(self) -> float:
        return self.dt_physics * self.n_substeps


@dataclass
class MorphTraj:
    success: bool
    status: str
    task: str
    target_h: float
    alpha: np.ndarray            # (N,) rad
    d: np.ndarray                # (N,) m (half-separation)
    stop: np.ndarray             # (N,) m (end stop)
    x_traj: np.ndarray           # (N+1, 4n)
    com: np.ndarray              # (N+1,) CoM height
    E_el: np.ndarray             # (N+1,) elastic energy with the step's control
    KE: np.ndarray               # (N+1,)
    W_morph: np.ndarray          # (N-1,) per-step morph work (ΔE_el at frozen state)
    apex_h: float                # max CoM height
    W_in: float                  # Σ max(0, W_morph)  — energy the motors put in
    W_net: float                 # Σ W_morph          — net morph work
    eta_rec: float               # captured elastic / initial KE (restore tasks)
    solve_time_s: float
    objective: float = float("nan")
    # phase split (launch = before CoM apex, capture = after) ----------------
    W_launch: float = float("nan")    # Σ positive morph work BEFORE apex (the jump cost)
    W_capture: float = float("nan")   # Σ positive morph work AFTER apex (the capture/pump cost)
    E_el_apex: float = float("nan")   # elastic store at the apex (≈0 — spring relaxed at the top)
    capture_free: float = float("nan")  # (E_el_final − E_el_apex) − W_capture  (free fall-energy stored)
    k_apex: int = -1                  # apex step index


class MorphMpc:
    def __init__(self, template: RobotConfig, task: TaskSpec,
                 cfg: MorphMpcConfig | None = None,
                 h_apex: float | None = None,
                 L0_fixed: float | None = None,) -> None:
        self.template = template
        self.task = task
        self.cfg = cfg or MorphMpcConfig()
        self.topo = MorphTopology(template, h_apex)
        self.n = len(template.nodes)
        self.sdim = 4 * self.n
        self._F = build_morph_rk4_step(template, self.cfg.dt_physics,
                                       self.cfg.n_substeps, topo=self.topo,
                                       L0_fixed=L0_fixed)
        self._Fm = build_morph_rk4_step_metered(template, self.cfg.dt_physics,
                                                self.cfg.n_substeps,
                                                n_meter=self.cfg.n_meter, topo=self.topo,
                                                L0_fixed=L0_fixed)
        self._E = build_morph_energy_fn(template, topo=self.topo, L0_fixed=L0_fixed)
        self._masses = np.array([nd.mass for nd in template.nodes])
        self._M = float(self._masses.sum())
        self._nlp = self._build_nlp()

    # ------------------------------------------------------------------
    def _com(self, x):
        """Symbolic / numeric CoM height from a state."""
        return sum(self._masses[i] * x[2 * i + 1] for i in range(self.n)) / self._M

    def _ke(self, x):
        nN = self.n
        return sum(0.5 * self._masses[i] *
                   (x[2 * nN + 2 * i] ** 2 + x[2 * nN + 2 * i + 1] ** 2)
                   for i in range(self.n))

    def _grav(self, x):
        g = self.template.g
        return sum(self._masses[i] * g * x[2 * i + 1] for i in range(self.n))

    def _build_ctx(self, target, alpha, d, com_list, Eel_list, wpos_steps,
                   work_pos, work_net, x_first, x_last, stop):
        """Assemble the objective context (apex split ,+ capture_free) from the rollout pieces.

        Shared by single-shooting (``MorphMpc``) and multiple-shooting (``MorphColloc``) so the
        launch/capture phase split and the honesty invariant are computed identically — the only
        difference is whether ``com_list``/``Eel_list``/``x_last`` come from a forward shot or from
        decision-variable knot states.
        """
        c = self.cfg
        N = self.task.N
        com_vec = ca.vertcat(*com_list)
        com_smoothmax = target + ca.log(ca.sum1(ca.exp(c.beta * (com_vec - target))) + 1e-100) / c.beta

        # launch / capture split at the CoM apex (differentiable soft-argmax over the knot CoMs)
        sm = ca.exp(c.beta * (com_vec - com_smoothmax))          # (N+1,)  ≈1 at apex, →0 elsewhere
        sm = sm / (ca.sum1(sm) + 1e-12)
        idx = ca.DM(list(range(N + 1)))
        k_apex = ca.sum1(idx * sm)
        E_el_apex = ca.sum1(ca.vertcat(*Eel_list) * sm)
        W_launch = ca.MX(0.0)
        W_capture = ca.MX(0.0)
        for k in range(N):                                       # work of step k arrives at index k+1
            g = 0.5 * (1.0 + ca.tanh(c.apex_gate_sharpness * ((k + 1) - k_apex)))   # ≈1 after apex
            W_capture = W_capture + g * wpos_steps[k]
            W_launch = W_launch + (1.0 - g) * wpos_steps[k]
        # free energy stored from the FALL = post-apex elastic gain minus post-apex motor work.
        # Pumping the store after landing raises E_el_final and W_capture equally → nets ZERO here.
        capture_free = (Eel_list[-1] - E_el_apex) - W_capture
        Mgh = self._M * self.template.g * target                 # constant scale for CoT/efficiency

        # ADDED BY ME
        morph_work_steps=ca.vertcat(*wpos_steps)

        return types.SimpleNamespace(
            alpha=alpha, d=d, target=target, sigma=c.sigma,
            Q=c.Q, Q2=c.Q2, Q_cap=c.Q_cap, R_eff=c.R_eff, R_work=c.R_work,
            R_launch=c.R_launch, R_post=c.R_post, R_kin=c.R_kin,
            R_foot=c.R_foot, R_state=c.R_state,
            com=com_list, com_smoothmax=com_smoothmax, com_final=com_list[-1],
            E_el=Eel_list, E_el_initial=Eel_list[0], E_el_final=Eel_list[-1],
            E_el_apex=E_el_apex, KE_final=self._ke(x_last),
            foot_final=x_last[2 * self.topo.center + 1],
            morph_work_pos=work_pos, morph_work_net=work_net,
            W_launch=W_launch, W_capture=W_capture, capture_free=capture_free, Mgh=Mgh,
            x0=x_first, x_final=x_last, morph_work_steps=morph_work_steps, stop=stop,
        )

    def _ipopt_opts(self) -> dict:
        c = self.cfg
        opts = {
            "ipopt.max_iter": c.ipopt_max_iter,
            "ipopt.tol": c.ipopt_tol,
            "ipopt.acceptable_tol": 0.01,
            "ipopt.acceptable_iter": 5,
            "ipopt.print_level": c.ipopt_print,
            "ipopt.nlp_scaling_method": "gradient-based",
            "print_time": 0,
            "ipopt.sb": "yes",
        }
        if c.exact_hessian:
            opts["ipopt.hessian_approximation"] = "exact"
        else:
            opts["ipopt.hessian_approximation"] = "limited-memory"
            opts["ipopt.limited_memory_max_history"] = c.lbfgs_memory
        if c.mu_strategy and c.mu_strategy != "monotone":
            opts["ipopt.mu_strategy"] = c.mu_strategy
        if c.linear_solver and c.linear_solver != "mumps":
            opts["ipopt.linear_solver"] = c.linear_solver

        # in _ipopt_opts, before `return opts`
        if c.ipopt_log:
            opts["ipopt.output_file"] = c.ipopt_log
            opts["ipopt.file_print_level"] = 5

        if c.ipopt_max_cpu_time > 0:
            opts["ipopt.max_cpu_time"] = c.ipopt_max_cpu_time
            
        opts.update(c.ipopt_extra)

        return opts

    def _build_nlp(self) -> ca.Function:
        N = self.task.N
        W = ca.MX.sym("W", 3 * N)                 # [alpha_0..alpha_{N-1}, d_0..d_{N-1}, stop_0..stop_{N-1}]
        alpha = W[:N]
        d = W[N:2*N]
        stop = W[2*N:]
        p = ca.MX.sym("p", self.sdim + 1)         # [x0, target_h]
        x0 = p[:self.sdim]
        target = p[self.sdim]

        xk = x0
        com_list = [self._com(xk)]
        Eel_list = [self._E(xk, alpha[0], d[0])]
        work_pos = ca.MX(0.0)
        work_net = ca.MX(0.0)
        wpos_steps = []                            # per-step positive morph work (for the phase split)
        a_prev, d_prev, stop_prev = alpha[0], d[0], stop[0]            # k=0 ramps from itself → no spurious launch work
        for k in range(N):
            ak, dk, sk = alpha[k], d[k], stop[k]
            xk, dWp, dWn = self._Fm(xk, a_prev, d_prev, stop_prev, ak, dk, sk)   # metered: exact path-integral work
            work_pos = work_pos + dWp
            work_net = work_net + dWn
            wpos_steps.append(dWp)
            com_list.append(self._com(xk))
            Eel_list.append(self._E(xk, ak, dk))
            a_prev, d_prev, stop_prev = ak, dk, sk

        ctx = self._build_ctx(target, alpha, d, com_list, Eel_list, wpos_steps,
                              work_pos, work_net, x0, xk, stop)
        obj = self.task.objective(ctx)

        # constraints: slew |Δα|,|Δd| limits + optional task constraints (apex≥h, periodicity≤ε)
        g_list = [ca.diff(alpha), ca.diff(d), ca.diff(stop)]
        self._task_g = []                               # (lo, hi) per scalar task constraint
        if getattr(self.task, "constraints", None):
            for expr, lo, hi in self.task.constraints(ctx):
                g_list.append(ca.reshape(expr, 1, 1))
                self._task_g.append((lo, hi))
        g = ca.vertcat(*g_list)
        nlp = {"x": W, "f": obj, "p": p, "g": g}
        return ca.nlpsol("morph_mpc", "ipopt", nlp, self._ipopt_opts())

    # ------------------------------------------------------------------
    def _guess(self) -> np.ndarray:
        """Initial guess: rest angle ramps high→low (load then release); d constant."""
        N = self.task.N
        a0 = math.radians(self.task.alpha0_deg)
        alpha = np.linspace(a0, a0 * 0.3, N)       # lower the barrier over the horizon
        d = np.full(N, self.task.d0)
        dy_start = self.task.dy if self.task.dy is not None else float(self.template.dy_stop_max)
        stop = np.full(N, dy_start)  
        return np.concatenate([alpha, d, stop])

    def solve(self, x0: np.ndarray | None = None,
              w0: np.ndarray | None = None) -> MorphTraj:
        c, N = self.cfg, self.task.N
        if x0 is None:
            x0 = self.task.make_x0(self.template, self.topo)
        x0 = np.asarray(x0, dtype=float)
        if w0 is None:
            w0 = self.task.guess(c, N) if self.task.guess else self._guess()
        w0 = np.asarray(w0, dtype=float)

        a_lo, a_hi = math.radians(c.alpha_min_deg), math.radians(c.alpha_max_deg)
        lbx = np.concatenate([np.full(N, a_lo), np.full(N, c.d_min), np.full(N, c.stop_min)])
        ubx = np.concatenate([np.full(N, a_hi), np.full(N, c.d_max), np.full(N, c.stop_max)])
        da = math.radians(c.alpha_rate_max_deg) * c.dt_c
        dd = c.d_rate_max * c.dt_c
        ds = c.stop_rate_max * c.dt_c
        lbg = np.concatenate([np.full(N - 1, -da), np.full(N - 1, -dd), np.full(N-1, -ds),
                              [lo for lo, _ in self._task_g]])
        ubg = np.concatenate([np.full(N - 1, da), np.full(N - 1, dd), np.full(N-1,  ds),
                              [hi for _, hi in self._task_g]])
        p_val = np.concatenate([x0, [self.task.target_h]])

        t0 = time.perf_counter()
        sol = self._nlp(x0=w0, p=p_val, lbx=lbx, ubx=ubx, lbg=lbg, ubg=ubg)
        solve_time = time.perf_counter() - t0
        stats = self._nlp.stats()
        success = stats["return_status"] in ("Solve_Succeeded", "Solved_To_Acceptable_Level")

        Wsol = np.array(sol["x"]).flatten()
        alpha, d, stop = Wsol[:N], Wsol[N:2*N], Wsol[2*N:]
        return self._assemble(x0, alpha, d, success, stats["return_status"],
                              float(sol["f"]), solve_time, stop)

    # ------------------------------------------------------------------
    def _assemble(self, x0, alpha, d, success, status, objective, solve_time, stop=None) -> MorphTraj:
        N = self.task.N
        if stop is None:
            stop = np.full(N, float(self.template.dy_stop_max))
        stop = np.asarray(stop, dtype=float)

        x_traj = np.empty((N + 1, self.sdim))
        x_traj[0] = x0
        Wp_steps = np.empty(N)                 # per-step positive metered morph work
        Wn_steps = np.empty(N)                 # per-step net metered morph work
        xk = x0.copy()
        a_prev, d_prev, stop_prev = float(alpha[0]), float(d[0]), float(stop[0])
        for k in range(N):
            xn, dWp, dWn = self._Fm(xk, a_prev, d_prev, stop_prev, float(alpha[k]), float(d[k]), float(stop[k]))
            xk = np.array(xn).flatten()
            x_traj[k + 1] = xk
            Wp_steps[k], Wn_steps[k] = float(dWp), float(dWn)
            a_prev, d_prev, stop_prev = float(alpha[k]), float(d[k]), float(stop[k])

        com = np.array([float(self._com(x_traj[k])) for k in range(N + 1)])
        E_el = np.array([float(self._E(x_traj[k], float(alpha[min(k, N - 1)]),
                                       float(d[min(k, N - 1)]))) for k in range(N + 1)])
        KE = np.array([float(self._ke(x_traj[k])) for k in range(N + 1)])
        W_morph = Wn_steps                     # net per step (len N); the movie clips to positive
        apex_h = float(com.max())
        W_in = float(np.sum(Wp_steps))         # total positive morph work (matches the NLP work_pos)
        W_net = float(np.sum(Wn_steps))

        # launch / capture split at the CoM apex (step k's work arrives at state index k+1)
        kpk = int(np.argmax(com))
        post = np.arange(1, N + 1) > kpk
        W_launch = float(np.sum(Wp_steps[~post]))
        W_capture = float(np.sum(Wp_steps[post]))
        E_el_apex = float(E_el[kpk])
        capture_free = (float(E_el[-1]) - E_el_apex) - W_capture

        # Capture fraction: of the mechanical energy that LEFT the kinetic + gravitational
        # pools (plus any net morph work injected), what fraction ended up STORED as elastic?
        # ≤1 ideally (remainder dissipated by damping/contact). Defined for restore-type tasks
        # where energy flows INTO the store; NaN if no net energy was released.
        d_ke = float(KE[0] - KE[-1])
        d_pe = float(self._grav(x_traj[0]) - self._grav(x_traj[-1]))
        avail = d_ke + d_pe + max(W_net, 0.0)
        eta_rec = float((E_el[-1] - E_el[0]) / avail) if avail > 1e-9 else float("nan")

        traj = MorphTraj(
            success=success, status=status, task=self.task.name, target_h=self.task.target_h,
            alpha=alpha, d=d, stop=stop, x_traj=x_traj, com=com, E_el=E_el, KE=KE, W_morph=W_morph,
            apex_h=apex_h, W_in=W_in, W_net=W_net, eta_rec=eta_rec,
            solve_time_s=solve_time, objective=objective,
            W_launch=W_launch, W_capture=W_capture, E_el_apex=E_el_apex,
            capture_free=capture_free, k_apex=kpk,
        )
        if self.task.cut_at_apex:
            return _cut_at_apex(traj)
        return traj


def _cut_at_apex(t: MorphTraj) -> MorphTraj:
    """Truncate the trajectory at the CoM peak (the apex of the jump)."""
    kpk = int(np.argmax(t.com))
    if kpk < 1:
        return t
    t.x_traj = t.x_traj[:kpk + 1]
    t.com = t.com[:kpk + 1]
    t.E_el = t.E_el[:kpk + 1]
    t.KE = t.KE[:kpk + 1]
    t.alpha = t.alpha[:kpk]
    t.d = t.d[:kpk]
    t.stop = t.stop[:kpk]
    t.W_morph = t.W_morph[:kpk]                 # steps 0..kpk-1 produce states up to the apex
    t.W_in = float(np.sum(np.clip(t.W_morph, 0.0, None)))
    t.W_net = float(np.sum(t.W_morph))
    return t


class MorphColloc(MorphMpc):
    """Multiple-shooting transcription: the knot STATES are decision variables and the integrator
    enters only through defect equalities ``X_{k+1} = F(X_k, α,d)``.

    This replaces the deep single forward shot of ``MorphMpc`` (whose gradients are poorly
    conditioned on the stiff snap — a perturbation at t=0 dominates the cost, and the optimizer
    falls into local minima).  Each interval's AD graph is short and independent, so IPOPT sees a
    well-conditioned block-sparse problem.  The metered step ``_Fm`` is reused verbatim as BOTH the
    defect propagator and the morph-work meter, so the ``capture_free`` honesty invariant is
    identical to ``MorphMpc``.  Needs the exact sparse Hessian + adaptive barrier (L-BFGS oscillates
    on the large equality-constrained KKT — the historical multiple-shooting failure mode).
    """

    def _ipopt_opts(self) -> dict:
        opts = super()._ipopt_opts()

        return opts

    def _build_nlp(self) -> ca.Function:
        N, sdim = self.task.N, self.sdim
        nX = (N + 1) * sdim
        z = ca.MX.sym("z", nX + 3 * N)            # [X_0..X_N | α_0..α_{N-1} | d_0..d_{N-1} | stop_0..stop_{N-1}]
        Xk = [z[k * sdim:(k + 1) * sdim] for k in range(N + 1)]
        alpha = z[nX:nX + N]
        d = z[nX + N: nX+2*N]
        stop = z[nX+2*N:]
        p = ca.MX.sym("p", sdim + 1)              # [x0, target_h]; x0 enters via X_0 box bounds
        target = p[sdim]

        com_list = [self._com(Xk[0])]
        Eel_list = [self._E(Xk[0], alpha[0], d[0])]
        work_pos = ca.MX(0.0)
        work_net = ca.MX(0.0)
        wpos_steps = []
        defects = []
        a_prev, d_prev, stop_prev = alpha[0], d[0], stop[0]           # keep the k=0 self-ramp (or the phase split shifts)
        for k in range(N):
            ak, dk, sk = alpha[k], d[k], stop[k]
            x_pred, dWp, dWn = self._Fm(Xk[k], a_prev, d_prev, stop_prev, ak, dk, sk)   # defect target + metered work
            defects.append(Xk[k + 1] - x_pred)
            work_pos = work_pos + dWp
            work_net = work_net + dWn
            wpos_steps.append(dWp)
            com_list.append(self._com(Xk[k + 1]))
            Eel_list.append(self._E(Xk[k + 1], ak, dk))
            a_prev, d_prev, stop_prev = ak, dk, sk

        ctx = self._build_ctx(target, alpha, d, com_list, Eel_list, wpos_steps,
                              work_pos, work_net, Xk[0], Xk[N], stop)
        obj = self.task.objective(ctx)

        # constraints: DEFECTS FIRST (=0), then slew, then task — order must match solve()'s lbg/ubg
        g_list = [ca.vertcat(*defects), ca.diff(alpha), ca.diff(d), ca.diff(stop)]
        self._task_g = []
        if getattr(self.task, "constraints", None):
            for expr, lo, hi in self.task.constraints(ctx):
                g_list.append(ca.reshape(expr, 1, 1))
                self._task_g.append((lo, hi))
        g = ca.vertcat(*g_list)
        nlp = {"x": z, "f": obj, "p": p, "g": g}
        return ca.nlpsol("morph_colloc", "ipopt", nlp, self._ipopt_opts())

    def _rollout_states(self, x0, alpha, d, stop) -> np.ndarray:
        """Forward-roll the controls with the metered step → a DEFECT-FEASIBLE X-block guess."""
        N, sdim = self.task.N, self.sdim
        X = np.empty((N + 1, sdim))
        X[0] = x0
        xk = np.asarray(x0, float).copy()
        a_prev, d_prev, stop_prev = float(alpha[0]), float(d[0]), float(stop[0])
        for k in range(N):
            xn, _, _ = self._Fm(xk, a_prev, d_prev, stop_prev, float(alpha[k]), float(d[k]), float(stop[k]))
            xk = np.array(xn).flatten()
            X[k + 1] = xk
            a_prev, d_prev, stop_prev = float(alpha[k]), float(d[k]), float(stop[k])
        return X

    def pack_z0(self, x0, alpha0, d0, stop0, x_guess=None) -> np.ndarray:
        """Pack a full decision-vector guess. ``x_guess`` = optional (N+1,sdim) DP-seed state
        trajectory; if None the controls are forward-rolled so the guess starts ON the manifold."""
        if x_guess is None:
            x_guess = self._rollout_states(x0, alpha0, d0, stop0)
        return np.concatenate([np.asarray(x_guess, float).reshape(-1),
                               np.asarray(alpha0, float), np.asarray(d0, float),
                               np.asarray(stop0, float)],)

    def solve(self, x0: np.ndarray | None = None, w0: np.ndarray | None = None,
              x_guess: np.ndarray | None = None, z0: np.ndarray | None = None) -> MorphTraj:
        c, N, sdim = self.cfg, self.task.N, self.sdim
        nX = (N + 1) * sdim
        if x0 is None:
            x0 = self.task.make_x0(self.template, self.topo)
        x0 = np.asarray(x0, dtype=float)

        if z0 is None:
            if w0 is None:
                w0 = self.task.guess(c, N) if self.task.guess else self._guess()
            w0 = np.asarray(w0, dtype=float)
            z0 = self.pack_z0(x0, w0[:N], w0[N:2*N], w0[2*N:], x_guess=x_guess)
        z0 = np.asarray(z0, dtype=float)

        a_lo, a_hi = math.radians(c.alpha_min_deg), math.radians(c.alpha_max_deg)
        lbX = np.full(nX, -np.inf)
        ubX = np.full(nX, np.inf)
        lbX[:sdim] = x0                            # pin X_0 = IC
        ubX[:sdim] = x0
        lbx = np.concatenate([lbX, np.full(N, a_lo), np.full(N, c.d_min), np.full(N, c.stop_min)])
        ubx = np.concatenate([ubX, np.full(N, a_hi), np.full(N, c.d_max), np.full(N, c.stop_max)])

        da = math.radians(c.alpha_rate_max_deg) * c.dt_c
        dd = c.d_rate_max * c.dt_c
        ds = c.stop_rate_max * c.dt_c
        n_def = sdim * N
        lbg = np.concatenate([np.zeros(n_def), np.full(N - 1, -da), np.full(N - 1, -dd), np.full(N - 1, -ds),
                              [lo for lo, _ in self._task_g]])
        ubg = np.concatenate([np.zeros(n_def), np.full(N - 1, da), np.full(N - 1, dd),  np.full(N - 1, ds),
                              [hi for _, hi in self._task_g]])
        p_val = np.concatenate([x0, [self.task.target_h]])

        t0 = time.perf_counter()
        sol = self._nlp(x0=z0, p=p_val, lbx=lbx, ubx=ubx, lbg=lbg, ubg=ubg)
        solve_time = time.perf_counter() - t0
        stats = self._nlp.stats()
        success = stats["return_status"] in ("Solve_Succeeded", "Solved_To_Acceptable_Level")

        zsol = np.array(sol["x"]).flatten()
        alpha, d, stop = zsol[nX:nX + N], zsol[nX + N:nX + 2*N], zsol[nX + 2*N:]
        return self._assemble(x0, alpha, d, success, stats["return_status"],
                              float(sol["f"]), solve_time, stop)


def make_morph_mpc(template: RobotConfig, task: TaskSpec,
                   cfg: MorphMpcConfig | None = None,
                   h_apex: float | None = None,
                   L0_fixed: float | None = None,) -> MorphMpc:
    """Factory: ``MorphColloc`` (multiple shooting) if ``cfg.transcription=='multiple'`` else the
    single-shooting ``MorphMpc``.  Both share ``solve(x0=…, w0=…)``; ``MorphColloc.solve`` also
    accepts ``x_guess`` (a DP-seed state trajectory) for the DP-seed → collocation-refine link."""
    cfg = cfg or MorphMpcConfig()
    cls = MorphColloc if cfg.transcription == "multiple" else MorphMpc
    return cls(template, task, cfg, h_apex=h_apex, L0_fixed=L0_fixed)
