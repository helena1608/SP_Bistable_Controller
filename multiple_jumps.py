import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import math
import itertools
import multiprocessing as mp
import numpy as np
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import imageio_ffmpeg

from engine.dynamics import (build_regen_jumper, MorphTopology, build_morph_energy_fn,
                             make_morph_x0, stable_well_rel)
from engine.mpc import MorphMpcConfig, make_morph_mpc
from engine.tasks_extra import task_jump_restore

os.makedirs("logs", exist_ok=True)
os.makedirs("Plots_and_images", exist_ok=True)

# =============================== parameters ====================================

# geometry (rest length of the truss springs)
alpha_init = 19.0
d_init = 0.0954                    # only used to build the geometry / L0 (fixed rest length)
h_init = np.tan(np.radians(alpha_init)) * d_init

# springs and masses
ks_truss = 900.0
k_theta = 0.0
use_tors_springs = False
M_TOT = 0.15

# goal
h_target = 0.3
TOL = 0.01                         # a jump counts as "reached" if apex >= h_target - TOL

# alpha is fixed
alpha_min_deg, alpha_max_deg = alpha_init, alpha_init

# half-separation d and stop
L0_GEOM = d_init / math.cos(math.radians(alpha_init))      # truss rest length
d_min, d_max = 0.3 * L0_GEOM, 1.5 * L0_GEOM                # values must be changed if h_target changed   
D_RATE_MAX = 0.6
stop_min, stop_max = -0.01, 0.02
STOP_RATE_MAX = 0.2

# screening of the energy landscape
span = 0.15
N_REL = 1501
d_screen_list = np.linspace(d_min, d_max, 30)
dy_stop_screen = list(np.linspace(0.005, 0.01, 15))

# simple guesses
K_HOLD = 4     
REL_FLEXIBILITY = 0.0005
NBR_GUESSES = 5
d_land_list = (0.82 * L0_GEOM, 0.89 * L0_GEOM)     
EFFICIENCY = 0.55                

# Key-cycle
JUMP_TEST = 0.05
LOADED_TEST = 0.8

# IPOPT
N = 30
dt_physics = 0.001
n_substeps = 30
ipopt_max_iter = 750
ipopt_tol = 1e-4
ipopt_max_cpu_time = 3600
mu_strategy = "monotone"
ipopt_transcription = "multiple"
ipopt_exact_hessian = True
ipopt_extra = {
    "ipopt.mu_init": 1e-4,
    "ipopt.acceptable_tol": 1e-4,
    "ipopt.nlp_scaling_max_gradient": 10,
    "ipopt.theta_max_fact": 0.1,      
}
OK = ("Solve_Succeeded", "Solved_To_Acceptable_Level")          # add "Solved_To_Acceptable_Level" only if you trust the objective

N_WORKERS = 3                      # screening only

E_POT = M_TOT * 9.81 * h_target    # energy needed to reach h_target

VIDEO_FPS = 15            # 30 = real time (0.03 s per frame ~ 33 fps); 15 = half speed
N_JUMPS = 2
SETTLE_SEGMENTS = 1 
RECHARGE = True

# ============================== helpers ========================================
def rel_of(x, topo):
    """center y - mean(outer y). x: one state (n,) or a trajectory (T, n). Returns an array."""
    x = np.atleast_2d(x)
    return x[:, 2*topo.center + 1] - x[:, [2*i + 1 for i in topo.outer]].mean(axis=1)

def rate_limit(x, rate):
    """Follow x but never move more than `rate` per step."""
    x = x.copy()
    for k in range(1, len(x)):
        x[k] = np.clip(x[k], x[k-1] - rate, x[k-1] + rate)
    return x

def build(dy_stop, d_start=None, fast=False, light=False):
    """ Build the jumper for one (dy_stop, d) and the solver: light=True, only for the screening, fast=True, only for the video"""

    tmpl = build_regen_jumper(d=d_init, h=h_init, ks_truss=ks_truss, k_theta=k_theta,
                              dy_stop=float(dy_stop), use_tors_springs=use_tors_springs)
    topo = MorphTopology(tmpl)

    for i in topo.outer:
        tmpl.nodes[i].y_group = 1

    L0 = tmpl.springs[topo.truss_idxs[0]].L0

    if light:
        return tmpl, topo, build_morph_energy_fn(tmpl, topo=topo, L0_fixed=L0)

    cfg = MorphMpcConfig(
        dt_physics=dt_physics, n_substeps=n_substeps,
        alpha_min_deg=alpha_min_deg, alpha_max_deg=alpha_max_deg,
        d_min=d_min, d_max=d_max, stop_min=stop_min, stop_max=stop_max,
        d_rate_max=D_RATE_MAX, stop_rate_max=STOP_RATE_MAX,
        ipopt_max_iter=ipopt_max_iter, ipopt_tol=ipopt_tol,
        transcription= 'single' if fast else ipopt_transcription,
        mu_strategy=mu_strategy, exact_hessian= False if fast else ipopt_exact_hessian,
        ipopt_log=None if fast else f"logs/ipopt_{dy_stop:.4f}_{os.getpid()}.log",
        ipopt_max_cpu_time=ipopt_max_cpu_time, ipopt_extra=ipopt_extra,
    )

    task = task_jump_restore(topo=topo, target_h=h_target, N=N, alpha0_deg=alpha_init,
                             d0=float(d_start), dy_stop=float(dy_stop), mass=M_TOT,
                             rel_extra=REL_FLEXIBILITY)
    
    mpc = make_morph_mpc(tmpl, task, cfg, L0_fixed=L0)

    return dict(tmpl=tmpl, L0=L0, cfg=cfg, mpc=mpc, dy_stop=float(dy_stop), alpha_rad=math.radians(alpha_init))

def x0_jump(P, d_start, dy_stop):
    """Loaded state at rest: the stop holds it at rel <= dy."""
    topo = P["mpc"].topo
    rel = abs(stable_well_rel(P["tmpl"], topo, P["alpha_rad"], d_start,
                              which="high", L0_fixed=P["L0"]))    
    if rel > dy_stop:
        rel = dy_stop + REL_FLEXIBILITY

    return make_morph_x0(P["tmpl"], d=d_start, center_y=0.0, outer_y=-rel,
                         center_vy=0.0, outer_vy=0.0, topo=topo)

def warm_start(P, d_start, dy_stop):
    """Warm starts: lower the stop (release), raise it again, widen d before landing."""
    cfg = P["cfg"]
    ds = cfg.stop_rate_max * cfg.dt_c
    dd = cfg.d_rate_max * cfg.dt_c
    alpha = np.full(N, P["alpha_rad"])
    k = np.arange(N)
    t_land = int(round(2 * math.sqrt(2 * h_target / 9.81) / (dt_physics * n_substeps))) + 2    # touchdown step
    k_widen = tuple(max(2, t_land - s) for s in (10, 6, 2))
    out = {}
    for lvl, K0, ramp in itertools.product((-0.001, -0.003, -0.005), (1, 3), (4, 8)):
        raw = dy_stop + (lvl - dy_stop) * np.clip((k - K0 + 1) / ramp, 0, 1)   # drop
        raw[K0 + ramp + K_HOLD:] = dy_stop                                      # stop back up
        stop = rate_limit(raw, ds)
        tag = f"drop{lvl*1000:.0f}mm@{K0}r{ramp}"
        out[tag] = (alpha, np.full(N, d_start), stop)

        for d_land, kw in itertools.product(d_land_list, k_widen):
            raw_d = np.full(N, d_start)
            raw_d[kw:] = d_land                                                  # widen before landing
            out[f"{tag}_d{d_land*1000:.0f}w{kw}"] = (alpha, rate_limit(raw_d, dd), stop)
    return out


# ============================== 1. screening ===================================
def screening(dy_stop):
    """Energy that can be released from the loaded well for each d, and whether it reaches the target."""
    tmpl, topo, E_el = build(dy_stop, light=True)
    c = 2 * topo.center + 1
    rel_list = np.linspace(-span, span, N_REL)
    alpha = math.radians(alpha_init)

    releasable = np.full(len(d_screen_list), np.nan)
    reach = np.zeros(len(d_screen_list), dtype=bool)

    for i, d_screen in enumerate(d_screen_list):
        x = make_morph_x0(tmpl, d=d_screen, center_y=0.0, outer_y=0.0,
                          center_vy=0.0, outer_vy=0.0, topo=topo)

        def E_at(r):
            s = x.copy()
            s[c] = r
            return float(E_el(s, alpha, d_screen))

        Es = np.array([E_at(r) for r in rel_list])
        mins = [k for k in range(1, N_REL - 1) if Es[k] <= Es[k - 1] and Es[k] < Es[k + 1]]

        if len(mins) < 2:                                        # monostable: nothing to release
            continue

        k_low = min(mins, key=lambda k: rel_list[k])                  # relaxed (deep) well
        k_high = max(mins, key=lambda k: rel_list[k])                 # loaded (shallow) well
        rel_rest = min(rel_list[k_high], dy_stop)                          # the stop holds the body at rel <= dy
        releasable[i] = E_at(rel_rest) - Es[k_low]
        reach[i] = bool(releasable[i] >= E_POT/EFFICIENCY)

    return float(dy_stop), releasable, reach

def choose_pair(dy_stop_screen, releasable, reached):
    """The reachable pair with the least surplus energy (cheapest to trigger)."""
    if not reached.any():
        print("No (dy_stop, d_start) reaches the target. Lower h_target or widen the grids.")
        raise SystemExit
    i, j = min(np.argwhere(reached), key=lambda ij: releasable[ij[0], ij[1]])
    return float(dy_stop_screen[i]), float(d_screen_list[j])


# ============================== 2. MPC for one pair ============================
def key_cycle(c):
    """Ranking: jumped, reached, loaded, stored energy minus motor work."""
    jumped = c["apex"] > JUMP_TEST
    reached = c["apex"] >= h_target - TOL
    loaded = c["rel_end"] > LOADED_TEST * (c["dy_stop"] + REL_FLEXIBILITY)
    stored_energy = c["E_end"] - c["W_pos"]

    return jumped, reached, loaded, stored_energy

def make_cand(name, source, t, topo, dy_stop, d_start):
    """Combine all information about one candidate"""
    c = dict(name=name, source=source, dy_stop=float(dy_stop), d_start=float(d_start), E_start=float(t.E_el[0]),
                alpha=np.asarray(t.alpha).copy(), d=np.asarray(t.d).copy(), stop=np.asarray(t.stop).copy(),
                apex=float(t.apex_h), 
                W=float(t.W_launch), net=float(t.W_net), W_pos=float(np.clip(t.W_morph, 0, None).sum()), W_cap=float(t.W_capture),
                E_end=float(t.E_el[-1]), KE_end=float(t.KE[-1]), rel_end=float(rel_of(t.x_traj, topo)[-1]))
    
    _, c["reached"], c["loaded"], c["score"] = key_cycle(c)
    return c

def fmt_cand(c):
    return (f"{c['name']:8s} apex={c['apex']:+.3f} E_start={c['E_start']:.3f} "
            f"Wpos={c['W_pos']:.3f} | E_end={c['E_end']:.3f} "
            f"rel_end={c['rel_end']:+.4f} KE_end={c['KE_end']:.3f}")

def run_mpc(dy_stop, d_start):
    """Controller with warm start and solver"""

    P = build(dy_stop, d_start)
    mpc = P["mpc"]
    topo = mpc.topo
    x0 = x0_jump(P, d_start, dy_stop)

    # best simple guess = fallback AND start of the solver    
    cands = []
    for name, (alpha_ws, d_ws, stop_ws) in warm_start(P, d_start, dy_stop).items():
        t = P["mpc"]._assemble(x0, alpha_ws, d_ws, True, "q", 0.0, 0.0, stop=stop_ws)
        cands.append(make_cand(name, "simple:" + name, t, topo, P["dy_stop"], d_start))

    guesses = sorted(cands, key=key_cycle, reverse=True)

    print(f"\n--- dy_stop={dy_stop:.4f} d_start={d_start:.4f} | {NBR_GUESSES} best guesses", flush=True)
    print("\n".join(fmt_cand(c) for c in guesses[:NBR_GUESSES]), flush=True)
    best = guesses[0]

    # one long solve from the best guess
    mpc._task_g[0] = (d_start - 1e-4, d_start + 1e-4)          # d[0] tie
    mpc._task_g[1] = (dy_stop - 1e-4, dy_stop + 1e-4)                # stop[0] tie
    w0 = np.concatenate([best["alpha"], best["d"], best["stop"]])

    status = "not run"
    finals = []
    try :
        tr = mpc.solve(x0=x0, w0=w0)
        cand = make_cand("MPC", "MPC", tr, topo, dy_stop, d_start)
        print("key MPC  :", key_cycle(cand))
        print("key guess:", key_cycle(best))
        cand["status"] = status = tr.status
        print(f"MPC [{tr.status}] obj={tr.objective:.2f} " + fmt_cand(cand), flush=True)
        if tr.status in OK:
            finals.append(cand)
    except RuntimeError as e:
        status = "Exception"
        print(f"FAILED: {e}")

    win = max([best] + finals, key=key_cycle)               # an MPC result only wins if it converged AND ranks higher
    row = dict(win)
    row.update(status=win.get("status", "guess"), mpc_status=status)

    return row


# ================================== 3. video ===================================
def save_video(dy_stop, d_start, d_traj, alpha_traj, stop_traj, path="Plots_and_images/multiple_jumps.mp4"):
    P = build(dy_stop, d_start, fast=True)
    x0 = x0_jump(P, d_start, dy_stop)

    seg = lambda x, a, d, s: P["mpc"]._assemble(np.asarray(x), a, d, True, "jump", 0.0, 0.0, stop=s)   
    a_all = np.full(N, P["alpha_rad"])
    d_hold = float(d_traj[-1])                         # d after the landing is kept: no motor work
   
    def best_release(x):
        ds = P["cfg"].stop_rate_max * P["cfg"].dt_c
        k, best = np.arange(N), None
        for lvl, K0, ramp in itertools.product((-0.001, -0.003, -0.005, -0.008), (1, 3), (2, 4, 8)):
            raw = dy_stop + (lvl - dy_stop) * np.clip((k - K0 + 1) / ramp, 0, 1)
            raw[K0 + ramp + K_HOLD:] = dy_stop                      # stop back up so the landing is caught loaded
            r = seg(x, a_all, np.full(N, d_hold), rate_limit(raw, ds))
            if best is None or r.apex_h > best[0].apex_h:
                best = (r, f"drop{lvl*1000:.0f}mm@{K0}r{ramp}")
        return best 
    
    r = seg(x0, np.asarray(alpha_traj), np.asarray(d_traj), np.asarray(stop_traj))
    states, com = list(r.x_traj), list(r.com)
    d_frames, stop_frames = [d_traj[0]] + list(r.d), [stop_traj[0]] + list(r.stop)
    print(f"jump 1: apex={r.apex_h:.3f} m  Wpos={np.clip(r.W_morph,0,None).sum():.3f} J  "
          f"E_el end={r.E_el[-1]:.3f} J", flush=True)

    def add(r):
        states.extend(r.x_traj[1:]); com.extend(r.com[1:])
        d_frames.extend(r.d); stop_frames.extend(r.stop)

    for j in range(2, N_JUMPS + 1):
        for _ in range(SETTLE_SEGMENTS):                      # let the landing oscillation die out
            add(seg(states[-1], a_all, np.full(N, d_hold), np.full(N, dy_stop)))

        if RECHARGE:
            d_re = rate_limit(np.r_[d_hold, np.full(N - 1, d_start)], P["cfg"].d_rate_max * P["cfg"].dt_c)
            rr = seg(states[-1], a_all, d_re, np.full(N, dy_stop))  # stop holds the body, d narrows
            add(rr)
            print(f"recharge {j}: Wpos={np.clip(rr.W_morph, 0, None).sum():.3f} J", flush=True)
            r = seg(states[-1], a_all, np.asarray(d_traj), np.asarray(stop_traj))   # same controller again
            shape = "same controller"
        else:
            r, shape = best_release(states[-1])
        add(r)

        print(f"jump {j}: {shape} apex={r.apex_h:.3f} m  Wpos={np.clip(r.W_morph, 0, None).sum():.3f} J  "
              f"E_el end={r.E_el[-1]:.3f} J  rel_end={rel_of(states[-1], P['mpc'].topo)[0]:+.4f}", flush=True)
        if r.apex_h < 0.02:
            print("no more jump: the stored energy is not enough")
            break

    states, com = np.array(states), np.array(com)
    d_frames, stop_frames = np.array(d_frames), np.array(stop_frames)
    alpha_frames = np.full(len(states), P["alpha_rad"])

    tmpl, topo = P["tmpl"], P["mpc"].topo
    E = build_morph_energy_fn(tmpl, topo=topo, L0_fixed=P["L0"])
    dt = dt_physics * n_substeps
    c_idx = 2 * topo.center + 1
    o_idx = [2 * i + 1 for i in topo.outer]

    rels = rel_of(states, topo)
    rel_min, rel_max = rels.min() - 0.03, rels.max() + 0.03
    rel_grid = np.linspace(rel_min, rel_max, 200)

    fig, (ax_v, ax_e) = plt.subplots(1, 2, figsize=(10, 5))
    ax_v.axhline(0.0, color="black", linewidth=1.5)
    spring_lines = [ax_v.plot([], [], color="#45545c", linewidth=3)[0] for _ in tmpl.springs]
    nodes = [ax_v.plot([], [], "o", markersize=12, color="#e76f51" if n.is_contact else "#287c8e")[0]
             for n in tmpl.nodes]
    stop_line, = ax_v.plot([], [], color="red", linestyle="--", linewidth=2)      # the stop (limit for the centre)
    label = ax_v.text(0.03, 0.96, "", transform=ax_v.transAxes, va="top")
    all_y = np.array([[s[2 * i + 1] for i in range(len(tmpl.nodes))] for s in states])
    ax_v.set(xlim=(-0.2, 0.2), ylim=(min(-0.08, all_y.min() - 0.03), max(h_target, all_y.max()) + 0.03),
             xlabel="x [m]", ylabel="y [m]",
             title=f"Jump: dy_stop={dy_stop:.4f}, d_start={d_start:.3f}, target {h_target:.2f} m, apex {r.apex_h:.3f} m")
    ax_v.axhline(h_target, color="green", linestyle="--", linewidth=1)
    ax_v.set_aspect("equal", adjustable="box")
    e_line, = ax_e.plot([], [], color="#287c8e", linewidth=2)
    e_dot, = ax_e.plot([], [], "o", color="red", markersize=9, zorder=3)
    ax_e.set(xlim=(rel_min, rel_max), xlabel="rel = center y - mean(outer y) [m]",
             ylabel="Elastic energy [mJ]", title="Energy vs relative height")
    stop_mark = ax_e.axvline(0.0, color="red", linestyle="--", linewidth=1)       # stop position in rel

    def update(f):
        cur, a, dd, ss = states[f], alpha_frames[f], d_frames[f], stop_frames[f]
        pos = np.array([[cur[2 * i], cur[2 * i + 1]] for i in range(len(tmpl.nodes))])
        for i in topo.outer:
            pos[i, 0] = topo.foot_signs[i] * dd
        for line, sp in zip(spring_lines, tmpl.springs):
            line.set_data(pos[[sp.node_i, sp.node_k], 0], pos[[sp.node_i, sp.node_k], 1])
        for i, m in enumerate(nodes):
            m.set_data([pos[i, 0]], [pos[i, 1]])
        cr, oy = float(rel_of(cur, topo)[0]), np.mean(cur[o_idx])
        stop_line.set_data([-0.03, 0.03], [oy + ss, oy + ss])         # centre cannot go above this line
        stop_mark.set_xdata([ss, ss])
        sr = np.unique(np.append(rel_grid, cr))
        ev = np.empty(len(sr))
        s = cur.copy()
        for j, rv in enumerate(sr):
            s[c_idx] = oy + rv
            ev[j] = float(E(s, a, dd)) * 1000
        ce = float(E(cur, a, dd)) * 1000
        e_line.set_data(sr, ev)
        e_dot.set_data([cr], [ce])
        lo, hi = min(ev.min(), ce), max(ev.max(), ce)
        pad = max(1.0, 0.05 * (hi - lo))
        ax_e.set_ylim(lo - pad, hi + pad)
        label.set_text(f"t={f * dt:.3f} s, d={dd:.3f} m, stop={ss:.4f} m, CoM={com[f]:.3f} m")     # was r.com[f]
        return (*spring_lines, *nodes, stop_line, label, e_line, e_dot, stop_mark)

    movie = animation.FuncAnimation(fig, update, frames=len(states), interval=1000 / 30, blit=False)
    matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    movie.save(path, writer=animation.FFMpegWriter(fps=VIDEO_FPS, bitrate=1800))
    print(f"Wrote {path}")


# ================================== output =====================================
def print_row(r):
    print(" dy_stop d_start | E_start | source              status                   mpc_status                  | ")
    print(f" {r['dy_stop']:.4f} {r['d_start']:.3f} | {r['E_start']:.3f} | "
          f"{r['source']:19s} {r['status']:24s} {r['mpc_status']:27s} | ")

    print( "apex E_end  KE_end rel_end  W_pos | reached loaded  score")
    print(f"{r['apex']:.3f} {r['E_end']:.3f} {r['KE_end']:.3f} "
          f"{r['rel_end']:+.4f} {r['W_pos']:.3f} | {r['reached']!s:7s} {r['loaded']!s:6s} {r['score']:+.3f}")

# ================================== main =======================================
if __name__ == "__main__":
    ctx = mp.get_context("spawn")

    # --------------- screening --------------------------
    with ctx.Pool(min(N_WORKERS, len(dy_stop_screen))) as pool:
        screen = list(tqdm(pool.imap_unordered(screening, map(float, dy_stop_screen)),
                           total=len(dy_stop_screen), desc="screening dy_stop"))
    screen.sort(key=lambda s: s[0])
    dy_stop_list = np.array([s[0] for s in screen])
    releasable = np.array([s[1] for s in screen])       
    reached = np.array([s[2] for s in screen])

    print(f"E needed for h_target={h_target} m: {E_POT:.3f} J")
    print(" dy_start | coverage | mean releasable [J]   (over the d that reach the target)")
    for i, dy in enumerate(dy_stop_list):
        r_mean = np.nanmean(releasable[i][reached[i]]) if reached[i].any() else float("nan")
        print(f"  {dy:.4f} | {reached[i].mean():.2f} | {r_mean:.3f}")

    # ---- 2. one MPC for one start pair -----------------------------------------------------
    dy_stop_pair, d_start_pair = choose_pair(dy_stop_list, releasable, reached)
    print(f"chosen pair dy_stop={dy_stop_pair:.4f}, d_start={d_start_pair:.4f}")

    row = run_mpc(dy_stop_pair, d_start_pair)

    # ---- results ----------------------------------------------------------------------------
    print("\nResult (status 'guess' = a simple guess won, not an IPOPT solution; "
          "W_launch = motor work before the apex, W_cap = after it)")
    print_row(row)

    # ---- 3. video of the result -------------------------------------------------------------
    if not (np.isfinite(row["apex"]) and np.isfinite(row["E_end"])):
        print("no finite result ; no video")
    else:
        tag = ("jump reached + landed loaded" if row["reached"] and row["loaded"]
               else "jump reached, NOT loaded at the end" if row["reached"] else "target NOT reached")
        print(f"\nvideo from: {tag} ({row['source']})")
        save_video(row["dy_stop"], row["d_start"], row["d"], row["alpha"], row["stop"])