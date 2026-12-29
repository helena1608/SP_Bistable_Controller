import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import math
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
from engine.tasks_extra import task_jump

os.makedirs("logs", exist_ok=True)
os.makedirs("Plots_and_images", exist_ok=True)

# =============================== parameters ====================================
# ---------------------- Initial parameters ----------------------------------
# Geometrics parameters for springs rest length
alpha_init = 19.0
d_init = 0.0954                    # only used to build the geometry / L0 (fixed rest length)
h_init = np.tan(np.radians(alpha_init)) * d_init

#initial parameters for the springs and the nodes
ks_truss = 900.0
k_theta = 0.0
use_tors_springs = False
M_TOT = 0.15 

# initial parameters simulation
foot_h = 0.0
v_fall = 0.0
h_target = 0.3
TOL = 0.01                  #tolerance to reach the target

# ------------------------ Controller parameters --------------------------------
# alpha
alpha_min_deg, alpha_max_deg = alpha_init, alpha_init

# distance
d_min, d_max = 0.05, 0.11
d_screen_list = np.linspace(0.05, 0.1, 20)   # dense, cheap (simulation only)
D_RATE_MAX = 0.6

# dy_stop and rel
dy_screen_list = list(np.linspace(0.005, 0.01, 10))
stop_min, stop_max = -0.01, 0.02
STOP_RATE_MAX = 0.2

# ------------------------- Screening parameters ------------------------------
# screening of the energy landscape
span = 0.15
n = 1501
snap_threshold = 0.002
MARGIN = 1.3
N_PAIRS = 3
REL_FLEXIBILITY = 0.0005
MIN_SPREAD_D =  0.005
MIN_SPREAD_DY = 0.002

# parameters for IPOPT
N = 15
dt_physics = 0.0005
n_substeps = 30
ipopt_max_iter = 200
ipopt_tol = 1e-3
N_WORKERS = 4
OK = ("Solve_Succeeded", "Solved_To_Acceptable_Level")

# parameters for the optimization
K_FINALISTS = 2                       # how many dy_stop values get the full MPC treatment
K_LAND = 3                            # touchdown at about 0.1 s = control step 3

# potential energy
E_POT = M_TOT * 9.81 * h_target                # energy needed to reach h_target


def build(dy_stop, d_start=None, fast=False, light=False):

    tmpl = build_regen_jumper(d=d_init, h=h_init, ks_truss=ks_truss, k_theta=k_theta,
                                    dy_stop=float(dy_stop), use_tors_springs=use_tors_springs)
    topo = MorphTopology(tmpl)
    for i in topo.outer:
        tmpl.nodes[i].y_group = 1
    L0 = tmpl.springs[topo.truss_idxs[0]].L0

    if light:
        E = build_morph_energy_fn(tmpl, topo=topo, L0_fixed=L0)

        return tmpl, topo, E
    
    else:
        cfg = MorphMpcConfig(
            dt_physics=dt_physics, n_substeps=n_substeps,
            alpha_min_deg=alpha_min_deg, alpha_max_deg=alpha_max_deg,
            d_min=d_min, d_max=d_max, stop_min=stop_min, stop_max=stop_max, 
            d_rate_max= D_RATE_MAX, stop_rate_max=STOP_RATE_MAX, R_eff=1e3,
            ipopt_max_iter=ipopt_max_iter, ipopt_tol=ipopt_tol, ipopt_print=0,
            transcription="single" if fast else "multiple",
            mu_strategy="monotone", exact_hessian=(not fast),
            ipopt_log=None if fast else f"logs/ipopt_jump_dy_{dy_stop:.4f}.log",
        )

        task = task_jump(target_h=h_target, N=N, alpha0_deg=alpha_init,
                            d0=d_start, dy_stop=float(dy_stop))
        mpc = make_morph_mpc(tmpl, task, cfg, L0_fixed=L0)

        return dict(tmpl=tmpl, L0=L0, cfg=cfg, mpc=mpc, dy_stop=float(dy_stop),
                    alpha_rad=math.radians(alpha_init),
                    max_step=cfg.d_rate_max * cfg.dt_c)

def x0_jump(P, d_start, dy_stop):
    """Loaded state at rest: the stop holds it at rel <= dy."""

    topo = P["mpc"].topo

    rel = abs(stable_well_rel(P["tmpl"], topo, P["alpha_rad"], d_start,
                              which="high", L0_fixed=P["L0"]))      # symmetric wells: use the + side
    if rel > dy_stop:
        rel = dy_stop + REL_FLEXIBILITY 

    return make_morph_x0(P["tmpl"], d=d_start, center_y=0.0, outer_y=-rel,
                         center_vy=0.0, outer_vy=0.0, topo=topo)

def sim_jump(P, x0, d, alpha, stop):
    """Roll (alpha(t), d(t)) forward. Returns (apex [m], motor work before the apex [J], traj)."""

    t = P["mpc"]._assemble(x0, np.asarray(alpha), np.asarray(d), True, "q", 0.0, 0.0, stop=np.asarray(stop))

    return float(t.apex_h), float(t.W_launch), t

def key(apex, W):
    """Larger is better: reaching the target first, then LEAST motor work (else highest apex)."""

    reached = apex >= h_target - TOL

    return (reached, -W if reached else apex)

def warm_start(P, d_start, dy_stop):

    cfg = P["cfg"]
    ds = cfg.stop_rate_max * cfg.dt_c
    alpha = np.full(N, P["alpha_rad"])
    d = np.full(N, d_start)
    out = {"hold": (alpha, d, np.full(N, dy_stop))}

    for lvl in (-0.002, -0.005, -0.008):
        for K0 in (1, 3):
            for ramp in (2, 4, 8):
                stop = np.full(N, dy_stop)
                for k in range(K0, N):
                    frac = min(1.0, (k - K0 + 1) / ramp)  # 0 → 1 over `ramp` steps
                    target = dy_stop + (lvl - dy_stop) * frac
                    stop[k] = np.clip(target, stop[k - 1] - ds, stop[k - 1] + ds)
                out[f"drop{lvl * 1000:.0f}mm@{K0}r{ramp}"] = (alpha, d, stop)            

    return out

def screen_one(dy_stop):

    tmpl, topo, E = build(dy_stop, light=True)      # light build, with use_tors_springs = True
    
    c = 2 * topo.center + 1
    rel = np.linspace(-span, span, n)
    alpha = math.radians(alpha_init)

    shape = (len(d_screen_list),)
    E_up_ar, E_low_ar, releasable, barrier, snap = (np.full(shape, np.nan) for _ in range(5))
    reach = np.zeros(shape, dtype=bool)

    for i, d_screen in enumerate(d_screen_list):
        x = make_morph_x0(tmpl, d=d_screen, center_y=0.0, outer_y=0.0,
                          center_vy=0.0, outer_vy=0.0, topo=topo)

        def E_at(r):
            s = x.copy()
            s[c] = r
            return float(E(s, alpha, d_screen))  

        Es = np.array([E_at(r) for r in rel])
        mins = [k for k in range(1, n - 1) if Es[k] <= Es[k - 1] and Es[k] < Es[k + 1]]

        if len(mins) < 2:                                       # monostable: nothing to release
            continue

        k_low = min(mins, key=lambda k: rel[k])                  # relaxed (deep) well
        k_high = max(mins, key=lambda k: rel[k])                 # loaded (shallow) well

        rel_rest = min(rel[k_high], dy_stop)

        E_up = E_at(rel_rest) 
        E_low = Es[k_low]

        a, b = sorted((k_low, k_high))
        saddle = Es[a:b + 1].max()                              # top of the barrier between the wells

        E_low_ar[i]= E_low
        E_up_ar[i] = E_up
        releasable[i] = E_up - E_low                       # energy that can be released for the jump
        barrier[i] = saddle - E_low
        snap[i] = max(saddle - E_up, 0.0)                 # work to push it over the barrier
        reach[i] = bool(E_up - E_low >= E_POT)

    return float(dy_stop), releasable, snap, reach                       # each (n_d, n_alpha)

# ============================ the MPC for one dy ===============================
def run_mpc(args):

    dy_stop, d_start_list = args
    P = build(dy_stop, d_start_list[0], fast=False)
    mpc = P["mpc"]
    alpha = P["alpha_rad"]

    E_fn = build_morph_energy_fn(P["tmpl"], topo=mpc.topo, L0_fixed=P["L0"])

    rows = []
    for d_start in d_start_list:

        x0 = x0_jump(P, d_start, dy_stop)

        mpc._task_g[0] = (d_start - 1e-4, d_start + 1e-4)                  
        mpc._task_g[1] = (dy_stop - 1e-4, dy_stop + 1e-4)                 


        E_start = float(E_fn(x0, alpha, d_start))                      # elastic energy of the loaded state

        c_idx = 2 * mpc.topo.center + 1
        o_idx = [2 * i + 1 for i in mpc.topo.outer]
        print(f"\n--- dy_stop={dy_stop:.4f}  d={d_start:.4f}  E_start={E_start:.3f} J", flush=True)

        best, hold_apex = None, None
        for name, (alpha_arr, d_arr, stop_arr) in warm_start(P, d_start, dy_stop).items():
            apex, W, t = sim_jump(P, x0, d_arr, alpha_arr, stop_arr)

            rel = t.x_traj[:, c_idx] - t.x_traj[:, o_idx].mean(axis=1)        

            if name == "hold":
                hold_apex = apex

            cand = dict(apex=apex, W=W, net=float(t.W_net), alpha=alpha_arr.copy(),
                        d=d_arr.copy(), stop=stop_arr.copy(), source="simple:" + name)    
            if best is None or key(cand["apex"], cand["W"]) > key(best["apex"], best["W"]):
                best = cand

        w0 = np.concatenate([best["alpha"], best["d"], best["stop"]])

        tr = mpc.solve(x0=x0, w0=w0)

        converged = tr.status in OK

        mpc_cand = dict(apex=float(tr.apex_h), W=float(tr.W_launch), net=float(tr.W_net),
                        alpha=tr.alpha.copy(), d=tr.d.copy(), stop=tr.stop.copy(),
                        source="MPC" if converged else "MPC(iter-limit)")

        win = max([best, mpc_cand], key=lambda c: key(c["apex"], c["W"]))

        rows.append(dict(dy_stop=float(dy_stop), d_start=float(d_start), E_start=E_start, E_pot=E_POT,
                    source=win["source"], status=tr.status, apex=win["apex"],
                    motor=win["W"], motor_net=win["net"],
                    reached=bool(win["apex"] >= h_target - TOL), hold_apex=hold_apex,
                    d=win["d"], alpha=win["alpha"], stop=win["stop"]))
        
    return rows

# ================================== video ======================================
def save_video(dy_stop, d_start, d_traj, alpha_traj, stop_traj, path="Plots_and_images/jump_opt.mp4"):

    P = build(dy_stop, d_start, fast=True)
    x0 = x0_jump(P, d_start, dy_stop)
    r = P["mpc"]._assemble(x0, np.asarray(alpha_traj) , np.asarray(d_traj), True, "jump", 0.0, 0.0,
                           stop=np.asarray(stop_traj))

    k_end = min(N, r.k_apex + 3)                                       # stop just after the apex
    states = r.x_traj[:k_end + 1]
    alpha_frames = np.r_[r.alpha[0], r.alpha][:len(states)]
    d_frames = np.r_[r.d[0], r.d][:len(states)]
    stop_frames = np.r_[stop_traj[0], stop_traj][:len(states)]

    tmpl, topo = P["tmpl"], P["mpc"].topo
    E = build_morph_energy_fn(tmpl, topo=topo, L0_fixed=P["L0"])
    dt = dt_physics * n_substeps
    c_idx = 2 * topo.center + 1
    o_idx = [2 * i + 1 for i in topo.outer]

    def rel_h(s):
        return s[c_idx] - np.mean(s[o_idx])

    rels = np.array([rel_h(s) for s in states])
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
        cr, oy = rel_h(cur), np.mean(cur[o_idx])
        stop_line.set_data([-0.03, 0.03], [oy + ss, oy + ss])         # centre cannot go above this line
        stop_mark.set_xdata([ss, ss])
        sr = np.unique(np.append(rel_grid, cr))
        ev = np.empty(len(sr))
        s = cur.copy()
        for j, rv in enumerate(sr):
            s[c_idx] = oy + rv
            ev[j] = float(E(s, a, dd)) * 1000
        ce = float(E(cur, a, dd)) * 1000
        e_line.set_data(sr, ev); e_dot.set_data([cr], [ce])
        lo, hi = min(ev.min(), ce), max(ev.max(), ce)
        pad = max(1.0, 0.05 * (hi - lo))
        ax_e.set_ylim(lo - pad, hi + pad)
        label.set_text(f"t={f * dt:.3f} s, d={dd:.3f} m, stop={ss:.4f} m, CoM={r.com[f]:.3f} m")
        return (*spring_lines, *nodes, stop_line, label, e_line, e_dot, stop_mark)

    movie = animation.FuncAnimation(fig, update, frames=len(states), interval=1000 / 30, blit=False)
    matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    movie.save(path, writer=animation.FFMpegWriter(fps=30, bitrate=1800))
    print(f"Wrote {path}")

# ========================== Print results =================================================================

def print_rows(all_rows, rows):
    
    print(" dy_start  d_start | E_start | source             status                      | apex   motor | hold apex")
    for r in all_rows:
        print(f" {r['dy_stop']:.4f}  {r['d_start']:.3f} | {r['E_start']:.3f} | {r['source']:18s} {r['status']:27s} | "
            f"{r['apex']:.3f}  {r['motor']:.3f} | {r['hold_apex']:.3f}")

    print("\nJump MPC results (apex = max CoM height; motor = positive morph work before the apex, "
          "incl. the stop; net = signed total)")
    print(" dy_start  d_start | E_start  E_needed | source            status                      |"
          " apex   motor   net  | hold apex | reached")
    for r in rows:
        print(f" {r['dy_stop']:.4f}  {r['d_start']:.3f} | {r['E_start']:.3f}    {r['E_pot']:.3f}   | "
              f"{r['source']:17s} {r['status']:27s} | {r['apex']:.3f}  {r['motor']:.3f}  {r['motor_net']:.3f} |"
              f"  {r['hold_apex']:.3f}    | {r['reached']}")


# ================================== Main ========================================
if __name__ == "__main__":
    ctx = mp.get_context("spawn")

# ----------------------- Screening ----------------------------------
    with ctx.Pool(min(N_WORKERS, len(dy_screen_list))) as pool:
        screen = list(tqdm(pool.imap_unordered(screen_one, map(float, dy_screen_list)),
                           total=len(dy_screen_list), desc="screening dy_stop"))
    screen.sort(key=lambda s: s[0])
    dy_stop_list = np.array([s[0] for s in screen])
    releasable = np.array([s[1] for s in screen])       # (n_dy, n_d)
    snap_work = np.array([s[2] for s in screen])
    reached = np.array([s[3] for s in screen])

    print(f"E needed for h_target={h_target} m: {E_POT:.3f} J")

    print(" dy_start | coverage | mean releasable [J] | mean snap work [J]   (over the d that reach the target)")
    for i, dy_stop in enumerate(dy_stop_list):
        cov = reached[i].mean()
        r_mean = np.nanmean(releasable[i][reached[i]]) if reached[i].any() else float("nan")
        s_mean = np.nanmean(snap_work[i][reached[i]]) if reached[i].any() else float("nan")
        print(f"  {dy_stop:.4f} | {cov:.2f} | {r_mean:.3f} | {s_mean:.3f}")


    # ----------------------------- Choosing pairs (dy_start, d_start) -------------------
    ok = releasable >= MARGIN * E_POT                   # enough energy with a safety margin
    if not ok.any():
        ok = reached
    if not ok.any():
        print("No (dy_start, d_start) reaches the target. Lower h_target or widen the grids.")
        raise SystemExit

    pairs = np.argwhere(ok)                             # rows of (i_dy, j_d)
    cost = np.array([snap_work[i, j] for i, j in pairs])
    chosen = []
    for k in np.argsort(cost):                          # cheapest to trigger first
        i, j = pairs[k]
        # keep the pairs spread out: >= 5 mm apart in d or >= 2 mm apart in dy
        if all(abs(d_screen_list[j] - d_screen_list[cj]) > MIN_SPREAD_D or abs(dy_stop_list[i] - dy_stop_list[ci]) > MIN_SPREAD_DY
               for ci, cj in chosen):
            chosen.append((i, j))
        if len(chosen) == N_PAIRS:
            break

    start_pairs = {}
    for i, j in chosen:
        start_pairs.setdefault(float(dy_stop_list[i]), []).append(float(d_screen_list[j]))
    print("MPC start pairs (dy_start: [d_start]):", {round(k, 4): [round(v, 4) for v in vs] for k, vs in start_pairs.items()})
    jobs = list(start_pairs.items())                          # one job per dy_start (one build, several d)

# -------------------------------- MPC ------------------------------------------------------------

    with ctx.Pool(min(N_WORKERS, len(jobs))) as pool:
            results = list(tqdm(pool.imap_unordered(run_mpc, jobs), total=len(jobs), desc="jump MPC"))

# ------------------------------- Printing results --------------------------------------------

    all_rows = [r for res in results for r in res]
    rows = [r for r in all_rows if r["status"] in OK]
    print_rows(all_rows, rows)

# ------------------------ Best result ------------------------------------------------------

    pool_rows = rows if rows else all_rows
    reached_rows = [r for r in pool_rows if r["reached"]]
    if reached_rows:
        best = min(reached_rows, key=lambda r: r["motor"])
        tag = "converged" if rows else "NOT converged (iteration limit)"
    else:
        best = max(pool_rows, key=lambda r: r["apex"])
        tag = "target NOT reached"

    print(f"\nvideo from: {tag}")
    print(f"dy_start={best['dy_stop']:.4f}, d_start={best['d_start']:.3f}, controller={best['source']}, "
          f"apex={best['apex']:.3f}, motor={best['motor']:.3f}")
    print("d(t)    =", np.round(best["d"], 4))
    print("stop(t) =", np.round(best["stop"], 4))
    save_video(best["dy_stop"], best["d_start"], best["d"], best["alpha"], best["stop"])