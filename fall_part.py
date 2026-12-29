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
from engine.tasks_extra import task_restore

os.makedirs("logs", exist_ok=True)
os.makedirs("Plots_and_images", exist_ok=True)

# =============================== parameters ====================================
# -------------------- Initial parameters -------------------------------------
alpha_init = 19.0
d_init = 0.0954                    
h_init = np.tan(np.radians(alpha_init)) * d_init

start_h = 0.22
v_fall = -1.6

ks_truss = 900.0
k_theta = 0.8
use_tors_springs = False

# -------------------- Controller parameters --------------------------------

d_min, d_max = 0.05, 0.1
d_screen_list = np.linspace(0.07, 0.098, 17) 
D_RATE_MAX = 0.4

dy_stop_list = list(np.linspace(0.0055, 0.0085, 10))

# -------------------- IPOPT parameters ---------------------------------
N = 30
dt_physics = 0.001
n_substeps = 30
ipopt_max_iter = 250
ipopt_tol = 1e-3
ipopt_extra = {
    "ipopt.mu_init": 1e-4,
    "ipopt.nlp_scaling_max_gradient": 10,
    "ipopt.theta_max_fact": 0.1,      
}
OK = ("Solve_Succeeded", "Solved_To_Acceptable_Level")

# -------------------- Constants --------------------------------------
SNAP_THRESHOLD = 0.002
MOTOR_W = 1.5                             # motor-work weight (1 = honest net gain, larger = less motor)
N_WORKERS = 3                         
K_FINALISTS = 1                       # how many dy_stop values get the full MPC treatment
K_LAND = 3                            # touchdown at about 0.1 s = control step 3

# ================================ helpers ======================================

def build(dy_stop, d_start, fast):
    """fast=True: cheap single-shooting problem, only used for simulation (screening).
       fast=False: the real MPC (multiple shooting + exact Hessian)."""
    tmpl = build_regen_jumper(d=d_init, h=h_init, ks_truss=ks_truss, k_theta=k_theta,
                              dy_stop=float(dy_stop), use_tors_springs=use_tors_springs)
    topo = MorphTopology(tmpl)
    for i in topo.outer:
        tmpl.nodes[i].y_group = 1
    L0 = tmpl.springs[topo.truss_idxs[0]].L0

    cfg = MorphMpcConfig(
        dt_physics=dt_physics, n_substeps=n_substeps,
        alpha_min_deg=alpha_init, alpha_max_deg=alpha_init,
        d_min=d_min, d_max=d_max, d_rate_max=D_RATE_MAX,
        stop_min=float(dy_stop), stop_max=float(dy_stop), R_eff=1e3,
        ipopt_max_iter=ipopt_max_iter, ipopt_tol=ipopt_tol, ipopt_print=0,
        transcription="single" if fast else "multiple",
        mu_strategy="monotone", exact_hessian=(not fast),
        ipopt_log= None if fast else f"logs/ipopt_dy_{dy_stop:.4f}.log", ipopt_extra=ipopt_extra,
    )
    task = task_restore(topo, N=N, foot_h=start_h, v_fall=v_fall, d0=d_start,
                        alpha0_deg=alpha_init, L0_fixed=L0, motor_work=MOTOR_W, snap_threshold=SNAP_THRESHOLD)
    mpc = make_morph_mpc(tmpl, task, cfg, L0_fixed=L0)
    return dict(tmpl=tmpl, L0=L0, cfg=cfg, mpc=mpc,
                alpha_rad=math.radians(alpha_init), dy_stop=float(dy_stop),
                out_y=[2 * i + 1 for i in mpc.topo.outer],
                c_y=2 * mpc.topo.center + 1,
                max_step=cfg.d_rate_max * cfg.dt_c)


def x0_fall(P, d_start):
    """Start of the fall with the jumper relaxed at half-separation d_start."""

    mpc, tmpl = P["mpc"], P["tmpl"]

    rel = stable_well_rel(tmpl, mpc.topo, P["alpha_rad"], d_start, which="low", L0_fixed=P["L0"])
    if rel > 0:
        rel = stable_well_rel(tmpl, mpc.topo, P["alpha_rad"], d_start, which="high", L0_fixed=P["L0"])

    return make_morph_x0(tmpl, d=d_start, center_y=start_h, outer_y=start_h - rel,
                         center_vy=v_fall, outer_vy=v_fall, topo=mpc.topo)


def sim(P, x0, d):
    """Roll d(t) forward. Returns (stored energy [J], motor work [J], snap measure rel_final [m])."""

    t = P["mpc"]._assemble(x0, np.full(N, P["alpha_rad"]), np.asarray(d), True, "q", 0.0, 0.0, stop=np.full(N, P["dy_stop"]))
    rel = t.x_traj[-1, P["c_y"]] - np.mean(t.x_traj[-1, P["out_y"]])
    stored = np.mean(t.E_el[-3:]) - t.E_el[0]   

    return stored, t.W_in, rel


# ============================ Screening ===========================
def screen_one(dy_stop):
    """Passive fall (hold d, no motor): W_in = 0, so results are comparable across dy_stop and d."""
    P = build(dy_stop, d_screen_list[0], fast=True)
    stored, snapped = [], []
    for d_start in d_screen_list:
        s, W, rel = sim(P, x0_fall(P, d_start), np.full(N, d_start))
        stored.append(float(s))
        snapped.append(bool(rel > SNAP_THRESHOLD))
    return float(dy_stop), np.array(stored), np.array(snapped)

#======================== Warm start ==============================================================

def candidate_profiles(P, d_start):
    """Hand-made d(t): hold d_start, then ramp at max speed to a level, starting at step 1 or at touchdown (K_LAND)."""
    lo, hi = d_min + 0.01, d_max - 0.01
    levels = {"hold": d_start, "max": hi, "to-0.082": 0.082, "to-0.085": 0.085}
    for delta in (-0.02, -0.01, 0.01, 0.02):
        levels[f"{delta*100:+.0f}cm"] = d_start + delta

    out = {}
    for name, level in levels.items():
        level = d_start if name == "hold" else float(np.clip(level, lo, hi))
        for k0 in (1, K_LAND):
            d = np.full(N, d_start)
            for k in range(k0, N):
                d[k] = np.clip(level, d[k - 1] - P["max_step"], d[k - 1] + P["max_step"])
            if any(np.array_equal(d, o) for o in out.values()):
                continue
            out[f"{name}@{k0}"] = d

    return out


def warm_start(P, x0, d_start):
    """Simulate warm starts based on different profiles"""
    cands = []
    for name, d in candidate_profiles(P, d_start).items():
        stored, W, rel = sim(P, x0, d)
        score = stored - MOTOR_W * W
        if rel > SNAP_THRESHOLD:
            cands.append((score, stored, W, d, name))
    return max(cands, key=lambda c: c[0], default=None)


# ============================ MPC ============================
def run_mpc(args):
    """For one dy_stop: MPC for each initial d."""
    dy_stop, d_start_list = args
    P = build(dy_stop, d_start_list[0], fast=False)
    mpc = P["mpc"]
    alpha_arr = np.full(N, P["alpha_rad"])
    stop_arr = np.full(N, float(dy_stop))
    rows = []

    for d_start in sorted(d_start_list, reverse=True):

        x0 = x0_fall(P, d_start)

        mpc._task_g[1] = (d_start - 1e-4, d_start + 1e-4)                

        best = warm_start(P, x0, d_start)
        if best is None:
            print(f"dy_stop={dy_stop:.4f} d_start={d_start:.3f}: no warm start snaps, skipped")
            continue

        warm_score, warm_stored, warm_W, d_arr, warm_name = best


        tr = mpc.solve(x0=x0, w0=np.concatenate([alpha_arr, d_arr, stop_arr]))

        rel_mpc = tr.x_traj[-1, P["c_y"]] - np.mean(tr.x_traj[-1, P["out_y"]])
        stored_mpc = np.mean(tr.E_el[-3:]) - tr.E_el[0]
        score_mpc = stored_mpc - MOTOR_W * tr.W_in
        print(f"  d_start={d_start:.3f} status={tr.status} rel_mpc={rel_mpc:.4f} "
              f"stored={stored_mpc:.3f} W={tr.W_in:.3f} score_mpc={score_mpc:.3f} warm_score={best[0]:.3f}")

        converged = tr.status in OK

        cand = []                                                # (score, d, source)
        if converged and rel_mpc > SNAP_THRESHOLD:               # only converged AND snapped MPC solves count
            cand.append((score_mpc, tr.d.copy(), "MPC"))

        cand.append((warm_score, d_arr, "simple:" + warm_name))

        score_best, d_best, source_best = max(cand, key=lambda c: c[0])
        
        stored_best, W_best, _ = sim(P, x0, d_best)

        rows.append(dict(dy_stop=float(dy_stop), d_start=float(d_start), score=score_best, source=source_best, status=tr.status,
                         stored=stored_best, motor=W_best, warm_stored=warm_stored, warm_motor=warm_W,
                         d=d_best, gain_vs_warm=score_best - warm_score,))
        
    rows.sort(key=lambda r: r["d_start"])
    return dict(dy_stop=float(dy_stop), rows=rows,
                mean_score=float(np.mean([r["score"] for r in rows])) if rows else -1e9)

# ======================= Video ==========================================================================

def save_video(dy_stop, d_start, d, source):

    print(np.round(d, 4))
    P = build(dy_stop, d_start, fast=True)
    r = P["mpc"]._assemble(x0_fall(P, d_start), np.full(N, P["alpha_rad"]), np.asarray(d),
                            True, source, 0.0, 0.0, stop=np.full(N, P["dy_stop"]))
    print(f"video: dy_stop={dy_stop:.4f}, initial d={d_start:.3f}, controller={source}")

    # Rebuild the selected model in the parent process, then run your existing video code.
    best_tmpl = build_regen_jumper(
        d=d_init, h=h_init, ks_truss=ks_truss, k_theta=k_theta,
        dy_stop=dy_stop, use_tors_springs=use_tors_springs,
    )

    topo = MorphTopology(best_tmpl)
    for i in topo.outer:
        best_tmpl.nodes[i].y_group = 1

    L0_best = best_tmpl.springs[topo.truss_idxs[0]].L0
    E = build_morph_energy_fn(best_tmpl, topo=topo, L0_fixed=L0_best)

    # Put the rest of your animation code here, inside this guard.
    dt = dt_physics * n_substeps

    states = r.x_traj

    alpha_frames = np.r_[r.alpha[0], r.alpha]
    d_frames = np.r_[r.d[0], r.d]

    center_y_index = 2 * topo.center + 1
    outer_y_indices = [2 * i + 1 for i in topo.outer]

    def relative_height(state):
        outer_y = np.mean(state[outer_y_indices])
        return state[center_y_index] - outer_y

    rel_trajectory = np.array([relative_height(s) for s in states])
    rel_min = rel_trajectory.min() - 0.03
    rel_max = rel_trajectory.max() + 0.03
    rel_grid = np.linspace(rel_min, rel_max, 200)

    # Set up the drawing
    fig, (ax_video, ax_energy) = plt.subplots(1, 2, figsize=(10, 5))
    ax_video.axhline(0.0, color="black", linewidth=1.5)

    spring_lines = [
        ax_video.plot([], [], color="#45545c", linewidth=3)[0]
        for _ in best_tmpl.springs
    ]
    node_markers = [
        ax_video.plot([],[],"o", markersize=12,color="#e76f51" if node.is_contact else "#287c8e",)[0]
        for node in best_tmpl.nodes
    ]
    time_label = ax_video.text(0.03, 0.96, "", transform=ax_video.transAxes, va="top")

    all_y = np.array([
        [s[2 * i + 1] for i in range(len(best_tmpl.nodes))]
        for s in states
    ])

    ax_video.set(
        xlim=(-max(0.12, 2 * d_max), max(0.12, 2 * d_max)),
        ylim=(min(-0.08, all_y.min() - 0.03), all_y.max() + 0.03),
        xlabel="x [m]",
        ylabel="y [m]",
        title=f"Fall with fixed alpha={alpha_init:.0f} deg, d_init={d_init:.2f} m",
    )
    ax_video.set_aspect("equal", adjustable="box")

    energy_line, = ax_energy.plot([], [], color="#287c8e", linewidth=2)
    energy_dot, = ax_energy.plot([], [], "o", color="red", markersize=9, zorder=3)
    ax_energy.set(
        xlim=(rel_min, rel_max),
        xlabel="rel = center y - mean(outer y) [m]",
        ylabel="Elastic energy [mJ]",
        title="Energy vs relative height",
    )

    def update(frame):
        current = states[frame]
        frame_alpha = alpha_frames[frame]
        frame_d = d_frames[frame]

        positions = np.array([
            [current[2 * i], current[2 * i + 1]]
            for i in range(len(best_tmpl.nodes))
        ])

        for i in topo.outer:
            positions[i, 0] = topo.foot_signs[i] * frame_d

        for line, spring in zip(spring_lines, best_tmpl.springs):
            endpoints = [spring.node_i, spring.node_k]
            line.set_data(positions[endpoints, 0], positions[endpoints, 1])

        for i, marker in enumerate(node_markers):
            marker.set_data([positions[i, 0]], [positions[i, 1]])

        current_rel = relative_height(current)
        outer_y = np.mean(current[outer_y_indices])

        # Sweep rel while holding the outer-node positions at this frame's values.
        sample_rel = np.unique(np.append(rel_grid, current_rel))
        sample_state = current.copy()
        energy_values = np.empty(len(sample_rel))

        for j, rel_value in enumerate(sample_rel):
            sample_state[center_y_index] = outer_y + rel_value
            energy_values[j] = float(E(sample_state, frame_alpha, frame_d)) * 1000

        current_energy = float(E(current, frame_alpha, frame_d)) * 1000
        energy_line.set_data(sample_rel, energy_values)
        energy_dot.set_data([current_rel], [current_energy])

        energy_min = min(energy_values.min(), current_energy)
        energy_max = max(energy_values.max(), current_energy)
        padding = max(1.0, 0.05 * (energy_max - energy_min))
        ax_energy.set_ylim(energy_min - padding, energy_max + padding)

        time_label.set_text(
            f"t={frame * dt:.3f} s, "
            f"alpha={np.degrees(frame_alpha):.1f} deg, d={frame_d:.3f} m"
        )    
        return (*spring_lines, *node_markers, time_label, energy_line, energy_dot)


    movie = animation.FuncAnimation(
        fig,
        update,
        frames=len(states),
        interval=1000 / 30,
        blit=False,
    )

    ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
    matplotlib.rcParams["animation.ffmpeg_path"] = ffmpeg_path

    output = "Plots_and_images/fall_opt.mp4"
    writer = animation.FFMpegWriter(fps=30, bitrate=1800)

    movie.save(output, writer=writer)
    print(f"Wrote {output}")

# =========================== Print function ============================================

def print_row(results):

    print("\nMPC results  (score = stored - MOTOR_W*motor)")
    print(" dy_stop  d_start | source            status                      | stored  motor  score |"
          " warm stored | improvement")
    for res in results:
        for r in res["rows"]:
            print(f" {r['dy_stop']:.4f}  {r['d_start']:.3f} | {r['source']:17s} {r['status']:27s} | "
                  f"{r['stored']:.3f}  {r['motor']:.3f}  {r['score']:.3f} | "
                  f"{r['warm_stored']:.3f}    | {r['gain_vs_warm']:+.3f}")
        print(f" -> dy_stop={res['dy_stop']:.4f}  mean improvement = {summary[res['dy_stop']]:+.3f} J\n")

# ================================== Main ========================================
if __name__ == "__main__":
    ctx = mp.get_context("spawn")

# ----------------------- Screening -------------------------------------------------
    with ctx.Pool(min(N_WORKERS, len(dy_stop_list))) as pool:
        screen = list(tqdm(pool.imap_unordered(screen_one, map(float, dy_stop_list)),
                           total=len(dy_stop_list), desc="screening dy_stop"))
        
    screen.sort(key=lambda s: s[0])
    stored = np.array([s[1] for s in screen])           
    snap = np.array([s[2] for s in screen])
    common = snap.all(axis=0)                            # starting d where EVERY dy snaps
    print("starting d where every dy snaps:", np.round(d_screen_list[common], 4))

    ranking = []
    print("\nscreening (passive fall, no motor)")
    print(" dy_stop | coverage | mean stored on common d [J] | mean stored on its own snapped d [J]")
    for i, (dy_stop, _, _) in enumerate(screen):
        cov = snap[i].mean()
        m_common = stored[i][common].mean() if common.any() else float("nan")
        m_own = stored[i][snap[i]].mean() if snap[i].any() else float("nan")
        print(f"  {dy_stop:.4f} | {cov:.2f} | {m_common:.3f} | {m_own:.3f}")
        ranking.append((dy_stop, cov, m_common if common.any() else m_own))
    ranking.sort(key=lambda r: (-r[1], -r[2]))
    finalists = [dy_stop for dy_stop, _, _ in ranking[:K_FINALISTS]]
    print("finalists dy_stop:", [f"{dy_stop:.4f}" for dy_stop in finalists])

# --------------------------- MPC ------------------------------------------------

    if common.any():
        d_common = d_screen_list[common]
        idx = np.linspace(0, len(d_common) - 1, 3).round().astype(int)
        d_mpc = [float(d_common[i]) for i in np.unique(idx)]
    else:
        d_mpc = list(d_screen_list)                         
    print("MPC starting d:", np.round(d_mpc, 4))

    with ctx.Pool(min(N_WORKERS, len(finalists))) as pool:
        results = list(tqdm(pool.imap_unordered(run_mpc, [(dy_stop, d_mpc) for dy_stop in finalists]),
                            total=len(finalists), desc="MPC finalists"))
    by_dy = {res["dy_stop"]: {round(r["d_start"], 4): r for r in res["rows"]} for res in results}

    summary = {}
    for dy_stop, rows in by_dy.items():
        gains = [r["gain_vs_warm"] for r in rows.values()]
        summary[dy_stop] = float(np.mean(gains)) if gains else -1e9
        n_win = sum(r["source"].startswith("MPC") for r in rows.values())
        print(f"dy_stop={dy_stop:.4f}: mean improvement over the best warm start = "
            f"{summary[dy_stop]:+.3f} J | MPC wins for {n_win}/{len(rows)} d_start")

    results.sort(key=lambda r: -summary.get(r["dy_stop"], -1e9))

    if summary[results[0]["dy_stop"]] < -1e8:          # no dy_stop produced a usable row
        print("No dy_stop produced a snapped controller; nothing to animate.")
        raise SystemExit

    best_res = results[0]

# ----------------------------- PRINT BEST RESULTS -------------------------------------------

    print_row(results)

# ----------------------------- VIDEO -------------------------------------------------------------

    converged = [r for r in best_res["rows"] if r["status"] in OK]
    if not converged:
        print("No converged MPC solve for this dy_stop; no video.")
        raise SystemExit

    row = max(converged, key=lambda r: r["score"])
    print(f"\nvideo: dy_stop={row['dy_stop']:.4f}, d_start={row['d_start']:.3f}, "
        f"controller={row['source']} ({row['status']})")
    print("d(t) =", np.round(row["d"], 4))
    save_video(row["dy_stop"], row["d_start"], row["d"], row["source"])