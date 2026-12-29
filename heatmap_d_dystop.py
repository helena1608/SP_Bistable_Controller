import numpy as np
from engine.landscape import landscape_metrics, compute_grids
from engine.dynamics import build_regen_jumper, MorphTopology, build_morph_energy_fn, make_morph_x0, build_morph_rk4_step, stable_well_rel
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

def energy_parameters(span, nrel, distances, dy_stop, alpha, ks, k_theta, h_drop, v_fall):

    rel_grid = np.linspace(-span, span, nrel) 
    energy_diff = np.full((len(dy_stop), len(distances)), np.nan)
    energy_final = np.full((len(dy_stop), len(distances)), np.nan)
    n_stable_grid = np.zeros_like(energy_diff)

    for iy, dy in enumerate(dy_stop):
        for id, d in enumerate(distances):
            alpha_loop = alpha
            snapped = False

            h_init = np.tan(alpha_loop) * d

            template = build_regen_jumper(d=d, h=h_init, ks_truss=ks, k_theta=k_theta, dy_stop=dy, use_tors_springs=False)
            topo = MorphTopology(template)

            for i in topo.outer:
                template.nodes[i].y_group = 1           #outer nodes move together in y_coordinate

            E = build_morph_energy_fn(template, topo=topo)            # E(state, alpha, d) -> elastic energy [J]

            #because now the two wells are symmetrical, sometimes the lower well is the 2nd one, so we should put the smaller one for the position
            rel = stable_well_rel(template, topo, alpha, d, which="low")

            if rel > 0:
                rel = stable_well_rel(template, topo, alpha, d, which="high")


            state = make_morph_x0(
                template,
                d=d,
                center_y=h_drop,
                outer_y=h_drop - rel,
                center_vy=v_fall,
                outer_vy=v_fall,
                topo=topo,
            )

            dt_physics = 0.0005
            n_substeps = 10
            dt = dt_physics * n_substeps
            duration = 1.0

            step = build_morph_rk4_step(
                template,
                dt_physics=dt_physics,
                n_substeps=n_substeps,
                topo=topo,
            )

            states = [state.copy()]
            E_el_low = float(E(state, alpha_loop, d))*1000

            for _ in range(round(duration / dt)):
                state = np.asarray(step(state, alpha_loop, d)).reshape(-1)
                states.append(state.copy())

            final_state = states[-1]
            final_E_el = float(E(final_state, alpha_loop, d))*1000

            center_y_final = final_state[2 * topo.center + 1]
            outer_y_mean_final = np.mean([final_state[2 * i + 1] for i in topo.outer])

            if center_y_final > outer_y_mean_final:
                snapped = True

            n_stable, releasable_E, snap_barrier = landscape_metrics(
                E_fn=E,
                topo=topo,
                alpha=alpha_loop,
                d=d,
                rel_grid=rel_grid,
                screening=False,
            )

            n_stable_grid[iy, id] = n_stable

            rel_E_el_barrier = releasable_E + snap_barrier      #in [mJ]
            E_el_barrier = rel_E_el_barrier + E_el_low

            if (n_stable == 2) and snapped:
                energy_diff[iy, id] = E_el_barrier - final_E_el
                energy_final[iy, id] = final_E_el

    return n_stable_grid, energy_diff, energy_final


# Fixed system parameters
h_drop = 0.3
v_fall = -1.6
span=0.13
nrel=261
ks=900.0
k_theta=0.8

distances = np.linspace(0.02, 0.15, 50)
dy_stop    = np.linspace(0.001, 0.03, 50)

alpha_deg = 19.0
alpha = np.radians(alpha_deg)


n_stable_grid, energy_diff, energy_final = energy_parameters(span, nrel, distances, dy_stop, alpha, ks, k_theta, h_drop, v_fall)
energy_diff  = np.ma.masked_invalid(energy_diff)       # releasable energy [mJ], NaN where monostable
energy_final = np.ma.masked_invalid(energy_final)
bistable = (n_stable_grid >= 2).astype(float)

X, Y = distances * 100.0, dy_stop*100.0                       # x in cm just so it reads nicer

fig_diff, ax_diff = plt.subplots(figsize=(6, 4.8))
ax_diff.set_facecolor("#ececec")                             # grey background shows through the monostable cells
cf_diff = ax_diff.contourf(X, Y, energy_diff, levels=20, cmap="viridis")
ax_diff.contour(X, Y, bistable, levels=[0.5], colors="red", linewidths=1.8)   # mono/bistable border
#ax.contour(X, Y, energy_final, levels=[0.0], colors="red", linewidths=1.8)
# fig.colorbar(cf, ax=ax, label="Elastic Energy [mJ]")
fig_diff.colorbar(cf_diff, ax=ax_diff, label="E_barrier - final Elastic energy [mJ]")
ax_diff.set_xlabel("foot half-separation d  [cm]")
ax_diff.set_ylabel("stop of the dy [cm]")
ax_diff.set_title(f"E_barrier - final Elastic energy at the end of the fall with alpha {alpha_deg}")

fig_diff.tight_layout()
fig_diff.savefig("Plots_and_images/dy_stop_heatmap_E_diff.png", dpi=130)
print("wrote dy_stop_heatmap_E_diff.png")

fig_final, ax_final = plt.subplots(figsize=(6, 4.8))
ax_final.set_facecolor("#ececec")                             # grey background shows through the monostable cells
cf_final = ax_final.contourf(X, Y, energy_final, levels=20, cmap="viridis")
ax_final.contour(X, Y, bistable, levels=[0.5], colors="red", linewidths=1.8)   # mono/bistable border
#ax.contour(X, Y, energy_final, levels=[0.0], colors="red", linewidths=1.8)
# fig.colorbar(cf, ax=ax, label="Elastic Energy [mJ]")
fig_final.colorbar(cf_final, ax=ax_final, label="Final Elastic energy [mJ]")
ax_final.set_xlabel("foot half-separation d  [cm]")
ax_final.set_ylabel("stop of the dy [cm]")
ax_final.set_title(f"Elastic energy at the end of the fall with alpha {alpha_deg}")
fig_final.tight_layout()
fig_final.savefig("Plots_and_images/dy_stop_heatmap_E_final.png", dpi=130)
print("wrote dy_stop_heatmap_E_final.png")