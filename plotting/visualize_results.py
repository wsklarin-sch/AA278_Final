import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

# Add core to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.constants import LU, MOON_POS, R_MOON_KM, DEFAULT_CN0_THRESHOLD, DEFAULT_EL_MASK_DEG, P_TX_DBW, SIM_STEPS
from core.evaluation import compute_grid_pdops_full, get_closest_orbit_idx, get_orbit_trajectory
from core.utils import calculate_user_position_cr3bp

# SETTINGS
TARGET_JSON = "9sats_3plane.json"
POI_LAT = -23.814
POI_LON = 182.258

SIM_STEPS_VISUALIZE = SIM_STEPS // 3 # Only simulate half the time steps for visualization

def draw_moon(ax):
    """Draws a to-scale Moon with grid"""
    u = np.linspace(0, 2 * np.pi, 100)
    v = np.linspace(0, np.pi, 100)
    x = R_MOON_KM * np.outer(np.cos(u), np.sin(v))
    y = R_MOON_KM * np.outer(np.sin(u), np.sin(v))
    z = R_MOON_KM * np.outer(np.ones(np.size(u)), np.cos(v))
    
    # Plot the moon surface
    ax.plot_surface(x, y, z, color='#cccccc', edgecolors='#555555', linewidth=0.2, alpha=1.0, zorder=5)

def save_rot_gif(fig, ax, filename, elev=-20, fps=30):
    """ Takes exisiting matplotlib figure and rotates around it, saving as a gif"""
    ax.axis("off")
    total_frames = 360

    # add l2 point and earth vector
    L2_DISTANCE_KM = 64500
    ax.scatter([L2_DISTANCE_KM], [0], [0], color='black', marker='x', s=40, label="L2 Point", zorder=10)
    ax.quiver(0, 0, 0, -15000, 0, 0, color='#1f94ed', linewidth=1, arrow_length_ratio=0.1)


    def update(frame):
        ax.view_init(elev=elev, azim=frame) # frame maps 0-359 degrees

        print(f"Rendering {filename}: Frame {frame}/{total_frames}...")
        
        return fig,
    
    interval_ms = 1000 / fps # convert fps to milliseconds per frame
    ani = animation.FuncAnimation(fig, update, frames=total_frames, interval=interval_ms, blit=False)

    output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".", "plots", filename) # save to output path
    print(output_path)
    ani.save(output_path, writer='pillow', dpi=150)

    duration = 360 / fps
    print(f"Success! Saved {duration:.1f}-second GIF to {output_path}")

def main():
    # load data
    results_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
    filepath = os.path.join(results_dir, TARGET_JSON)

    if not os.path.exists(filepath):
        print(f"File not found: {filepath}")
        return

    with open(filepath, 'r') as f:
        data = json.load(f)

    cfg = data["scenario_cfg"]
    best_pos = data["best_parameters"]
    num_planes = cfg["num_planes"]
    sats_per_plane = cfg["num_sats"] // num_planes

    target_z_amps = best_pos[:num_planes]
    phases = np.array(best_pos[num_planes:])

    # Load dataframe to fetch actual physical amplitudes for the legend
    halo_df = pd.read_csv(os.path.join(results_dir, "..", "data", "l2_full_halos.csv"))

    orbits = []
    actual_z_amps = []
    apolunes_list = []

    for val in target_z_amps:
        idx = int(round(val))
            
        orbits.append(get_orbit_trajectory(idx))
        actual_z_amps.append(halo_df['Signed_Z_km'].iloc[idx])
        apolunes_list.append(halo_df['apolune_km'].iloc[idx])

    scenario_name = TARGET_JSON.replace(".json", "")
    apolunes = np.array(apolunes_list, dtype=np.float64)

    # constellation gif generation
    fig3d = plt.figure(figsize=(8, 8))
    ax3d = fig3d.add_subplot(111, projection='3d')

    draw_moon(ax3d)
    plane_colors = plt.cm.tab10.colors

    for p in range(num_planes):
        break
        orb_cr3bp = orbits[p]
        L_i = orb_cr3bp.shape[0]
        shift = int(phases[p] * L_i)

        for s in range(sats_per_plane):
            shift_s = int(shift + s * (1.0 / sats_per_plane) * L_i)
            sat_pos = orb_cr3bp[shift_s % L_i, :3]
            sat_pos_km = (sat_pos - MOON_POS) * LU
            ax3d.scatter(sat_pos_km[0], sat_pos_km[1], sat_pos_km[2], 
                         color=plane_colors[p % 10], marker='o', s=30, zorder=10)

        orb_km = (orb_cr3bp[:, :3] - MOON_POS) * LU
        ax3d.plot(orb_km[:,0], orb_km[:,1], orb_km[:,2], color=plane_colors[p % 10], 
                  linewidth=2, label=f"Plane {p+1} ($A_z$: {actual_z_amps[p]:.0f} km)")

    # viewing params
    max_range = 80000
    ax3d.set_xlim([-max_range, max_range])
    ax3d.set_ylim([-max_range, max_range])
    ax3d.set_zlim([-max_range, max_range])
    ax3d.set_box_aspect([1,1,1])

    user_pos_cr3bp = calculate_user_position_cr3bp(POI_LAT, POI_LON)
    user_pos_km = (user_pos_cr3bp - MOON_POS) * LU

    #ax3d.scatter(user_pos_km[0], user_pos_km[1], user_pos_km[2], 
    #             color='red', s=10, zorder=20, edgecolors='black', label="User POI")

    ax3d.legend(loc='upper left', fontsize=12, frameon=False)

    gif_path = os.path.join(f"{scenario_name}_3d.gif")
    #save_rot_gif(fig3d, ax3d, gif_path, fps=30)
    plt.close(fig3d)

    # 2. PDOP + els + cn0s plots over time
    fig = plt.figure(figsize=(8, 10)) # Increased height for stacking
    gs = GridSpec(4, 1, figure=fig)   # 4 rows, 1 column
    user_pos_xyz = np.array([calculate_user_position_cr3bp(POI_LAT, POI_LON)])

    full_pdop_matrix, el_matrix, cn0_matrix, dist_matrix = compute_grid_pdops_full(
        user_pos_xyz, num_planes, sats_per_plane, orbits, phases, DEFAULT_EL_MASK_DEG, DEFAULT_CN0_THRESHOLD, P_TX_DBW, apolunes
    )

    # cut off to show only sim_step_visualize_timesteps
    full_pdop_matrix = full_pdop_matrix[:, :SIM_STEPS_VISUALIZE]
    cn0_matrix = cn0_matrix[:, :, :SIM_STEPS_VISUALIZE]
    el_matrix = el_matrix[:, :, :SIM_STEPS_VISUALIZE]
    dist_matrix = dist_matrix[:, :, :SIM_STEPS_VISUALIZE]

    total_days = full_pdop_matrix.shape[1] * 0.01 * 4.348 # Convert CR3BP time to days
    time_days = np.linspace(0, total_days, full_pdop_matrix.shape[1])

    sat_linestyles = ['-', '--', ':', '-.', (0, (3, 5, 1, 5)), (0, (5, 10))]

    # plotting
    u = 0
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(time_days, full_pdop_matrix[u, :], color='black', linewidth=1.5)
    ax1.set_ylabel("PDOP")
    ax1.set_title(f"Surface Performance at ({POI_LAT}°, {POI_LON}°)")
    ax1.grid(True, linestyle=':', alpha=0.6)
    
    ax2 = fig.add_subplot(gs[1, 0], sharex=ax1)
    ax2.axhline(30.0, color='red', linewidth=1.5)
    ax2.set_ylabel("C/N0 (dB-Hz)")
    ax2.set_ylim(-10, 60)
    ax2.grid(True, linestyle=':', alpha=0.6)

    ax3 = fig.add_subplot(gs[2, 0], sharex=ax1)
    ax3.axhline(10.0, color='red', linewidth=1.5)
    ax3.set_ylabel("Elevation (°)")
    ax3.set_ylim(-10, 80)
    ax3.grid(True, linestyle=':', alpha=0.6)

    ax4 = fig.add_subplot(gs[3, 0], sharex=ax1)
    ax4.set_ylabel("Distance (km)")
    ax4.grid(True, linestyle=':', alpha=0.6)

    # Plot Satellites
    custom_legend = []
    for p in range(num_planes):
        for s in range(sats_per_plane):
            sat_id = p * sats_per_plane + s
            c, ls = plane_colors[p % 10], sat_linestyles[s % 6]
            
            # Use the consistent sat_id index to grab the data from the matrices
            ax2.plot(time_days, cn0_matrix[u, sat_id, :], color=c, linestyle=ls)
            ax3.plot(time_days, el_matrix[u, sat_id, :], color=c, linestyle=ls)
            ax4.plot(time_days, dist_matrix[u, sat_id, :], color=c, linestyle=ls)
            
            if p == 0: 
                custom_legend.append(Line2D([0], [0], color='black', linestyle=ls, label=f'Phase {s+1}'))

    for p in range(num_planes):
        custom_legend.append(Line2D([0], [0], color=plane_colors[p % 10], lw=4, label=f'Plane {p+1}'))
    
    ax3.legend(handles=custom_legend, loc='upper left', bbox_to_anchor=(1.01, 1))

    plt.tight_layout()
    png_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots", f"{scenario_name}_plots.png")
    plt.savefig(png_path)
    plt.close()


if __name__ == "__main__":
    main()