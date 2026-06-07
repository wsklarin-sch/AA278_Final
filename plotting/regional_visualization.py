import os
import sys
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.patheffects as path_effects
import pandas as pd

# Add core to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.constants import LU, MOON_POS, R_MOON_KM, P_TX_DBW
from core.evaluation import compute_grid_pdops_full, get_closest_orbit_idx, get_orbit_trajectory
from core.utils import calculate_user_position_cr3bp

TARGET_JSON = "18sats_6plane.json"

# Grid Settings
LAT_STEPS = 50
LON_STEPS = 50
EL_MASK = 10.0
CN0_THRESHOLD = 30.0
LAT_MIN = -50
LAT_MAX = 50
LON_MIN = 120
LON_MAX = -120

LAT_MIN = -90
LAT_MAX = 90
LON_MIN = 90
LON_MAX = -90


POI_LOCATIONS = {
    "Far Side Center": (0.0, 180.0),
    "LuSEE Night": (-23.8, 182.3),
    "LCRT Best": (9.3, 169.1),
    "Von Karman": (-45.4, 177.6),
    "Tsiolkovsky": (-20.4, 129.0),
    "Sea of Muscovy": (27.0, 148.0)
}

def fix_plot_lon(lon):
    return lon if lon > 0 else lon + 360.0

def draw_moon(ax):
    """Draws a to-scale Moon with an equator and grid"""
    u = np.linspace(0, 2 * np.pi, 100)
    v = np.linspace(0, np.pi, 100)
    x = R_MOON_KM * np.outer(np.cos(u), np.sin(v))
    y = R_MOON_KM * np.outer(np.sin(u), np.sin(v))
    z = R_MOON_KM * np.outer(np.ones(np.size(u)), np.cos(v))
    
    # Plot the moon surface
    ax.plot_surface(x, y, z, color='#cccccc', edgecolors='#555555', linewidth=0.2, alpha=1.0, zorder=5)

def generate_farside_grid():
    """Generates the Farside coordinate grid, skipping the Earth-facing side."""
    lats = np.linspace(LAT_MIN, LAT_MAX, LAT_STEPS)
    lons = np.concatenate((
        np.linspace(LON_MIN, 180, LON_STEPS//2, endpoint=False),
        np.linspace(-180, LON_MAX, LON_STEPS - (LON_STEPS//2), endpoint=True)
    ))
    grid = [(lat, lon) for lat in lats for lon in lons]
    return grid, lats, lons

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

    halo_df = pd.read_csv(os.path.join(results_dir, "..", "data", "l2_full_halos.csv"))

    orbits = []
    actual_z_amps = []
    apolunes_list = []

    for val in target_z_amps:
        idx = int(round(val))
            
        orbits.append(get_orbit_trajectory(idx))
        actual_z_amps.append(halo_df['Signed_Z_km'].iloc[idx])
        apolunes_list.append(halo_df['apolune_km'].iloc[idx])

    apolunes = np.array(apolunes_list, dtype=np.float64)

    scenario_name = TARGET_JSON.replace(".json", "")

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

    ax3d.legend(loc='upper left', fontsize=12, frameon=False)

    gif_path = os.path.join(f"{scenario_name}_3d.gif")
    #save_rot_gif(fig3d, ax3d, gif_path, fps=30)
    plt.close(fig3d)

    # farside heatmap (average PDOP over 3 month period)
    print(f"\nEvaluating Farside Grid over 3 months")
    user_grid, lats, lons = generate_farside_grid()
    user_grid_xyz = np.array([calculate_user_position_cr3bp(lat, lon) for lat, lon in user_grid])

    # run evaluator
    # (N_users, SIM_STEPS) — each cell is the PDOP at that timestep
    full_pdop_matrix, _, _, _ = compute_grid_pdops_full(
        user_grid_xyz, num_planes, sats_per_plane, orbits, phases, EL_MASK, CN0_THRESHOLD, P_TX_DBW, apolunes
    )

    # compute metrics (ignoring 1e5 and plotting coverage also)
    OUTAGE_THRESH = 20

    # coverage fraction
    coverage_frac = (full_pdop_matrix < OUTAGE_THRESH).mean(axis=1)   # (N_users,)

    # mean over timesteps with valid coverage
    valid_pdop = np.where(full_pdop_matrix < OUTAGE_THRESH, full_pdop_matrix, np.nan)
    mean_pdop  = np.nanmean(valid_pdop, axis=1)                        # (N_users,)
    # Users with zero coverage get nan replaced with outage thresh
    mean_pdop  = np.nan_to_num(mean_pdop, nan=OUTAGE_THRESH)

    # reshape
    coverage_matrix = coverage_frac.reshape(LAT_STEPS, LON_STEPS)
    pdop_matrix     = mean_pdop.reshape(LAT_STEPS, LON_STEPS)

    plot_lons = np.where(lons < 0, lons + 360, lons)
    LON, LAT  = np.meshgrid(plot_lons, lats)

    # flatten for scatter
    lon_flat  = LON.flatten()
    lat_flat  = LAT.flatten()
    pdop_flat = pdop_matrix.flatten()
    cov_flat  = coverage_matrix.flatten()

    # plot
    fig, (ax_pdop, ax_cov) = plt.subplots(1, 2, figsize=(14, 5))

    # mean pdop
    sc1 = ax_pdop.scatter(lon_flat, lat_flat, c=pdop_flat, cmap='RdYlGn_r',
                        s=40, marker='s', linewidths=0, vmin=0.0, vmax=OUTAGE_THRESH)
    plt.colorbar(sc1, ax=ax_pdop, label='Mean PDOP (when covered)', extend='max')
    ax_pdop.set_title(f'Mean PDOP (Excluding Outages > {OUTAGE_THRESH}) — {scenario_name}')

    # coverage fraction
    sc2 = ax_cov.scatter(lon_flat, lat_flat, c=cov_flat,
                        vmin=0, vmax=1, cmap='RdYlGn',
                        s=40, marker='s', linewidths=0)
    plt.colorbar(sc2, ax=ax_cov, label='Coverage Fraction')
    ax_cov.set_title(f'Coverage Fraction (PDOP < {OUTAGE_THRESH}) — {scenario_name}')

    for name, (lat, lon) in POI_LOCATIONS.items():
        plot_lon = fix_plot_lon(lon)
        
        # Plot on PDOP map
        ax_pdop.scatter(plot_lon, lat, color='white', marker='*', s=150, edgecolors='black', zorder=10)
        ax_pdop.text(plot_lon + 3, lat, name, color='white', fontsize=9, 
                     path_effects=[path_effects.withStroke(linewidth=2, foreground='black')])
                     
        # Plot on Coverage map
        ax_cov.scatter(plot_lon, lat, color='white', marker='*', s=150, edgecolors='black', zorder=10)
        ax_cov.text(plot_lon + 3, lat, name, color='white', fontsize=9, 
                    path_effects=[path_effects.withStroke(linewidth=2, foreground='black')])

    # Shared axis formatting
    ticks      = np.linspace(LON_MIN, LON_MIN*2, 5)
    ticklabels = [f"{int(t) if t <= 180 else int(t - 360)}°" for t in ticks]
    for ax in (ax_pdop, ax_cov):
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.set_xticks(ticks);           ax.set_xticklabels(ticklabels)
        ax.set_yticks(np.linspace(LAT_MIN, LAT_MAX, 5))
        ax.grid(True, linestyle='--', alpha=0.4)

    plt.tight_layout()
    png_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".", "plots", f"{scenario_name}_heatmap.png")
    plt.savefig(png_path, dpi=300, bbox_inches='tight')
    print(f"Saved Farside Heatmap to {png_path}\n")
    plt.close(fig)

if __name__ == "__main__":
    main()