import os
import sys
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.animation as animation

# Add core to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.constants import LU, MU, MOON_POS, R_MOON_KM

def draw_moon(ax):
    """Draws a to-scale Moon with an equator and grid"""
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

    # load halo data
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    halo_orbits = pd.read_csv(os.path.join(data_dir, 'l2_full_halos.csv'))
    #halo_orbits = halo_orbits[halo_orbits['stability'] < 5].reset_index(drop=True)
    #halo_orbits = halo_orbits[halo_orbits['Signed_Z_km'].abs() >= 5000].reset_index(drop=True)
    #halo_orbits = halo_orbits[halo_orbits['x'] > 1.0].reset_index(drop=True)

    with open(os.path.join(data_dir, 'halo_ephemerides.pkl'), 'rb') as f:
        orbits_dict = pickle.load(f)

    # color based on z-amplitude
    z_amps = halo_orbits['Signed_Z_km'].values
    norm = plt.Normalize(vmin=z_amps.min(), vmax=z_amps.max())
    cmap = cm.coolwarm

    # figure 1 - full L2 halo family
    fig1 = plt.figure(figsize=(10, 8))
    ax1 = fig1.add_subplot(111, projection='3d')
    for idx, row in halo_orbits.iloc[::5].iterrows():
        # Get trajectory and convert from CR3BP normalized to Moon-centered km
        traj_norm = orbits_dict[idx]
        traj_km = (traj_norm[:, :3] - MOON_POS) * LU
        
        color = cmap(norm(row['Signed_Z_km']))
        ax1.plot(traj_km[:, 0], traj_km[:, 1], traj_km[:, 2], color=color, alpha=0.4, linewidth=0.8)

    draw_moon(ax1)

    # viewing params
    max_range = 80000
    ax1.set_xlim([-max_range, max_range])
    ax1.set_ylim([-max_range, max_range])
    ax1.set_zlim([-max_range, max_range])

    # add colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig1.colorbar(sm, ax=ax1, shrink=0.7, pad=0.1)
    cbar.set_label('Z-Amplitude ($A_z$) [km]', fontsize=12, rotation=270, labelpad=20)

    ax1.legend(loc='upper left', fontsize=12, frameon=False)

    print("Generating GIF 1...")
    save_rot_gif(fig1, ax1, "halofamily.gif", elev=-20, fps=30)

    # figure 2 - 3 types of halos
    fig2 = plt.figure(figsize=(10, 8))
    ax2 = fig2.add_subplot(111, projection='3d')
    idx_north = (halo_orbits['Signed_Z_km'] - 75000).abs().idxmin()
    idx_south = (halo_orbits['Signed_Z_km'] - (-75000)).abs().idxmin()
    idx_planar = halo_orbits['Signed_Z_km'].abs().idxmin() # Closest to 0

    examples = [
        (idx_north, "Northern Halo (+75k km)", "#ff6b6b"), # Pastel Red
        (idx_south, "Southern Halo (-75k km)", "#4ecdc4"), # Pastel Teal
        (idx_planar, "Near-Planar Halo (~0 km)", "#ffe66d") # Pastel Yellow
    ]

    for idx, label, color in examples:
        traj_km = (orbits_dict[idx][:, :3] - MOON_POS) * LU
        ax2.plot(traj_km[:, 0], traj_km[:, 1], traj_km[:, 2], color=color, linewidth=3, label=label)

    draw_moon(ax2)

    ax2.legend(loc='upper left', fontsize=12, frameon=False)

    # viewing params
    max_range = 80000
    ax2.set_xlim([-max_range, max_range])
    ax2.set_ylim([-max_range, max_range])
    ax2.set_zlim([-max_range, max_range])

    print("Generating GIF 2...")
    save_rot_gif(fig2, ax2, "3halo.gif", elev=-20, fps=30)


if __name__ == "__main__":
    main()

