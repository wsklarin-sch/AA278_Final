import numpy as np
import pandas as pd
import pickle
from tqdm import tqdm
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.cr3bp import propagate_orbit
from core.constants import LU, MOON_POS, R_MOON_NORM

# Define a safe altitude buffer (20 km) converted to normalized units
SAFE_ALT_NORM = 20.0 / LU

def precompute_ephemerides():
    print("Loading halo orbits...")
    df = pd.read_csv('./data/l2_full_halos.csv')
    df = df[df['stability'] < 50].reset_index(drop=True)
    df = df[df['Signed_Z_km'].abs() >= 5000].reset_index(drop=True)
    #df = df[df['x'] > 1.0].reset_index(drop=True) # filter NHROs

    ephemeris_dict = {}
    valid_indices = [] # Track orbits that survive all filters
    perilunes_km = []
    apolunes_km = []

    moon_pos_col = MOON_POS.reshape(3, 1)

    print(f"Propagating {len(df)} orbits...")
    for idx, row in tqdm(df.iterrows(), total=len(df)):
        state0 = [row['x'], row['y'], row['z'], row['vx'], row['vy'], row['vz']]
        # propagate the orbit for one period with a fine time step
        _, states = propagate_orbit(state0, (0, row['period']), dt=0.002)

        distances_norm = np.linalg.norm(states[:3, :] - moon_pos_col, axis=0)
        min_dist_norm = np.min(distances_norm)
        max_dist_norm = np.max(distances_norm)

        if min_dist_norm <= (R_MOON_NORM + SAFE_ALT_NORM):
            continue

        # This converts the dt=0.002 array back into a dt=0.01 array
        states_downsampled = states[:, ::5]

        # savev ephemeris as numpy array to the dict
        valid_indices.append(idx)
        perilunes_km.append(min_dist_norm * LU)
        apolunes_km.append(max_dist_norm * LU)
        ephemeris_dict[idx] = np.ascontiguousarray(states_downsampled.T)

    # save the dict to a pickle file
    print(f"Collision filtering kept {len(valid_indices)} out of {len(df)} orbits.")
    df_clean = df.loc[valid_indices].copy()
    df_clean['perilune_km'] = perilunes_km
    df_clean['apolune_km'] = apolunes_km

    # unroll orbits so goes south nhro --> south L2 --> north L2 --> north nhro
    south_branch = df_clean[df_clean['Signed_Z_km'] < 0].copy()
    south_branch = south_branch.sort_values('perilune_km', ascending=True)

    north_branch = df_clean[df_clean['Signed_Z_km'] > 0].copy()
    north_branch = north_branch.sort_values('perilune_km', ascending=False)

    df_clean = pd.concat([south_branch, north_branch])
    
    synced_ephemeris_dict = {}
    for new_idx, (old_idx, row) in enumerate(df_clean.iterrows()):
        synced_ephemeris_dict[new_idx] = ephemeris_dict[old_idx]

    df_clean = df_clean.reset_index(drop=True)
    df_clean.to_csv('./data/l2_full_halos.csv', index=False)

    print("Saving ephemerides to pickle...")
    with open('./data/halo_ephemerides.pkl', 'wb') as f:
        pickle.dump(synced_ephemeris_dict, f)
    
    print("Completed precomputation of ephemerides.")

if __name__ == "__main__":
    precompute_ephemerides()