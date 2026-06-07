import numpy as np
import pandas as pd
import pickle
from numba import njit
from core.constants import LU, MU, SIM_STEPS, MOON_POS, EARTH_POS
from core.astro_math import check_earth_occlusion, calculate_cn0, calculate_pdop_cr3bp

# load orbits database for list of z-amplitudes
halo_orbits = pd.read_csv('./data/l2_full_halos.csv')
# filter by halo orbit stability to ensure under 5
#halo_orbits = halo_orbits[halo_orbits['stability'] < 5].reset_index(drop=True)
#halo_orbits = halo_orbits[halo_orbits['Signed_Z_km'].abs() >= 5000].reset_index(drop=True)

Z_AMPS_ARRAY = halo_orbits['Signed_Z_km'].to_numpy()
APOLUNES_ARRAY = halo_orbits['apolune_km'].to_numpy()
MAX_IDX = len(Z_AMPS_ARRAY) - 1

# load precomputed ephemerides
with open('./data/halo_ephemerides.pkl', 'rb') as f:
    orbits_dict = pickle.load(f)


def get_closest_orbit_idx(target_az):
    """Finds the index of the halo orbit with closest signed z-amplitude."""
    return int((halo_orbits['Signed_Z_km'] - target_az).abs().idxmin())

def get_orbit_trajectory(idx):
    """Retrieves the precomputed trajectory for a given orbit index."""
    return orbits_dict[idx]

@njit
def compute_grid_pdops_full(user_positions, num_planes, sats_per_plane, orbits, phases, el_mask_deg, cn0_filter_dbhz, p_tx_dbw, apolunes):
    """
    Simulates the entire constellation over time, evaluating all users simultaneously.
    Returns an array containing the 100th-percentile (Worst-Case) PDOP for each user.
    """
    N_users = user_positions.shape[0]
    #worst_case_pdops = np.zeros(N_users)
    pdop_matrix = np.full((N_users, SIM_STEPS), np.nan)
    n_sats = num_planes * sats_per_plane

    cn0_matrix = np.full((N_users, n_sats, SIM_STEPS), np.nan)
    el_matrix = np.full((N_users, n_sats, SIM_STEPS), np.nan)
    dist_matrix = np.full((N_users, n_sats, SIM_STEPS), np.nan)

    for t in range(SIM_STEPS):
        # Calculate active satellite states at this time step
        sat_positions = np.zeros((n_sats, 3))
        is_occluded = np.zeros(n_sats, dtype=np.bool_)

        for p in range(num_planes):
            # retrieve the orbit trajectory for this plane
            orb = orbits[p]
            L_i = orb.shape[0]
            shift = int((phases[p]) * L_i)

            for s in range(sats_per_plane):
                # Calculate the satellite index in the orbit trajectory
                sat_id = p * sats_per_plane + s
                shift_s = int(shift + s * (1.0 / sats_per_plane) * L_i)
                sat_pos = orb[(t + shift_s) % L_i, :3]

                sat_positions[sat_id] = sat_pos
                is_occluded[sat_id] = not check_earth_occlusion(sat_pos)
            
        # loop through users
        for u in range(N_users):
            user_pos = user_positions[u]

            # surface normal vector for this user
            normal_vec = (user_pos - MOON_POS)
            normal_vec = normal_vec / np.linalg.norm(normal_vec)

            # preallocate buffers
            visible_sats = np.zeros((n_sats, 3))
            visible_count = 0

            # filter active satellites by elevation mask and cn0
            for sat_id in range(n_sats):
                if is_occluded[sat_id]:
                    continue # Leave metrics as NaN
                
                sat_pos = sat_positions[sat_id]

                user_to_sat = sat_pos - user_pos
                dist_km = np.linalg.norm(user_to_sat) * LU
                user_to_sat = user_to_sat / (dist_km / LU)

                # calculate elevation angle
                sin_el = np.dot(user_to_sat, normal_vec)
                el_deg = np.degrees(np.arcsin(min(max(sin_el, -1.0), 1.0)))
                
                # calculate cn0
                # boresight angle
                sat_to_moon = MOON_POS - sat_pos
                sat_to_moon = sat_to_moon / np.linalg.norm(sat_to_moon)
                cos_theta = np.dot(sat_to_moon, -user_to_sat)
                theta_deg = np.degrees(np.arccos(min(max(cos_theta, -1.0), 1.0)))

                # calculate cn0
                plane_idx = sat_id // sats_per_plane
                apolune_dist_km = apolunes[plane_idx]
                cn0 = calculate_cn0(dist_km, apolune_dist_km, el_deg, theta_deg, p_tx_dbw)

                if el_deg >= el_mask_deg and cn0 >= cn0_filter_dbhz:
                    visible_sats[visible_count] = sat_pos
                    visible_count += 1
                
                el_matrix[u, sat_id, t] = el_deg
                cn0_matrix[u, sat_id, t] = cn0
                dist_matrix[u, sat_id, t] = dist_km

            # calculate pdop for this user at this time step
            current_pdop = calculate_pdop_cr3bp(visible_sats[:visible_count], user_pos)
            pdop_matrix[u, t] = current_pdop
            #if current_pdop > worst_case_pdops[u]:
            #    worst_case_pdops[u] = current_pdop

    # return the worst-case PDOP for each user for all time steps         
    return pdop_matrix, el_matrix, cn0_matrix, dist_matrix

def compute_grid_pdops(user_positions, *args, **kwargs):
    """
    Wrapper for backward compatibility. 
    Returns the Worst-Case (Max) PDOP per user.
    """
    pdop_matrix, _, _, _ = compute_grid_pdops_full(user_positions, *args, **kwargs)
    
    return np.max(pdop_matrix, axis=1)

# evaluator class for PSO
class ObjectiveEvaluator:
    """Callable class that evaluates the objective function for the PSO."""
    def __init__(self, num_sats, num_planes, p_tx_dbw, el_mask_deg, cn0_filter_dbhz, user_positions):
        self.num_sats = num_sats
        self.num_planes = num_planes
        self.p_tx_dbw = p_tx_dbw
        self.el_mask_deg = el_mask_deg
        self.cn0_filter_dbhz = cn0_filter_dbhz
        self.user_positions = np.array(user_positions, dtype=np.float64)


    def __call__(self, x):
        sats_per_plane = self.num_sats // self.num_planes
        
        # Extract PSO particle params
        # optimize on index not az
        orbit_indices = [int(round(x[i])) for i in range(self.num_planes)]
        phases = np.array([x[self.num_planes + i] for i in range(self.num_planes)], dtype=np.float64)
        apolunes_array = np.array([APOLUNES_ARRAY[idx] for idx in orbit_indices], dtype=np.float64)

        orbits_tuple = tuple(get_orbit_trajectory(idx) for idx in orbit_indices)


        # fxn to run the full constellation simulation and compute worst-case PDOPs for all users
        worst_case_pdops = compute_grid_pdops(
            self.user_positions, 
            self.num_planes, 
            sats_per_plane, 
            orbits_tuple, 
            phases, 
            self.el_mask_deg, 
            self.cn0_filter_dbhz, 
            self.p_tx_dbw,
            apolunes_array
        )

        # return the ? of the worst-case PDOPs across all users as the objective to minimize
        # return np.median(worst_case_pdops)
        # return np.percentile(worst_case_pdops, 95)

        ## mean capped PDOP
        capped_pdops = np.clip(worst_case_pdops, 0.0, 500.0)
        pdop_penalty = float(np.mean(capped_pdops))

        #pdop_penalty = np.mean(worst_case_pdops)

        return pdop_penalty
                        