import numpy as np
from numba import njit
from core.constants import MU, LU, EARTH_POS, MOON_POS, LCNS_ANGLES, LCNS_GAINS, C_KM_S, R_MOON_KM, RECEIVER_ANGLES, RECEIVER_GAINS

@njit
def check_earth_occlusion(sat_pos):
    """Returns True if the line of sight to Earth is clear. False if the Moon blocks it."""
    los = sat_pos - EARTH_POS
    dist_earth_to_sat = np.linalg.norm(los)
    los_unit = los / dist_earth_to_sat

    moon_vec = MOON_POS - EARTH_POS
    proj_length = np.dot(moon_vec, los_unit)

    # The closest point must lie BETWEEN the Earth and the Satellite
    if proj_length > 0 and proj_length < dist_earth_to_sat:
        closest_point = EARTH_POS + proj_length * los_unit
        dist_to_moon_center = np.linalg.norm(closest_point - MOON_POS)
        
        # If that closest point intersects the Moon's radius, signal is blocked
        if dist_to_moon_center < (1737.4 / LU):
            return False  # Occluded by the Moon
            
    return True  # Clear line of sight

@njit
def get_atenna_gain(theta_deg, alpha):
    """Interpolates antenna gain based on formula from Iiyama 2025."""
    scaled_theta = theta_deg / alpha
    if scaled_theta > 90.0:
        return -200.0
    return np.interp(scaled_theta, LCNS_ANGLES, LCNS_GAINS)

@njit
def calculate_alpha(apolune_distance_km):
    ref_apolune_km = 9750.0 * (1.0 + 0.6383) 
    reference = np.arctan(R_MOON_KM / ref_apolune_km)
    current = np.arctan(R_MOON_KM / apolune_distance_km)
    return current / reference

@njit
def get_receiver_gain(el_deg):
    """Calculates receiver gain based on Melman 2022"""
    zenith_deg = 90.0 - el_deg
    # if zenith_deg > 90.0 or zenith_deg < 0.0:
    #     return -200.0
    return np.interp(zenith_deg, RECEIVER_ANGLES, RECEIVER_GAINS)


@njit
def calculate_cn0(dist_km, apolune_dist_km, el_deg, theta_deg, p_tx_dbw):
    """Calculates C/N0 in dB-Hz."""
    f = 2483.5e6 # S-band

    # atenna and receiver gain
    alpha = calculate_alpha(apolune_dist_km)
    gtx = get_atenna_gain(theta_deg, alpha) # off-boresight transmitter angle
    grx = get_receiver_gain(el_deg) # zenith angle = off-boresight angle of receiver

    # Free-space path loss
    fspl_db = 20 * np.log10(dist_km) + 20 * np.log10(f) + 20.0 * np.log10((4.0 * np.pi) / C_KM_S)

    # temperature noise
    kb =  1.38e-23 # boltzman constant in J/K
    t_sys_dbk = 10 * np.log10(432.0*kb) # System noise temperature in dBK

    # Received power in dBW
    Lt = 1 # cable loss = 1 dB
    Cn0 = p_tx_dbw + gtx + grx - Lt - fspl_db - t_sys_dbk

    return Cn0

@njit
def calculate_pdop_cr3bp(visible_sats, user_pos):
    """Computes PDOP for a given time step. Returns 1e5 if < 4 sats."""
    n_sats = visible_sats.shape[0]
    if n_sats < 4:
        return 100000.0 * (4 - n_sats)  # Penalize heavily for fewer than 4 satellites
    
    # build G matrix
    # The first 3 columns are the LOS unit vectors
    # The 4th column represents the clock bias (1.0)
    G = np.ones((n_sats, 4))
    for i in range(n_sats):
        los_vec = visible_sats[i] - user_pos
        G[i, 0] = los_vec[0] / np.linalg.norm(los_vec)
        G[i, 1] = los_vec[1] / np.linalg.norm(los_vec)
        G[i, 2] = los_vec[2] / np.linalg.norm(los_vec)

    # calulate H and pdop
    gtg = np.dot(G.T, G)
    try:
        H = np.linalg.inv(gtg)
    except:
        return 100000.0
    trace = H[0, 0] + H[1, 1] + H[2, 2]
    if trace < 0:
        return 100000.0
    return np.sqrt(trace)

    
