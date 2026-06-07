""" utils file """

import numpy as np
from core.constants import R_MOON_NORM, MU

def  calculate_user_position_cr3bp(lat_deg, lon_deg):
    """
    Maps lunar surface coordinates (Lat, Lon) to Synodic CR3BP coordinates.
    
    lat_deg: Latitude in degrees
    lon_deg: Longitude in degrees (Prime meridian 0 is Earth-facing side)
    """
    lat_rad = np.radians(lat_deg)
    lon_rad = np.radians(lon_deg)

    # moon center
    moon_center = np.array([1 - MU, 0, 0])

    # local coordinates relative to moon surface
    x_local = -R_MOON_NORM * np.cos(lat_rad) * np.cos(lon_rad)
    y_local = R_MOON_NORM * np.cos(lat_rad) * np.sin(lon_rad)
    z_local = R_MOON_NORM * np.sin(lat_rad)

    # add moon center offset to get synodic coordinates
    user_position = moon_center + np.array([x_local, y_local, z_local])
    return user_position