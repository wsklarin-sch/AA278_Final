"""
constants.py
Single source of truth for all physical and simulation constants.
"""
import numpy as np

# --- Physical Constants ---
C_KM_S = 299792.458               # Speed of light in km/s
MU = 0.012150585609624            # Earth-Moon mass parameter
LU = 389703.0                     # CR3BP Length Unit in km
R_MOON_KM = 1737.4                # Lunar radius in km
R_MOON_NORM = R_MOON_KM / LU      # Normalized lunar radius

EARTH_POS = np.array([-MU, 0.0, 0.0])
MOON_POS = np.array([1.0 - MU, 0.0, 0.0])

# --- Simulation Defaults ---
SIM_STEPS = 2100          # number of time steps to simulate in cr3bp 8400 = 1 true earth year with dt=0.01
DEFAULT_CN0_THRESHOLD = 30.0      # dB-Hz
DEFAULT_EL_MASK_DEG = 10.0        # Degrees
P_TX_DBW = 15.0

# --- Antenna Patterns (Melman 2022 Digitized) ---
LCNS_ANGLES = np.array([
    0, 5, 10, 15, 20, 25, 27, 29, 31, 32, 33, 34, 35, 37, 40,
    45, 50, 55, 60, 65, 70, 75, 80, 82, 84, 85, 86, 87, 88, 89, 90
], dtype=float)

LCNS_GAINS = np.array([
    15.0, 14.0, 12.0, 10.0, 8.0, 2.0, -5.0, -13.0, -21.0, -24.0, 
    -25.0, -21.0, -14.0, -5.0, 0.0, 3.0, 4.0, 5.0, 5.0, 4.5, 3.0, 
    0.0, -5.0, -10.0, -16.0, -20.0, -24.0, -27.0, -30.0, -33.0, -35.0
], dtype=float)

RECEIVER_ANGLES = np.array([
     0,   5,  10,  15,  20,  25,  30,  35,  40,  45,
    50,  55,  60,  65,  70,  75,  80,  85,  90,
], dtype=float)

RECEIVER_GAINS = np.array([
     6.1,  6.1,  5.8,  5.5,  5.0,  4.2,  3.5,  2.7,  1.9,  0.8,
    -0.5, -1.8, -3.2, -4.9, -6.5, -7.9, -9.0, -10.0, -10.5,
], dtype=float)