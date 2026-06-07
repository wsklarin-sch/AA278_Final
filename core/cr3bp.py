import numpy as np
from scipy.integrate import solve_ivp
from numba import njit

# Earth-Moon mass parameter
MU = 0.0121505856

@njit
def cr3bp_equations(t, state, mu=MU):
    """
    Computes the state derivatives for the CR3BP.
    State vector: [x, y, z, vx, vy, vz]
    Returns: [vx, vy, vz, ax, ay, az]
    """
    x, y, z, vx, vy, vz = state

    # Distances to the primary bodies
    d1 = np.sqrt((x + MU)**2 + y**2 + z**2) # earth
    d2 = np.sqrt((x - (1 - MU))**2 + y**2 + z**2) # moon

    # Partial derivatives of the the pseudo-potential U
    U_x = x - ((1 - mu) * (x + mu) / d1**3) - (mu * (x - 1 + mu) / d2**3)
    U_y = y - ((1 - mu) * y / d1**3) - (mu * y / d2**3)
    U_z =   - ((1 - mu) * z / d1**3) - (mu * z / d2**3)

    # accelerations
    ax = 2 * vy + U_x
    ay = -2 * vx + U_y
    az = U_z

    return [vx, vy, vz, ax, ay, az]

def propagate_orbit(state0, tspan, dt=0.001, mu=MU):
    """
    Propagates an initial state through the CR3BP field.
    Returns the time array and state history array.
    """
    num_steps = int(np.ceil((tspan[1] - tspan[0]) / dt)) + 1
    t_eval = np.linspace(tspan[0], tspan[1], num_steps)

    sol = solve_ivp(
        fun=cr3bp_equations,
        t_span=tspan,
        y0=state0,
        t_eval=t_eval,
        method='Radau',
        rtol=1e-13,
        atol=1e-13,
        args=(mu,)
    )
    return sol.t, sol.y