import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import interp1d
import matplotlib as mpl
import matplotlib.pyplot as plt

rcparams = {
           "savefig.bbox" : "tight",
           "agg.path.chunksize" : 10000,
           "font.family" : "serif",
           "font.size" : 22,
           "legend.fontsize" : 16,
           "legend.loc" : "upper right",
           "mathtext.fontset" : "stix",
           "text.usetex" : True,

           # Set x axis
           "xtick.direction" : "in",
           "xtick.major.size" : 6,
           "xtick.major.width" : 1,
           "xtick.minor.size" : 3,
           "xtick.minor.width" : 1,
           "xtick.minor.visible" : True,
           "xtick.top" : True,

           # Set y axis
           "ytick.direction" : "in",
           "ytick.major.size" : 6,
           "ytick.major.width" : 1,
           "ytick.minor.size" : 3,
           "ytick.minor.width" : 1,
           "ytick.minor.visible" : True,
           "ytick.right" : True,

           # Set line widths
           "axes.linewidth" : 0.5,
           "grid.linewidth" : 0.5,
           "lines.linewidth" : 1.,

           # Grid lines
           "axes.grid" : True,
           "axes.axisbelow" : True,
           "grid.linestyle" : "--",
           "grid.color" : "k",
           "grid.alpha" : 0.5,
           "grid.linewidth" : 0.5,

           # Legend
           "legend.frameon" : True,
           "legend.framealpha" : 1.0,
           "legend.fancybox" : True,
           "legend.numpoints" : 1,

           # Fontsizes
           "xtick.labelsize" : 16,
           "ytick.labelsize" : 16,
           "legend.fontsize" : 16,
           "legend.title_fontsize" : 16,
           "axes.titlesize" : 16,
           "axes.labelsize" : 16,
           }

mpl.rcParams.update(rcparams)

def acceleration(x, y, vx, vy, m1, m2, q1, q2):
    # constants
    M = m1 + m2
    mu = m1*m2/M
    c = 137.036

    r = np.sqrt(x**2 + y**2)

    # avoid singularity
    if r < 1e-12:
        return 0.0, 0.0

    # velocities
    v2 = vx**2 + vy**2
    rdv = x*vx + y*vy

    # -------------------------
    # A, B, C (your definitions)
    # -------------------------

    Ax = mu * (
        1
        - (q1*q2)/(2*M*c**2*r) * (1 + x/r**2)
        + (1/(2*c**2))*(1 - 3*mu/M)*(3*vx**2 + vy**2)
    )

    Bx = mu * (
        -(q1*q2)/(2*M*c**2*r) * (y/r**2)
        + (1/c**2)*(1 - 3*mu/M)*vx*vy
    )

    Cx = (
        -(q1*q2)*x/r**3
        + (mu*q1*q2)/(2*M*c**2*r**3) * (
            3*(rdv**2)*x/r**2
            + 2*(rdv)*vx
            - 3*v2*x
        )
    )

    Ay = mu * (
        1
        - (q1*q2)/(2*M*c**2*r) * (1 + y/r**2)
        + (1/(2*c**2))*(1 - 3*mu/M)*(3*vy**2 + vx**2)
    )

    By = mu * (
        -(q1*q2)/(2*M*c**2*r) * (x/r**2)
        + (1/c**2)*(1 - 3*mu/M)*vx*vy
    )

    Cy = (
        -(q1*q2)*y/r**3
        + (mu*q1*q2)/(2*M*c**2*r**3) * (
            3*(rdv**2)*y/r**2
            + 2*(rdv)*vy
            - 3*v2*y
        )
    )

    # -------------------------
    # matrix system:
    # Ax a_x + Bx a_y = -Cx
    # By a_x + Ay a_y = -Cy (symmetry)
    # -------------------------

    det = Ax*Ay - Bx*By

    ax = (-Ay * Cx + Bx * Cy) / det
    ay = (By * Cx - Ax * Cy) / det

    return ax, ay

def rhs(t, state, m1, m2, q1, q2):
    x, y, vx, vy = state

    ax, ay = acceleration(x, y, vx, vy, m1, m2, q1, q2)

    return [vx, vy, ax, ay]

def simulate(m1, m2, q1, q2,
             x0, y0, vx0, vy0,
             t_max, dt):

    t_eval = np.arange(0, t_max, dt)

    state0 = [x0, y0, vx0, vy0]

    sol = solve_ivp(
        rhs,
        (0, t_max),
        state0,
        t_eval=t_eval,
        args=(m1, m2, q1, q2),
        method='RK45'
    )

    x = sol.y[0]
    y = sol.y[1]
    vx = sol.y[2]
    vy = sol.y[3]

    return t_eval, x, y, vx, vy

def plot_orbit(x, y, m1=None, m2=None):
    """
    Plots the trajectory in the xy-plane.
    
    Parameters:
    - x, y : arrays from simulation
    - m1, m2 : optional, only for title labeling
    """

    plt.figure(figsize=(6, 6))

    # orbit
    plt.plot(x, y, color='black')

    # origin (force center of interaction)
    plt.scatter([0], [0], color='black')

    # equal aspect ratio (CRITICAL for orbits)
    plt.gca().set_aspect('equal', adjustable='box')

    # labels
    plt.xlabel("x")
    plt.ylabel("y")

    # title
    if m1 is not None and m2 is not None:
        plt.title(f"Relativistic 2-body orbit (m1={m1}, m2={m2})")
    else:
        plt.title("Relativistic 2-body orbit (RK45)")

    plt.grid(True)

def simulate_verlet(m1, m2, q1, q2,
                    x0, y0, vx0, vy0,
                    t_max, dt):

    n_steps = int(t_max / dt)

    # state variables
    x, y = x0, y0
    vx, vy = vx0, vy0

    # storage
    ts  = np.zeros(n_steps)

    xs  = np.zeros(n_steps)
    ys  = np.zeros(n_steps)

    vxs = np.zeros(n_steps)
    vys = np.zeros(n_steps)

    # initial acceleration
    ax, ay = acceleration(x, y, vx, vy, m1, m2, q1, q2)

    for i in range(n_steps):

        # current time
        ts[i] = i * dt

        # store state
        xs[i] = x
        ys[i] = y

        vxs[i] = vx
        vys[i] = vy

        # ------------------------------------------
        # Half-step velocity update
        # ------------------------------------------

        vx_half = vx + 0.5 * dt * ax
        vy_half = vy + 0.5 * dt * ay

        # ------------------------------------------
        # Position update
        # ------------------------------------------

        x_new = x + dt * vx_half
        y_new = y + dt * vy_half

        # ------------------------------------------
        # New acceleration
        # ------------------------------------------

        ax_new, ay_new = acceleration(
            x_new, y_new,
            vx_half, vy_half,
            m1, m2, q1, q2
        )

        # ------------------------------------------
        # Full velocity update
        # ------------------------------------------

        vx_new = vx_half + 0.5 * dt * ax_new
        vy_new = vy_half + 0.5 * dt * ay_new

        # update state
        x, y = x_new, y_new
        vx, vy = vx_new, vy_new

        ax, ay = ax_new, ay_new

    return ts, xs, ys, vxs, vys

def plot_orbit_verlet(x, y):
    plt.figure(figsize=(6,6))
    plt.plot(x, y, color='black')
    plt.scatter([0], [0], color='black')
    plt.gca().set_aspect('equal', adjustable='box')
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Orbit (Velocity-Verlet)")
    plt.grid(True)

def compute_precession(x, y, min_distance_separation=50):
    """
    Computes perihelion precession from an orbit.

    Parameters:
    - x, y : trajectory arrays
    - min_distance_separation : avoids detecting multiple points per orbit

    Returns:
    - angles : perihelion angles (rad)
    - precession_per_orbit : list of Δθ between successive perihelia
    """

    x = np.asarray(x)
    y = np.asarray(y)

    r = np.sqrt(x**2 + y**2)

    perihelion_indices = []

    # detect local minima in r(t)
    for i in range(1, len(r)-1):
        if r[i] < r[i-1] and r[i] < r[i+1]:
            if len(perihelion_indices) == 0:
                perihelion_indices.append(i)
            else:
                # enforce separation to avoid noise / multiple detections
                if i - perihelion_indices[-1] > min_distance_separation:
                    perihelion_indices.append(i)

    # compute angles at perihelion
    angles = []
    for i in perihelion_indices:
        theta = np.arctan2(y[i], x[i])
        angles.append(theta)

    angles = np.unwrap(np.array(angles))

    # compute precession per orbit
    precession = np.diff(angles)

    return angles, precession

import numpy as np

def compute_precession_theta(t, x, y):
    """
    Precession from continuous angular evolution θ(t).
    
    Returns:
    - theta (unwrapped)
    - omega_eff (instantaneous angular velocity)
    - precession_rate (fit slope)
    """

    x = np.asarray(x)
    y = np.asarray(y)
    t = np.asarray(t)

    # angle
    theta = np.arctan2(y, x)
    theta = np.unwrap(theta)

    # angular velocity
    omega = np.gradient(theta, t)

    # linear fit for secular drift
    slope, intercept = np.polyfit(t, theta, 1)

    return theta, omega, slope

def plot_precession(precession):
    import matplotlib.pyplot as plt

    plt.figure()
    plt.scatter(range(len(precession)), precession, color='black')
    plt.xlabel("Orbit number")
    plt.ylabel(r"$\Delta\theta$ (rad)")
    plt.title("Perihelion precession per orbit")
    plt.grid(True)

def reconstruct_time(N, dt):
    return np.arange(N) * dt

def plot_theta(t, theta):
    """
    Computes and plots unwrapped angle θ(t).
    """

    plt.figure()
    plt.plot(t, theta, color='black')
    plt.xlabel("t")
    plt.ylabel(r"$\theta(t)$")
    plt.title("Angular evolution")
    plt.grid(True)

    return theta

def plot_omega(t, omega):

    plt.figure()
    plt.plot(t, omega, color='black')
    plt.xlabel("t")
    plt.ylabel(r"$\dot{\theta}(t)$")
    plt.title("Angular velocity")
    plt.grid(True)

    return omega



# --------------------------------------------------
# Non-relativistic Coulomb acceleration
# --------------------------------------------------

def acceleration_nr(x, y, m1, m2, q1, q2):

    mu = (m1 * m2) / (m1 + m2)

    r = np.sqrt(x**2 + y**2)

    factor = (q1 * q2) / (mu * r**3)

    ax = factor * x
    ay = factor * y

    return ax, ay


# --------------------------------------------------
# Velocity Verlet integrator (unperturbed system)
# --------------------------------------------------

def simulate_verlet_nr(m1, m2, q1, q2,
                       x0, y0, vx0, vy0,
                       t_max, dt):

    n_steps = int(t_max / dt)

    # state variables
    x, y = x0, y0
    vx, vy = vx0, vy0

    # storage
    xs = np.zeros(n_steps)
    ys = np.zeros(n_steps)

    vxs = np.zeros(n_steps)
    vys = np.zeros(n_steps)

    ts = np.zeros(n_steps)

    # initial acceleration
    ax, ay = acceleration_nr(x, y, m1, m2, q1, q2)

    for i in range(n_steps):

        # store state
        xs[i] = x
        ys[i] = y

        vxs[i] = vx
        vys[i] = vy

        ts[i] = i * dt

        # ------------------------------------------
        # Half-step velocity update
        # ------------------------------------------

        vx_half = vx + 0.5 * dt * ax
        vy_half = vy + 0.5 * dt * ay

        # ------------------------------------------
        # Position update
        # ------------------------------------------

        x_new = x + dt * vx_half
        y_new = y + dt * vy_half

        # ------------------------------------------
        # New acceleration
        # ------------------------------------------

        ax_new, ay_new = acceleration_nr(
            x_new, y_new,
            m1, m2, q1, q2
        )

        # ------------------------------------------
        # Full velocity update
        # ------------------------------------------

        vx_new = vx_half + 0.5 * dt * ax_new
        vy_new = vy_half + 0.5 * dt * ay_new

        # update state
        x, y = x_new, y_new
        vx, vy = vx_new, vy_new

        ax, ay = ax_new, ay_new

    return ts, xs, ys, vxs, vys

def plot_orbit_verlet_nr(x, y):

    plt.figure(figsize=(6, 6))

    # trajectory
    plt.plot(x, y, color='black')

    # proton at origin
    plt.scatter([0], [0], color='black', s=50)

    plt.gca().set_aspect('equal', adjustable='box')

    plt.xlabel(r"$x$")
    plt.ylabel(r"$y$")

    plt.title("Non-Relativistic Coulomb Orbit")

    plt.grid(True)

def plot_delta_r(ts_rel, xs_rel, ys_rel,
                 ts_nr, xs_nr, ys_nr):

    # ------------------------------------------
    # Build interpolation functions for NR orbit
    # ------------------------------------------

    fx_nr = interp1d(ts_nr, xs_nr, kind='cubic', fill_value="extrapolate")
    fy_nr = interp1d(ts_nr, ys_nr, kind='cubic', fill_value="extrapolate")

    # ------------------------------------------
    # Evaluate NR orbit on relativistic time grid
    # ------------------------------------------

    x_nr_interp = fx_nr(ts_rel)
    y_nr_interp = fy_nr(ts_rel)

    # ------------------------------------------
    # Compute Δr(t)
    # ------------------------------------------

    delta_r = np.sqrt(
        (xs_rel - x_nr_interp)**2 +
        (ys_rel - y_nr_interp)**2
    )

    # ------------------------------------------
    # Plot
    # ------------------------------------------

    plt.figure(figsize=(6, 6))

    plt.plot(ts_rel, delta_r, color='black')

    plt.xlabel("t")
    plt.ylabel(r"$\Delta r(t)$")
    plt.title("Deviation between Relativistic and NR Orbits")

    plt.grid(True)

    return ts_rel, delta_r