"""
The physics of the two-body problem: the equation of motion and the two
quantities that should stay constant (energy and angular momentum).

The state vector y is always laid out as
    y = [x, y, z, vx, vy, vz]     (km and km/s, Earth-centred inertial frame)
"""

import numpy as np

from .constants import MU_EARTH


def gravity_accel(r, mu=MU_EARTH):
    """Acceleration from a point-mass Earth at position r (km) -> km/s^2.

    Newton's law of universal gravitation, written as the
    two-body equation of motion:

        r_ddot = - mu * r / |r|^3

        r      = position vector of the satellite from Earth's centre [km]
        |r|    = distance from Earth's centre [km]
        mu     = G * M_earth [km^3/s^2]

    The minus sign means the pull points back towards the centre of the Earth.
    Dividing by |r|^3 (not |r|^2) is because r/|r| is the unit vector,
    so mu/|r|^2 * (r/|r|) = mu*r/|r|^3.
    """
    r = np.asarray(r, dtype=float)
    r_norm = np.linalg.norm(r)
    return -mu * r / r_norm**3


def two_body_rhs(t, y, mu=MU_EARTH):
    """Right-hand side dy/dt for the integrators.

    solve_ivp (and my own RK4) want a function that takes the state and
    returns its time derivative. Splitting the 2nd-order ODE
    r_ddot = -mu r/|r|^3 into two 1st-order ones:

        d(r)/dt = v
        d(v)/dt = - mu * r / |r|^3

    t is unused (gravity doesn't depend on time) but the integrators expect it.
    """
    r = y[:3]  # first three entries are position
    v = y[3:]  # last three are velocity
    a = gravity_accel(r, mu)
    # stick velocity and acceleration back together into one 6-vector
    return np.concatenate((v, a))


def specific_energy(r, v, mu=MU_EARTH):
    """Specific orbital energy (energy per unit mass) in km^2/s^2.

    Specific orbital energy (the vis-viva energy integral):

        epsilon = v^2 / 2  -  mu / r

        v^2/2  = kinetic energy per kg
        -mu/r  = gravitational potential energy per kg

    For a closed (elliptical) orbit this is negative. With gravity only it
    must stay exactly constant, so any change is numerical error.

    Works on a single state (shape (3,)) or a whole trajectory
    (shape (N, 3)) at once.
    """
    r = np.asarray(r, dtype=float)
    v = np.asarray(v, dtype=float)
    r_norm = np.linalg.norm(r, axis=-1)
    v_sq = np.sum(v * v, axis=-1)  # v . v = |v|^2
    return 0.5 * v_sq - mu / r_norm


def angular_momentum(r, v):
    """Specific angular momentum vector h = r x v (km^2/s).

    Specific angular momentum:

        h = r x v

    Gravity is a central force (it always points along r), so it can't
    exert a torque about Earth's centre and h is conserved. h is
    perpendicular to the orbit plane, so a change in its direction would
    mean the orbit plane is drifting, which also shouldn't happen here.
    """
    return np.cross(r, v)


def relative_drift(values):
    """How far a "conserved" quantity has wandered from its starting value.

    Relative drift:

        drift(t) = | q(t) - q_0 | / | q_0 |

    This is exactly the C1 energy test with q = epsilon:
        | epsilon(t) - epsilon_0 | / | epsilon_0 |  <  1e-10
    """
    values = np.asarray(values, dtype=float)
    return np.abs(values - values[0]) / np.abs(values[0])
