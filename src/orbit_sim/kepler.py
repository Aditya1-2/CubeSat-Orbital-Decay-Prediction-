"""
Analytic (exact) two-body solution, used as the "answer key" for the
numerical integrators.

For gravity only, the orbit is a fixed ellipse and the only thing that
changes with time is where the satellite is on it. That position comes
from Kepler's equation, which I solve with Newton's method. Comparing an
integrator's final position to this tells me how much error the
integrator has built up.

Angles are in radians. Orbital elements are passed around as a dict:
    a     semi-major axis [km]
    e     eccentricity [-]
    i     inclination
    raan  right ascension of the ascending node (Omega)
    argp  argument of perigee (omega)
    nu    true anomaly

Limitation: the element conversions break down for exactly circular
(e = 0) or exactly equatorial (i = 0) orbits because omega / Omega are
undefined there. My test orbit has e = 0.001 and i = 51.6 deg so it's fine,
but this is worth remembering for later.
"""

import numpy as np

from .constants import MU_EARTH


def mean_motion(a, mu=MU_EARTH):
    """Mean motion n in rad/s.

    Kepler's third law, written as mean motion:

        n = sqrt( mu / a^3 )

    n is the average angular rate around the orbit.
    """
    return np.sqrt(mu / a**3)


def orbital_period(a, mu=MU_EARTH):
    """Orbital period in seconds.

    Kepler's third law:

        T = 2 * pi * sqrt( a^3 / mu )
    """
    return 2.0 * np.pi * np.sqrt(a**3 / mu)


def solve_kepler(M, e, tol=1e-15, max_iter=50):
    """Solve Kepler's equation for the eccentric anomaly E.

    Kepler's equation:

        M = E - e * sin(E)

        M = mean anomaly (grows linearly in time, M = M0 + n t)
        E = eccentric anomaly (what we want)
        e = eccentricity

    There's no closed-form solution for E, so I use Newton-Raphson on
    f(E) = E - e sin(E) - M, whose derivative is f'(E) = 1 - e cos(E):

        E_{k+1} = E_k - ( E_k - e sin(E_k) - M ) / ( 1 - e cos(E_k) )

    For small e, starting from E = M is already very close and it
    converges in 2-3 iterations.
    """
    # wrap M into [0, 2pi) so the starting guess is sensible after many orbits
    M = np.mod(M, 2.0 * np.pi)
    # starting guess: for near-circular orbits E is almost equal to M.
    # for very eccentric orbits starting from pi is safer.
    E = M if e < 0.8 else np.pi
    for _ in range(max_iter):
        f = E - e * np.sin(E) - M      # how far off Kepler's equation we are
        f_prime = 1.0 - e * np.cos(E)  # slope of f
        dE = f / f_prime               # Newton step
        E = E - dE
        if abs(dE) < tol:
            break
    return E


def eccentric_to_true(E, e):
    """Eccentric anomaly E -> true anomaly nu.

    Half-angle relation between eccentric and true anomaly:

        tan(nu / 2) = sqrt( (1 + e) / (1 - e) ) * tan(E / 2)

    I use arctan2 on the sin/cos form so the angle lands in the right
    quadrant (plain arctan would only give -90..90 degrees):
        sin(nu) ~ sqrt(1 - e^2) sin(E),   cos(nu) ~ cos(E) - e
    """
    return 2.0 * np.arctan2(np.sqrt(1.0 + e) * np.sin(E / 2.0),
                            np.sqrt(1.0 - e) * np.cos(E / 2.0))


def true_to_eccentric(nu, e):
    """True anomaly nu -> eccentric anomaly E (the inverse of the above).

        tan(E / 2) = sqrt( (1 - e) / (1 + e) ) * tan(nu / 2)
    """
    return 2.0 * np.arctan2(np.sqrt(1.0 - e) * np.sin(nu / 2.0),
                            np.sqrt(1.0 + e) * np.cos(nu / 2.0))


def _rot1(angle):
    """Rotation matrix about the x-axis, R1(angle)."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1.0, 0.0, 0.0],
                     [0.0,   c,   s],
                     [0.0,  -s,   c]])


def _rot3(angle):
    """Rotation matrix about the z-axis, R3(angle)."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[  c,   s, 0.0],
                     [ -s,   c, 0.0],
                     [0.0, 0.0, 1.0]])


def elements_to_state(el, mu=MU_EARTH):
    """Classical orbital elements -> position and velocity (ECI, km & km/s).

    Step 1: position and velocity in the perifocal (PQW) frame, where the
    orbit lies in the x-y plane and x points at perigee.

    Orbit equation (conic section in polar form):

        r = p / (1 + e cos(nu)),     with semi-latus rectum p = a (1 - e^2)

    Perifocal position and velocity:

        r_pqw = [ r cos(nu),  r sin(nu), 0 ]
        v_pqw = sqrt(mu / p) * [ -sin(nu),  e + cos(nu), 0 ]

    Step 2: rotate into the Earth-centred inertial frame with the
    3-1-3 Euler rotation (perifocal -> ECI):

        Q = R3(-Omega) * R1(-i) * R3(-omega)
        r_eci = Q r_pqw,   v_eci = Q v_pqw
    """
    a, e, i = el["a"], el["e"], el["i"]
    raan, argp, nu = el["raan"], el["argp"], el["nu"]

    p = a * (1.0 - e**2)               # semi-latus rectum
    r_mag = p / (1.0 + e * np.cos(nu))  # orbit equation

    r_pqw = np.array([r_mag * np.cos(nu), r_mag * np.sin(nu), 0.0])
    v_pqw = np.sqrt(mu / p) * np.array([-np.sin(nu), e + np.cos(nu), 0.0])

    # rotation from perifocal to inertial
    Q = _rot3(-raan) @ _rot1(-i) @ _rot3(-argp)
    return Q @ r_pqw, Q @ v_pqw


def state_to_elements(r, v, mu=MU_EARTH):
    """Position and velocity (ECI) -> classical orbital elements.

    The steps, each one a standard textbook relation:
    """
    r = np.asarray(r, dtype=float)
    v = np.asarray(v, dtype=float)
    r_mag = np.linalg.norm(r)
    v_mag = np.linalg.norm(v)

    # Specific angular momentum: h = r x v
    h = np.cross(r, v)
    h_mag = np.linalg.norm(h)

    # Node vector (points to the ascending node): N = k_hat x h
    N = np.cross([0.0, 0.0, 1.0], h)
    N_mag = np.linalg.norm(N)

    # Eccentricity vector (points towards perigee):
    #     e_vec = (v x h) / mu  -  r / |r|
    e_vec = np.cross(v, h) / mu - r / r_mag
    e = np.linalg.norm(e_vec)

    # Specific orbital energy, then semi-major axis from the
    # vis-viva equation  v^2 = mu (2/r - 1/a)  which rearranges to
    #     epsilon = v^2/2 - mu/r = -mu / (2a)   =>   a = -mu / (2 epsilon)
    energy = 0.5 * v_mag**2 - mu / r_mag
    a = -mu / (2.0 * energy)

    # Inclination: angle between h and the z axis
    #     cos(i) = h_z / |h|
    i = np.arccos(h[2] / h_mag)

    # Right ascension of the ascending node:
    #     cos(Omega) = N_x / |N|,   flip to 2pi - Omega if N_y < 0
    raan = np.arccos(np.clip(N[0] / N_mag, -1.0, 1.0))
    if N[1] < 0:
        raan = 2.0 * np.pi - raan

    # Argument of perigee: angle from the node to perigee
    #     cos(omega) = (N . e_vec) / (|N| e),   flip if e_z < 0
    argp = np.arccos(np.clip(np.dot(N, e_vec) / (N_mag * e), -1.0, 1.0))
    if e_vec[2] < 0:
        argp = 2.0 * np.pi - argp

    # True anomaly: angle from perigee to the satellite
    #     cos(nu) = (e_vec . r) / (e |r|),   flip if r . v < 0 (moving inwards)
    nu = np.arccos(np.clip(np.dot(e_vec, r) / (e * r_mag), -1.0, 1.0))
    if np.dot(r, v) < 0:
        nu = 2.0 * np.pi - nu

    return {"a": a, "e": e, "i": i, "raan": raan, "argp": argp, "nu": nu}


def kepler_propagate(r0, v0, t, mu=MU_EARTH):
    """Exact two-body position and velocity a time t after (r0, v0).

    1. turn the starting state into orbital elements
    2. convert the starting true anomaly to mean anomaly:
           E0 from nu0,  then Kepler's equation  M0 = E0 - e sin(E0)
    3. move the mean anomaly forward (it grows linearly in time):
           M(t) = M0 + n t,    n = sqrt(mu / a^3)
    4. solve Kepler's equation for E(t), then get nu(t)
    5. turn the elements back into a state vector

    a, e, i, Omega and omega never change in the two-body problem,
    only nu does. That's what makes this solution exact.
    """
    el = state_to_elements(r0, v0, mu)
    e = el["e"]

    E0 = true_to_eccentric(el["nu"], e)
    M0 = E0 - e * np.sin(E0)                  # Kepler's equation
    M = M0 + mean_motion(el["a"], mu) * t     # mean anomaly at time t

    E = solve_kepler(M, e)
    el_t = dict(el)                           # copy, then update only nu
    el_t["nu"] = eccentric_to_true(E, e)
    return elements_to_state(el_t, mu)
