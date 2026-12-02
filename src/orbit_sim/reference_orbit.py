"""
The one orbit every two-body test and benchmark uses, so results are comparable.

It's roughly what a 3U CubeSat deployed from the ISS would have:
    perigee altitude  400 km
    eccentricity      0.001   (nearly circular, apogee ~ 414 km)
    inclination       51.6 deg (ISS inclination)
The other angles are arbitrary, I just picked values that aren't 0 so
the code doesn't accidentally rely on a special case.

I deliberately made it slightly eccentric (not e = 0) so that the
argument of perigee is well defined and the Kepler comparison really
tests the whole elements <-> state chain.
"""

import numpy as np

from .constants import R_EARTH
from .kepler import elements_to_state, orbital_period

PERIGEE_ALT = 400.0  # km
ECC = 0.001


def reference_elements():
    """Orbital elements of the reference orbit (angles in radians)."""
    # perigee radius r_p = a (1 - e)   =>   a = r_p / (1 - e)
    r_p = R_EARTH + PERIGEE_ALT
    a = r_p / (1.0 - ECC)
    return {
        "a": a,
        "e": ECC,
        "i": np.radians(51.6),
        "raan": np.radians(30.0),
        "argp": np.radians(45.0),
        "nu": np.radians(10.0),
    }


def reference_state():
    """Initial state [x, y, z, vx, vy, vz] (km, km/s) of the reference orbit."""
    r, v = elements_to_state(reference_elements())
    return np.concatenate((r, v))


def reference_period():
    """Orbital period of the reference orbit in seconds (~92.6 min)."""
    return orbital_period(reference_elements()["a"])
