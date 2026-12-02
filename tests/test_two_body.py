"""
Tests for the two-body core.

Run with:   python -m pytest -v

The main one is the energy test (the main requirement):
    | epsilon(t) - epsilon_0 | / | epsilon_0 |  <  1e-10   over 100 orbits
The rest make sure the energy test isn't passing by luck: angular momentum,
the analytic Kepler answer, the Kepler solver itself, and the order of
accuracy of my two hand-written integrators.
"""

import numpy as np
import pytest

from orbit_sim import (angular_momentum, elements_to_state, kepler_propagate,
                       leapfrog, relative_drift, rk4_fixed, run_dop853,
                       solve_kepler, specific_energy, state_to_elements)
from orbit_sim.reference_orbit import (reference_elements, reference_period,
                                       reference_state)

# Tolerance I settled on from the tolerance search in two_body_experiments.py:
# rtol = 1e-11 is the loosest power of ten that passes 1e-10, so I test at
# 1e-12 to leave a 10x safety margin.
RTOL_TEST = 1e-12
N_ORBITS = 100


@pytest.fixture(scope="module")
def hundred_orbits():
    """Integrate the reference orbit for 100 periods once, share it between tests."""
    y0 = reference_state()
    t_end = N_ORBITS * reference_period()
    return y0, t_end, run_dop853(y0, t_end, rtol=RTOL_TEST)


def test_energy_conserved_100_orbits(hundred_orbits):
    """The main requirement: relative energy drift < 1e-10 over 100 orbits."""
    _, _, res = hundred_orbits
    eps = specific_energy(res.r, res.v)       # epsilon = v^2/2 - mu/r at every step
    worst = relative_drift(eps).max()         # max |eps - eps0| / |eps0|
    assert worst < 1e-10, f"energy drift {worst:.2e} is above 1e-10"


def test_angular_momentum_conserved(hundred_orbits):
    """h = r x v should not change (both magnitude and direction)."""
    _, _, res = hundred_orbits
    h = angular_momentum(res.r, res.v)        # shape (N, 3)
    h0 = h[0]
    # size of the vector difference relative to |h0| catches both a change
    # in size and the orbit plane tilting
    worst = (np.linalg.norm(h - h0, axis=1) / np.linalg.norm(h0)).max()
    assert worst < 1e-10, f"angular momentum drift {worst:.2e}"


def test_matches_kepler(hundred_orbits):
    """Final position after 100 orbits vs the exact Kepler solution."""
    y0, t_end, res = hundred_orbits
    r_exact, v_exact = kepler_propagate(y0[:3], y0[3:], t_end)
    pos_err = np.linalg.norm(res.r[-1] - r_exact)   # km
    vel_err = np.linalg.norm(res.v[-1] - v_exact)   # km/s
    # 100 orbits is about 4,000,000 km of travel. Under 1 metre of error
    # is the level I'd expect at rtol = 1e-12 (I measured ~5 mm).
    assert pos_err < 1e-3, f"position off by {pos_err * 1e3:.3f} m"
    assert vel_err < 1e-6, f"velocity off by {vel_err * 1e3:.3e} m/s"


@pytest.mark.parametrize("e", [0.0, 0.001, 0.1, 0.5, 0.9])
def test_kepler_solver(e):
    """E returned by solve_kepler must satisfy M = E - e sin(E)."""
    for M in np.linspace(0.0, 2 * np.pi, 37, endpoint=False):
        E = solve_kepler(M, e)
        assert abs(E - e * np.sin(E) - M) < 1e-12


def test_elements_round_trip():
    """elements -> state -> elements should give back what I put in."""
    el = reference_elements()
    r, v = elements_to_state(el)
    back = state_to_elements(r, v)
    for key in el:
        assert back[key] == pytest.approx(el[key], rel=1e-10, abs=1e-12), key


def test_kepler_full_period_returns_to_start():
    """After exactly one period the satellite must be back where it started."""
    y0 = reference_state()
    r1, v1 = kepler_propagate(y0[:3], y0[3:], reference_period())
    assert np.linalg.norm(r1 - y0[:3]) < 1e-8      # km, i.e. 10 micrometres
    assert np.linalg.norm(v1 - y0[3:]) < 1e-11


def _final_error(integrator, dt, t_end):
    y0 = reference_state()
    res = integrator(y0, t_end, dt)
    r_exact, _ = kepler_propagate(y0[:3], y0[3:], t_end)
    return np.linalg.norm(res.r[-1] - r_exact)


def test_rk4_is_fourth_order():
    """Global error ~ h^p. Halving h should divide RK4's error by 2^4 = 16.

    I use 20 s -> 10 s because with big steps (60 s) the h^5 term still
    matters and the measured order comes out ~4.4. At 20 s it's ~4.16, and
    the error (a few cm) is still far above round-off, so the ratio is clean.
    """
    t_end = 2 * reference_period()
    e1 = _final_error(rk4_fixed, 20.0, t_end)
    e2 = _final_error(rk4_fixed, 10.0, t_end)
    order = np.log2(e1 / e2)   # p = log2(err(h) / err(h/2))
    assert 3.7 < order < 4.3, f"measured order {order:.2f}"


def test_leapfrog_is_second_order():
    """Halving h should divide leapfrog's error by 2^2 = 4."""
    t_end = 2 * reference_period()
    e1 = _final_error(leapfrog, 20.0, t_end)
    e2 = _final_error(leapfrog, 10.0, t_end)
    order = np.log2(e1 / e2)
    assert 1.8 < order < 2.2, f"measured order {order:.2f}"


def test_leapfrog_energy_bounded():
    """Symplectic integrator: energy error should not keep growing.

    I compare the worst energy error in the first 10 orbits with the
    worst in orbits 40-50. For a drifting method the second number would
    be ~5x bigger. For leapfrog they should be about the same.
    """
    T = reference_period()
    res = leapfrog(reference_state(), 50 * T, 30.0)
    drift = relative_drift(specific_energy(res.r, res.v))
    early = drift[res.t <= 10 * T].max()
    late = drift[res.t >= 40 * T].max()
    assert late < 1.5 * early
