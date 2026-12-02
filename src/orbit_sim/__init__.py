"""
orbit_sim - a small orbit propagator for the CubeSat orbital decay project.

C1 (this milestone) is gravity only: two-body dynamics, three integrators,
an analytic Kepler solution to check against, and an error budget.
"""

from .constants import MU_EARTH, R_EARTH, DAY
from .dynamics import (gravity_accel, two_body_rhs, specific_energy,
                       angular_momentum, relative_drift)
from .kepler import (elements_to_state, state_to_elements, kepler_propagate,
                     solve_kepler, mean_motion, orbital_period)
from .integrators import run_dop853, rk4_fixed, leapfrog, IntegrationResult
