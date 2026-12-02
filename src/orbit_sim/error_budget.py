"""
Rough estimate of how much position error atmospheric drag uncertainty
will cause, so I can compare it with the numerical (integrator) error.

The point: in the Monte Carlo stage I'll run thousands of Monte Carlo propagations with
drag. If the integrator error is tiny compared with the error that comes
from not knowing the air density, I'm wasting time with tight tolerances.

Everything here is in SI units (metres, kg, seconds) because drag numbers
(density in kg/m^3, area in m^2) are always quoted in SI. Results are
converted to km at the end.

ASSUMPTIONS (it's an order-of-magnitude estimate, not a prediction):
  * near-circular orbit, a ~ constant over the 30 days (true at 400 km,
    the satellite only drops a few km in a month)
  * constant density, no solar cycle / day-night / storm variation
  * atmosphere doesn't rotate with the Earth
  * the only uncertain thing is density; the uncertainty is a constant
    fractional bias (e.g. the model is 30% off for the whole month)
"""

import numpy as np

from .constants import MU_EARTH

# 3U CubeSat numbers (my assumptions, to be replaced by real ones later)
CD_DEFAULT = 2.2          # drag coefficient, the usual value for a satellite in free molecular flow
AREA_DEFAULT = 0.02       # m^2, between the end face (0.01) and side face (0.034) for a tumbling 3U
MASS_DEFAULT = 4.0        # kg, typical 3U

# Air density at 400 km. 3.725e-12 kg/m^3 is the base value at 400 km in
# the exponential atmosphere table in Vallado, "Fundamentals of
# Astrodynamics and Applications". Real density at 400 km swings roughly
# 1e-12 (solar minimum) to 1e-11 (solar maximum), so this is a middle value.
RHO_400KM = 3.725e-12     # kg/m^3

MU_SI = MU_EARTH * 1e9    # km^3/s^2 -> m^3/s^2


def ballistic_coefficient(cd=CD_DEFAULT, area=AREA_DEFAULT, mass=MASS_DEFAULT):
    """B = C_D * A / m   [m^2/kg]

    Ballistic coefficient (this form is sometimes called the inverse
    ballistic coefficient). Bigger B = more drag for the same air.
    """
    return cd * area / mass


def drag_accel(r_km, v_km_s, rho, B):
    """Drag acceleration in km/s^2 (non-rotating atmosphere).

    Drag equation (acceleration form):

        a_D = - (1/2) * rho * (C_D A / m) * |v|^2 * v_hat
            = - (1/2) * rho * B * |v| * v

        rho = air density [kg/m^3],  v = velocity relative to the air

    Only used here for the cross-check simulation, the drag stage will do it properly.
    """
    v_m = np.asarray(v_km_s) * 1e3                 # km/s -> m/s
    a_m = -0.5 * rho * B * np.linalg.norm(v_m) * v_m
    return a_m * 1e-3                              # m/s^2 -> km/s^2


def decay_rate(a_m, rho, B):
    """Rate of change of semi-major axis for a circular orbit [m/s].

    Semi-major axis decay rate due to drag (circular orbit):

        da/dt = - B * rho * sqrt(mu * a)

    Comes from: drag power per kg = -(1/2) rho B v^3, and the energy
    epsilon = -mu/(2a), so d(epsilon)/dt = (mu / 2a^2) da/dt. Setting them
    equal with v^2 = mu/a gives the formula above.
    """
    return -B * rho * np.sqrt(MU_SI * a_m)


def along_track_error(t, a_km, rho=RHO_400KM, B=None, density_uncertainty=0.3):
    """Along-track position error [km] after time t from a density error.

    If the density is wrong by a fraction f, the decay rate is wrong by
        Delta(a_dot) = f * |da/dt|

    A lower orbit goes round faster. From Kepler's third law
        n = sqrt(mu / a^3)   =>   dn/dt = -(3/2) (n / a) da/dt
    so a decay-rate error gives a mean-motion *rate* error
        Delta(n_dot) = (3/2) (n / a) Delta(a_dot)

    Integrating twice in time, the angle error grows like
        Delta(M) = (1/2) Delta(n_dot) t^2
    and multiplying by a turns angle into distance along the orbit:

        Delta_s(t) ~ (3/4) * n * Delta(a_dot) * t^2

    The t^2 is the important bit: drag error grows quadratically, so it
    gets big fast. The radial error (Delta(a_dot) * t) is far smaller.
    """
    if B is None:
        B = ballistic_coefficient()
    a_m = a_km * 1e3
    n = np.sqrt(MU_SI / a_m**3)                          # mean motion, rad/s
    d_adot = density_uncertainty * abs(decay_rate(a_m, rho, B))
    ds_m = 0.75 * n * d_adot * np.asarray(t, dtype=float) ** 2
    return ds_m * 1e-3                                   # m -> km
