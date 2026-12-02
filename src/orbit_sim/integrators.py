"""
Three ways of integrating the same orbit, so they can be compared fairly.

    run_dop853  - SciPy's adaptive Dormand-Prince 8th order method
    rk4_fixed   - classic 4th order Runge-Kutta with a constant step, by hand
    leapfrog    - 2nd order symplectic method (kick-drift-kick), by hand

All three return an IntegrationResult with the same fields, so the
benchmark code doesn't have to care which one it's looking at.

"Cost" is measured two ways:
    n_evals    - how many times the gravity function was called. This is
                 the fair, machine-independent measure of work.
    wall_time  - actual seconds on this computer. This is what matters
                 for the Monte Carlo runs later, but it depends on Python overhead,
                 so my hand-written loops are at a disadvantage vs SciPy.
"""

import time
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from .constants import MU_EARTH
from .dynamics import gravity_accel, two_body_rhs


@dataclass
class IntegrationResult:
    t: np.ndarray         # times, shape (N,)  [s]
    y: np.ndarray         # states, shape (N, 6)  [km, km/s]
    n_evals: int          # number of force (gravity) evaluations
    wall_time: float      # seconds the integration took
    method: str           # label for plots / tables
    setting: float        # step size [s] or rtol, whichever the method uses

    @property
    def r(self):
        """Positions, shape (N, 3)."""
        return self.y[:, :3]

    @property
    def v(self):
        """Velocities, shape (N, 3)."""
        return self.y[:, 3:]


def run_dop853(y0, t_end, rtol=1e-12, atol=None, mu=MU_EARTH, t_eval=None):
    """Integrate with SciPy's solve_ivp using DOP853.

    DOP853 = Dormand-Prince 8(5,3): an 8th order Runge-Kutta method with
    embedded 5th and 3rd order estimates used to measure the local error.
    Each step it picks the step size so that, for every state component,

        local error estimate  <=  atol + rtol * |y|

        rtol = relative tolerance (fraction of the value itself)
        atol = absolute tolerance (floor, same units as y)

    If the error is too large the step is rejected and retried smaller,
    if it's very small the next step is made bigger. That's why it's
    "adaptive". It uses 12 function evaluations per step.

    If atol isn't given I set atol = rtol. Because positions are ~7000 km,
    rtol*|y| dominates for position anyway, and for velocity (~7.5 km/s)
    atol = rtol is about the same size as rtol*|v|, so it's a sensible
    match for both.

    With t_eval=None, SciPy returns the state at every accepted step, which
    are the real integrator outputs (not interpolated), so the energy check
    is measuring the integrator itself.
    """
    if atol is None:
        atol = rtol
    start = time.perf_counter()
    sol = solve_ivp(two_body_rhs, (0.0, t_end), y0, method="DOP853",
                    rtol=rtol, atol=atol, t_eval=t_eval, args=(mu,))
    wall = time.perf_counter() - start
    if not sol.success:
        raise RuntimeError(f"DOP853 failed: {sol.message}")
    # sol.y is (6, N); I transpose so every method returns (N, 6)
    return IntegrationResult(sol.t, sol.y.T, sol.nfev, wall, "DOP853", rtol)


def _fixed_steps(t_end, dt):
    """Number of steps and the actual step so we land exactly on t_end.

    If t_end isn't a whole multiple of dt I shrink dt a tiny bit. Otherwise
    the final time would be slightly off and the comparison with Kepler
    at t_end would be unfair.
    """
    n_steps = int(round(t_end / dt))
    n_steps = max(n_steps, 1)
    return n_steps, t_end / n_steps


def rk4_fixed(y0, t_end, dt, mu=MU_EARTH, store_every=1):
    """Classical 4th order Runge-Kutta with a fixed step dt (seconds).

    Classical Runge-Kutta (RK4), for dy/dt = f(t, y) with step h:

        k1 = f(t_n,         y_n)
        k2 = f(t_n + h/2,   y_n + (h/2) k1)
        k3 = f(t_n + h/2,   y_n + (h/2) k2)
        k4 = f(t_n + h,     y_n +  h    k3)

        y_{n+1} = y_n + (h/6) (k1 + 2 k2 + 2 k3 + k4)

    It samples the slope at the start, twice in the middle and at the end
    and takes a weighted average (Simpson's rule weights 1-2-2-1).
    Local error ~ h^5, global error after many steps ~ h^4.
    4 force evaluations per step.

    store_every lets long runs keep only every n-th state to save memory.
    """
    n_steps, h = _fixed_steps(t_end, dt)
    y = np.array(y0, dtype=float)
    t = 0.0

    ts = [t]
    ys = [y.copy()]

    start = time.perf_counter()
    for step in range(1, n_steps + 1):
        k1 = two_body_rhs(t, y, mu)
        k2 = two_body_rhs(t + h / 2, y + (h / 2) * k1, mu)
        k3 = two_body_rhs(t + h / 2, y + (h / 2) * k2, mu)
        k4 = two_body_rhs(t + h, y + h * k3, mu)
        y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        t = step * h  # step*h instead of t += h, so rounding errors don't pile up
        if step % store_every == 0 or step == n_steps:
            ts.append(t)
            ys.append(y.copy())
    wall = time.perf_counter() - start

    return IntegrationResult(np.array(ts), np.array(ys), 4 * n_steps,
                             wall, "RK4", dt)


def leapfrog(y0, t_end, dt, mu=MU_EARTH, store_every=1):
    """Leapfrog / velocity Verlet integrator, kick-drift-kick form.

    Velocity Verlet (kick-drift-kick leapfrog), step h:

        v_{n+1/2} = v_n       + (h/2) a(r_n)          "half kick"
        r_{n+1}   = r_n       +  h    v_{n+1/2}       "drift"
        v_{n+1}   = v_{n+1/2} + (h/2) a(r_{n+1})      "half kick"

    Only 2nd order accurate (global error ~ h^2), so it's less accurate
    per step than RK4. But it's *symplectic*: it exactly conserves a
    slightly perturbed version of the energy, so the energy error
    oscillates but doesn't grow over time. RK4's energy error, by
    contrast, drifts steadily. That's the thing I want to see in the
    benchmark.

    The acceleration at the end of one step is the same as at the start
    of the next, so I keep it and only need 1 new force evaluation per step.
    """
    n_steps, h = _fixed_steps(t_end, dt)
    r = np.array(y0[:3], dtype=float)
    v = np.array(y0[3:], dtype=float)
    a = gravity_accel(r, mu)  # first acceleration (1 extra evaluation)
    t = 0.0

    ts = [t]
    ys = [np.concatenate((r, v))]

    start = time.perf_counter()
    for step in range(1, n_steps + 1):
        v_half = v + 0.5 * h * a        # half kick
        r = r + h * v_half              # drift
        a = gravity_accel(r, mu)        # the one new force evaluation
        v = v_half + 0.5 * h * a        # second half kick
        t = step * h
        if step % store_every == 0 or step == n_steps:
            ts.append(t)
            ys.append(np.concatenate((r, v)))
    wall = time.perf_counter() - start

    return IntegrationResult(np.array(ts), np.array(ys), n_steps + 1,
                             wall, "Leapfrog", dt)
