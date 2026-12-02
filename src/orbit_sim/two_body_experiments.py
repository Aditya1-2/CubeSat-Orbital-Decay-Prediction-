"""
All the two-body experiments in one script. Run from the repo root:

    python -m orbit_sim.two_body_experiments          (with src/ on the path), or
    PYTHONPATH=src python -m orbit_sim.two_body_experiments

It does four things and saves everything it measures:

  1. Tolerance search  - tighten DOP853's rtol until the energy target
                         (< 1e-10 over 100 orbits) passes.
  2. Benchmark         - RK4, DOP853 and leapfrog on the same 1-day run,
                         sweeping step size / tolerance for each.
  3. Error budget      - 30-day numerical error vs the error from not
                         knowing the air density.
  4. Drag cross-check  - a quick simulation to check that my drag error
                         formula gives the right ballpark.

Outputs:  CSV tables in data/  and  PNG plots in docs/figures/
Takes about a minute on a laptop.
"""

import csv
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw straight to files, no window needed
import matplotlib.pyplot as plt
import numpy as np

from .constants import DAY
from .dynamics import (angular_momentum, relative_drift, specific_energy,
                       two_body_rhs)
from .error_budget import (RHO_400KM, along_track_error, ballistic_coefficient,
                           drag_accel)
from .integrators import leapfrog, rk4_fixed, run_dop853
from .kepler import kepler_propagate
from .reference_orbit import (reference_elements, reference_period,
                              reference_state)

ROOT = Path(__file__).resolve().parents[2]  # repo root (src/orbit_sim/ -> ../..)
DATA = ROOT / "data"
FIGS = ROOT / "docs" / "figures"

ENERGY_TARGET = 1e-10

# Plot colours. One fixed colour per method so a method looks the same in
# every figure (blue / orange / aqua were chosen to stay distinguishable
# for colour-blind readers). Grey for gridlines so they stay in the background.
COLORS = {"RK4": "#f47230", "DOP853": "#257de0", "Leapfrog": "#00b894"}
MARKERS = {"RK4": "s", "DOP853": "o", "Leapfrog": "^"}
BLUE_RAMP = ["#9dc8f7", "#519ced", "#257de0", "#1b64be", "#0e3d7e"]  # light -> dark
DRAG_COLOR = "#f47230"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e7e7e7"


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

def style_axes(ax):
    """Quiet gridlines and axes so the data stands out."""
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelcolor=TEXT)


def write_csv(path, rows):
    """Save a list of dicts as a CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"  saved {path.relative_to(ROOT)}")


def position_error_vs_kepler(res, y0):
    """|r_numerical - r_kepler| at the last time of a run, in km."""
    r_exact, _ = kepler_propagate(y0[:3], y0[3:], res.t[-1])
    return float(np.linalg.norm(res.r[-1] - r_exact))


def max_energy_error(res):
    """max over the run of |eps(t) - eps0| / |eps0|."""
    return float(relative_drift(specific_energy(res.r, res.v)).max())


def timed(fn, repeats):
    """Run fn several times and keep the fastest, to reduce timing noise.

    Wall time on a shared computer jumps around. The fastest of a few runs
    is the closest to the "real" cost of the method.
    """
    best = None
    for _ in range(repeats):
        res = fn()
        if best is None or res.wall_time < best.wall_time:
            best = res
    return best


# --------------------------------------------------------------------------
# 1. tolerance search
# --------------------------------------------------------------------------

def tolerance_search():
    """Tighten rtol by 10x at a time until the 100-orbit energy test passes."""
    print("\n[1] DOP853 tolerance search, 100 orbits")
    y0 = reference_state()
    t_end = 100 * reference_period()
    r_exact, _ = kepler_propagate(y0[:3], y0[3:], t_end)

    rows = []
    first_pass = None
    for rtol in [1e-8, 1e-9, 1e-10, 1e-11, 1e-12, 1e-13]:
        res = run_dop853(y0, t_end, rtol=rtol)
        dE = max_energy_error(res)
        h = angular_momentum(res.r, res.v)
        dh = float((np.linalg.norm(h - h[0], axis=1) / np.linalg.norm(h[0])).max())
        dr = float(np.linalg.norm(res.r[-1] - r_exact))
        passed = dE < ENERGY_TARGET
        if passed and first_pass is None:
            first_pass = rtol
        rows.append({"rtol": rtol, "energy_drift": dE, "h_drift": dh,
                     "pos_err_km": dr, "n_evals": res.n_evals,
                     "wall_time_s": res.wall_time, "passes": passed})
        print(f"  rtol={rtol:.0e}  dE={dE:.2e}  dh={dh:.2e}  "
              f"dr={dr * 1e3:10.4f} m  evals={res.n_evals:6d}  "
              f"{'PASS' if passed else 'fail'}")
    print(f"  -> loosest rtol that passes: {first_pass:.0e}")
    write_csv(DATA / "tolerance_search.csv", rows)
    return rows, first_pass


# --------------------------------------------------------------------------
# 2. benchmark
# --------------------------------------------------------------------------

# the settings each method is swept over (step in seconds, or rtol)
RK4_STEPS = [120.0, 60.0, 30.0, 15.0, 7.5, 3.75]
LEAPFROG_STEPS = [60.0, 30.0, 15.0, 7.5, 3.75, 1.875, 0.9375]
DOP853_RTOLS = [1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12, 1e-13]


def benchmark(t_end=1 * DAY, repeats=3):
    """Run every method at every setting on the same 1-day propagation."""
    print(f"\n[2] Benchmark over {t_end / DAY:g} day(s)")
    y0 = reference_state()
    runs = []
    for dt in RK4_STEPS:
        runs.append(timed(lambda: rk4_fixed(y0, t_end, dt), repeats))
    for dt in LEAPFROG_STEPS:
        runs.append(timed(lambda: leapfrog(y0, t_end, dt), repeats))
    for rtol in DOP853_RTOLS:
        runs.append(timed(lambda: run_dop853(y0, t_end, rtol=rtol), repeats))

    rows = []
    for res in runs:
        row = {"method": res.method, "setting": res.setting,
               "n_evals": res.n_evals, "wall_time_s": res.wall_time,
               "max_energy_err": max_energy_error(res),
               "pos_err_km": position_error_vs_kepler(res, y0)}
        rows.append(row)
        print(f"  {row['method']:8s} setting={row['setting']:<8.3g} "
              f"evals={row['n_evals']:7d}  t={row['wall_time_s']:.3f}s  "
              f"dE={row['max_energy_err']:.1e}  dr={row['pos_err_km']:.2e} km")
    write_csv(DATA / "benchmark.csv", rows)
    return rows


def plot_cost_vs_accuracy(rows):
    """Figure 1: position error against cost, one curve per method.

    Two panels with different x axes (function evaluations, wall time),
    but the same y axis, so they can be read side by side.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, xkey, xlabel in [(axes[0], "n_evals", "Force evaluations (machine-independent cost)"),
                             (axes[1], "wall_time_s", "Wall time [s] (this computer, Python)")]:
        for method in ["RK4", "Leapfrog", "DOP853"]:
            pts = [r for r in rows if r["method"] == method]
            x = [r[xkey] for r in pts]
            y = [max(r["pos_err_km"] * 1e3, 1e-6) for r in pts]  # km -> m
            ax.loglog(x, y, marker=MARKERS[method], color=COLORS[method],
                      linewidth=2, markersize=8, markeredgecolor="white",
                      markeredgewidth=1.5, label=method)
            # label the end of each line with the method name, so the
            # reader doesn't have to look back at the legend
            ax.annotate(method, (x[-1], y[-1]), textcoords="offset points",
                        xytext=(6, -4), color=TEXT, fontsize=9)
        ax.set_xlabel(xlabel, color=TEXT)
        style_axes(ax)
    axes[0].set_ylabel("Position error after 1 day vs Kepler [m]", color=TEXT)
    axes[0].legend(frameon=False, loc="lower left")
    fig.suptitle("Cost vs accuracy, 1-day propagation (lower-left is better)",
                 color=TEXT, fontsize=12)
    fig.tight_layout()
    path = FIGS / "cost_vs_accuracy.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  saved {path.relative_to(ROOT)}")


def plot_energy_vs_cost(rows):
    """Figure 2: worst energy error against cost."""
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    for method in ["RK4", "Leapfrog", "DOP853"]:
        pts = [r for r in rows if r["method"] == method]
        x = [r["n_evals"] for r in pts]
        y = [max(r["max_energy_err"], 1e-16) for r in pts]
        ax.loglog(x, y, marker=MARKERS[method], color=COLORS[method],
                  linewidth=2, markersize=8, markeredgecolor="white",
                  markeredgewidth=1.5, label=method)
    ax.axhline(ENERGY_TARGET, color=TEXT_2, linestyle="--", linewidth=1)
    ax.annotate("Energy target 1e-10", (ax.get_xlim()[0], ENERGY_TARGET),
                textcoords="offset points", xytext=(4, 4), color=TEXT_2, fontsize=9)
    ax.set_xlabel("Force evaluations", color=TEXT)
    ax.set_ylabel(r"max $|\varepsilon(t)-\varepsilon_0|\,/\,|\varepsilon_0|$", color=TEXT)
    ax.set_title("Energy error vs cost, 1-day propagation", color=TEXT, fontsize=12)
    ax.legend(frameon=False)
    style_axes(ax)
    fig.tight_layout()
    path = FIGS / "energy_vs_cost.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  saved {path.relative_to(ROOT)}")


def plot_energy_history(n_orbits=50):
    """Figure 3: energy error over time at (roughly) the same cost.

    RK4 at 30 s and leapfrog at 7.5 s both cost 0.133 force evaluations per
    second of orbit. DOP853 at rtol=1e-13 happens to cost almost exactly
    the same, so this is a fair same-budget comparison.
    """
    print(f"\n[2b] Energy history over {n_orbits} orbits at equal cost")
    y0 = reference_state()
    t_end = n_orbits * reference_period()
    runs = [rk4_fixed(y0, t_end, 30.0),
            leapfrog(y0, t_end, 7.5),
            run_dop853(y0, t_end, rtol=1e-13)]
    labels = {"RK4": "RK4, dt = 30 s", "Leapfrog": "Leapfrog, dt = 7.5 s",
              "DOP853": "DOP853, rtol = 1e-13"}

    fig, ax = plt.subplots(figsize=(8, 4.6))
    for res in runs:
        drift = relative_drift(specific_energy(res.r, res.v))
        orbits = res.t / reference_period()
        # thin out the leapfrog/RK4 points so the file isn't huge
        step = max(1, len(orbits) // 4000)
        ax.semilogy(orbits[1::step], np.maximum(drift[1::step], 1e-17),
                    color=COLORS[res.method], linewidth=1.5,
                    label=f"{labels[res.method]}  ({res.n_evals / t_end:.3f} evals/s)")
        print(f"  {labels[res.method]:22s} evals={res.n_evals}  "
              f"final dE={drift[-1]:.2e}  max dE={drift.max():.2e}")
    ax.axhline(ENERGY_TARGET, color=TEXT_2, linestyle="--", linewidth=1)
    ax.set_xlabel("Orbits", color=TEXT)
    ax.set_ylabel("Relative energy error", color=TEXT)
    ax.set_title("Energy error over time at the same cost per orbit", color=TEXT, fontsize=12)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    style_axes(ax)
    fig.tight_layout()
    path = FIGS / "energy_history.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  saved {path.relative_to(ROOT)}")


# --------------------------------------------------------------------------
# 3. error budget over 30 days
# --------------------------------------------------------------------------

BUDGET_RTOLS = [1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12]
DENSITY_UNCERTAINTIES = [0.15, 0.30, 0.50]


def error_budget(days=30):
    """Numerical position error after 30 days vs drag-uncertainty error."""
    print(f"\n[3] Error budget over {days} days")
    y0 = reference_state()
    t_end = days * DAY
    a_km = reference_elements()["a"]

    # drag-uncertainty error at the end, for each assumed density uncertainty
    drag = {f: float(along_track_error(t_end, a_km, density_uncertainty=f))
            for f in DENSITY_UNCERTAINTIES}
    for f, err in drag.items():
        print(f"  drag along-track error, density +/-{f:.0%}: {err:8.1f} km")

    # error vs time is sampled every 6 hours for the plot
    t_samples = np.linspace(0.0, t_end, days * 4 + 1)
    r_exact = np.array([kepler_propagate(y0[:3], y0[3:], t)[0] for t in t_samples])

    rows, curves = [], {}
    for rtol in BUDGET_RTOLS:
        # one run for the honest final-point error and the cost...
        res = run_dop853(y0, t_end, rtol=rtol)
        err_end = position_error_vs_kepler(res, y0)
        # ...and one through the same steps, read out at the sample times
        # (solve_ivp's built-in interpolant) for the error-vs-time curve
        res_s = run_dop853(y0, t_end, rtol=rtol, t_eval=t_samples)
        curves[rtol] = np.linalg.norm(res_s.r - r_exact, axis=1)
        smallest_drag = drag[min(DENSITY_UNCERTAINTIES)]
        rows.append({"method": "DOP853", "setting": rtol,
                     "pos_err_30d_km": err_end, "n_evals": res.n_evals,
                     "wall_time_s": res.wall_time,
                     "ratio_to_drag_15pct": err_end / smallest_drag})
        print(f"  DOP853 rtol={rtol:.0e}  err={err_end:.3e} km  "
              f"evals={res.n_evals:7d}  t={res.wall_time:.2f}s  "
              f"err/drag(15%)={err_end / smallest_drag:.1e}")

    # a few fixed-step runs for comparison (store_every keeps memory small)
    for integrator, dt in [(rk4_fixed, 60.0), (rk4_fixed, 30.0), (rk4_fixed, 15.0),
                           (leapfrog, 10.0), (leapfrog, 2.0)]:
        res = integrator(y0, t_end, dt, store_every=1000)
        err_end = position_error_vs_kepler(res, y0)
        rows.append({"method": res.method, "setting": dt,
                     "pos_err_30d_km": err_end, "n_evals": res.n_evals,
                     "wall_time_s": res.wall_time,
                     "ratio_to_drag_15pct": err_end / drag[min(DENSITY_UNCERTAINTIES)]})
        print(f"  {res.method:8s} dt={dt:<5g}  err={err_end:.3e} km  "
              f"evals={res.n_evals:7d}  t={res.wall_time:.2f}s")

    write_csv(DATA / "error_budget.csv", rows)

    # ---- figure 4 ----
    fig, ax = plt.subplots(figsize=(8.5, 5))
    t_days = t_samples / DAY
    t_fine = np.linspace(t_samples[1], t_end, 400)
    lo = along_track_error(t_fine, a_km, density_uncertainty=min(DENSITY_UNCERTAINTIES))
    mid = along_track_error(t_fine, a_km, density_uncertainty=0.30)
    hi = along_track_error(t_fine, a_km, density_uncertainty=max(DENSITY_UNCERTAINTIES))
    ax.fill_between(t_fine / DAY, lo, hi, color=DRAG_COLOR, alpha=0.18, linewidth=0)
    ax.loglog(t_fine / DAY, mid, color=DRAG_COLOR, linewidth=2.5,
              label="Drag uncertainty (density +/-30%, band 15-50%)")

    shown = [1e-6, 1e-8, 1e-10, 1e-12]
    for color, rtol in zip(BLUE_RAMP[1:], shown):
        ax.loglog(t_days[1:], np.maximum(curves[rtol][1:], 1e-9), color=color,
                  linewidth=2, label=f"Numerical error, DOP853 rtol = {rtol:.0e}")
    ax.set_xlabel("Days since epoch", color=TEXT)
    ax.set_ylabel("Position error [km]", color=TEXT)
    ax.set_title("Error budget: integrator error vs drag uncertainty (30 days)",
                 color=TEXT, fontsize=12)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    style_axes(ax)
    fig.tight_layout()
    path = FIGS / "error_budget.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  saved {path.relative_to(ROOT)}")
    return rows, drag


# --------------------------------------------------------------------------
# 4. drag cross-check
# --------------------------------------------------------------------------

def drag_cross_check(days=30, f=0.30):
    """Check the (3/4) n Delta(a_dot) t^2 formula with an actual simulation.

    Propagate the orbit twice with a simple constant-density drag model,
    once with rho and once with (1 + f) * rho, and see how far apart the
    two satellites end up. If the formula is right, the separation should
    be close to along_track_error(t, f).
    """
    print(f"\n[4] Drag cross-check, density +{f:.0%}, {days} days")
    y0 = reference_state()
    t_end = days * DAY
    B = ballistic_coefficient()

    def rhs_with_drag(t, y, rho):
        # equation of motion with drag:  r_ddot = -mu r/|r|^3 + a_drag
        dy = two_body_rhs(t, y)
        dy[3:] += drag_accel(y[:3], y[3:], rho, B)
        return dy

    from scipy.integrate import solve_ivp  # only needed here
    finals = []
    for rho in [RHO_400KM, (1.0 + f) * RHO_400KM]:
        sol = solve_ivp(rhs_with_drag, (0.0, t_end), y0, method="DOP853",
                        rtol=1e-10, atol=1e-10, args=(rho,))
        finals.append(sol.y[:3, -1])
    simulated = float(np.linalg.norm(finals[1] - finals[0]))
    predicted = float(along_track_error(t_end, reference_elements()["a"],
                                        density_uncertainty=f))
    print(f"  simulated separation: {simulated:8.1f} km")
    print(f"  formula prediction:   {predicted:8.1f} km  "
          f"(ratio {simulated / predicted:.2f})")
    write_csv(DATA / "drag_cross_check.csv",
              [{"days": days, "density_uncertainty": f,
                "simulated_km": simulated, "formula_km": predicted}])
    return simulated, predicted


def main():
    start = time.perf_counter()
    FIGS.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    tolerance_search()
    rows = benchmark()
    plot_cost_vs_accuracy(rows)
    plot_energy_vs_cost(rows)
    plot_energy_history()
    error_budget()
    drag_cross_check()
    print(f"\nall done in {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
