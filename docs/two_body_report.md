# Two-body core and error budget

**Question:** Is my orbit engine accurate, and how much accuracy can I give up for speed?
This matters because the Monte Carlo stage needs thousands of Monte Carlo runs, so I need to know how fast I can safely go.

**Short answer:**
- The engine is accurate. With DOP853 at `rtol = 1e-12`, energy drifts by 1.8e-12 over 100 orbits, which is about 55 times below the 1e-10 target. The final position after 100 orbits (6.4 days) is within 4.4 mm of the exact Kepler solution.
- DOP853 is the fastest accurate method by a wide margin. For the same 1-day accuracy it needs 10 to 100 times fewer force evaluations than RK4.
- Over 30 days, not knowing the air density causes **about 1,800–6,000 km** of along-track error. DOP853 at `rtol = 1e-9` adds only 0.3 km of numerical error. For the Monte Carlo runs I can use `rtol = 1e-9` (or even `1e-8`) instead of `1e-12`. That needs 2.4–3.2x fewer force evaluations and loses no accuracy that matters.

Everything below can be reproduced with:

```bash
python -m pytest -v                                 # the checks
PYTHONPATH=src python -m orbit_sim.two_body_experiments   # all tables and figures (~40 s)
```

---

## 1. Setup

| Item | Value |
|---|---|
| Units | km, s, km/s |
| Gravitational parameter | $\mu = GM_\oplus = 398600.4418\ \text{km}^3/\text{s}^2$ |
| Reference orbit | perigee altitude 400 km, $e = 0.001$, $i = 51.6°$, $\Omega = 30°$, $\omega = 45°$, $\nu_0 = 10°$ |
| Semi-major axis | $a = 6784.92$ km |
| Period | $T = 92.70$ min |

I made the orbit slightly eccentric rather than exactly circular so that the argument of perigee exists and the Kepler comparison exercises the whole elements ↔ state conversion. The inclination matches the ISS, where many CubeSats are deployed from.

## 2. The physics

**Two-body equation of motion** (Newton's law of gravitation for a point-mass Earth):

$$\ddot{\mathbf r} = -\frac{\mu}{|\mathbf r|^3}\,\mathbf r$$

I split it into two first-order equations, $\dot{\mathbf r} = \mathbf v$ and $\dot{\mathbf v} = -\mu\mathbf r/|\mathbf r|^3$, because that's the form every integrator expects. The state is $y = [x, y, z, v_x, v_y, v_z]$. Code: `src/orbit_sim/dynamics.py`.

**What should stay constant.** With gravity only, two quantities can't change. Any change in them is pure numerical error, which makes them free accuracy checks:

- Specific orbital energy: $\displaystyle \varepsilon = \frac{v^2}{2} - \frac{\mu}{r}$
- Specific angular momentum: $\mathbf h = \mathbf r \times \mathbf v$ (gravity is a central force, so there is no torque)

The energy target is

$$\frac{|\varepsilon(t) - \varepsilon_0|}{|\varepsilon_0|} < 10^{-10}\quad\text{over 100 orbits.}$$

## 3. The analytic answer key (Kepler)

The energy check alone isn't enough. An integrator could conserve energy and still put the satellite in the wrong place along the orbit (leapfrog does exactly this, see section 6). So I also compare the final position with the exact solution. Code: `src/orbit_sim/kepler.py`.

1. Turn $(\mathbf r_0, \mathbf v_0)$ into orbital elements. This uses the eccentricity vector $\mathbf e = \dfrac{\mathbf v \times \mathbf h}{\mu} - \dfrac{\mathbf r}{r}$ and the vis-viva equation $v^2 = \mu\left(\dfrac{2}{r} - \dfrac{1}{a}\right)$, i.e. $a = -\mu/(2\varepsilon)$.
2. The mean anomaly grows linearly: $M(t) = M_0 + n t$, where $n = \sqrt{\mu/a^3}$ (Kepler's third law).
3. Solve **Kepler's equation** $M = E - e\sin E$ for $E$ with Newton–Raphson:
   $$E_{k+1} = E_k - \frac{E_k - e\sin E_k - M}{1 - e\cos E_k}$$
4. Convert to true anomaly: $\tan\dfrac{\nu}{2} = \sqrt{\dfrac{1+e}{1-e}}\tan\dfrac{E}{2}$.
5. Get the position in the perifocal frame from the orbit equation $r = \dfrac{a(1-e^2)}{1 + e\cos\nu}$, then rotate to the inertial frame with $R_3(-\Omega)\,R_1(-i)\,R_3(-\omega)$.

Checks on this code itself (`tests/test_two_body.py`): $E - e\sin E - M < 10^{-12}$ for $e$ from 0 to 0.9, elements → state → elements gives back the input, and after exactly one period the satellite returns to within 10 µm of its starting point.

## 4. Integrating with DOP853 until the energy target passes

DOP853 (Dormand–Prince 8(5,3)) is an adaptive 8th-order Runge–Kutta method. Each step it estimates its own local error and adjusts the step size to keep that error within

$$\text{err} \le \text{atol} + \text{rtol}\cdot|y|.$$

I started at `rtol = 1e-8` and tightened it by 10x at a time (with `atol = rtol`):

| rtol | max energy drift | max \|h\| drift | position error vs Kepler (100 orbits) | force evals | result |
|---|---|---|---|---|---|
| 1e-8  | 6.1e-8  | 3.1e-8  | 181 m    | 18,614 | fail |
| 1e-9  | 4.4e-9  | 2.2e-9  | 12.6 m   | 24,950 | fail |
| 1e-10 | 3.2e-10 | 1.6e-10 | 0.88 m   | 33,410 | fail |
| **1e-11** | **2.3e-11** | 1.2e-11 | 6.1 cm | 44,714 | **pass** |
| 1e-12 | 1.8e-12 | 9.0e-13 | 4.4 mm   | 59,810 | pass |
| 1e-13 | 2.2e-13 | 1.1e-13 | 0.6 mm   | 79,982 | pass |

`rtol = 1e-11` is the loosest setting that passes. The test file uses `1e-12` so it has a 10x safety margin and won't start failing on a different computer or SciPy version. Each 10x tightening costs only about 1.3x more work, because an 8th-order method's step size scales like $\text{rtol}^{1/8}$.

The angular-momentum drift is always about half the energy drift, and the position error shrinks by about 14x for each 10x tighter tolerance, so the three checks agree with each other.

## 5. The tests

`tests/test_two_body.py` (13 tests, runs in under 1 s):

- `test_energy_conserved_100_orbits` is **the main requirement**: relative energy drift < 1e-10 over 100 orbits.
- `test_angular_momentum_conserved` checks that $|\mathbf h(t) - \mathbf h_0| / |\mathbf h_0| < 10^{-10}$. Comparing the vector catches the orbit plane tilting as well as $|\mathbf h|$ changing.
- `test_matches_kepler` checks the final position after 100 orbits to under 1 m and the velocity to under 1 mm/s.
- `test_kepler_solver`, `test_elements_round_trip` and `test_kepler_full_period_returns_to_start` check the answer key itself.
- `test_rk4_is_fourth_order` and `test_leapfrog_is_second_order` use the fact that global error $\propto h^p$, so halving the step should divide the error by $2^p$. The measured $p$ must be within 0.3 of 4 for RK4 (it comes out 4.16) and within 0.2 of 2 for leapfrog (2.00). This catches a coding mistake in an integrator that a loose accuracy check would miss.
- `test_leapfrog_energy_bounded` checks that leapfrog's energy error in orbits 40–50 is no bigger than in orbits 0–10.

The energy test can fail: from the table above, running it at `rtol = 1e-9` would give 4.4e-9 and fail.

## 6. Benchmark: RK4 vs DOP853 vs leapfrog

All three methods ran on the same orbit for 1 day (15.5 orbits). Each method was swept over its knob: the step size for the fixed-step methods, `rtol` for DOP853. Code: `src/orbit_sim/integrators.py`.

**Classical RK4** (fixed step $h$, 4 force evaluations per step):

$$k_1 = f(y_n),\ \ k_2 = f\!\left(y_n + \tfrac h2 k_1\right),\ \ k_3 = f\!\left(y_n + \tfrac h2 k_2\right),\ \ k_4 = f(y_n + h k_3)$$
$$y_{n+1} = y_n + \tfrac h6\,(k_1 + 2k_2 + 2k_3 + k_4)$$

**Leapfrog / velocity Verlet**, kick-drift-kick (1 force evaluation per step, symplectic):

$$\mathbf v_{n+1/2} = \mathbf v_n + \tfrac h2\,\mathbf a(\mathbf r_n),\qquad \mathbf r_{n+1} = \mathbf r_n + h\,\mathbf v_{n+1/2},\qquad \mathbf v_{n+1} = \mathbf v_{n+1/2} + \tfrac h2\,\mathbf a(\mathbf r_{n+1})$$

Cost is measured two ways. The number of force evaluations is the fair, machine-independent measure. Wall time is what I'll actually wait for. It depends on the computer, but all three step loops are written in Python (SciPy's `solve_ivp` steps in Python too), so they pay similar overhead per step and the wall-time comparison is still fair here.

![Cost vs accuracy](figures/cost_vs_accuracy.png)

Selected points (full table in `data/benchmark.csv`):

| method | setting | force evals | wall time | position error after 1 day |
|---|---|---|---|---|
| DOP853 | rtol 1e-9  | 3,914  | 0.024 s | 11 cm |
| DOP853 | rtol 1e-12 | 9,338  | 0.056 s | 0.06 mm |
| RK4    | dt 15 s    | 23,040 | 0.091 s | 3.1 m |
| RK4    | dt 3.75 s  | 92,160 | 0.355 s | 6.8 mm |
| Leapfrog | dt 0.94 s | 92,161 | 0.430 s | 249 m |

**What I found:**

- **DOP853 wins everywhere.** For 3,914 evaluations it reaches 11 cm. RK4 needs somewhere between 46,000 and 92,000 evaluations (12–24x more) to match that, and leapfrog never gets there within the sweep. The DOP853 curve is also much steeper, which is what you'd expect from an 8th-order method compared with a 4th-order one.
- **The slopes match the theory.** Halving leapfrog's step cuts its error by 4.0x every time ($2^2$, 2nd order). Halving RK4's step cuts it by 20–30x at these step sizes, a bit more than $2^4 = 16$ because the next error term ($h^5$) still matters at big steps. At smaller steps the measured order settles towards 4 (4.16 at 20 → 10 s, which is what the test checks).
- **Leapfrog is the worst at position accuracy**, but it does something the others can't:

![Energy over time](figures/energy_history.png)

At the same cost per orbit (about 0.13 force evaluations per second of flight), RK4's energy error **keeps growing**, while leapfrog's **oscillates but never grows**. That's what being symplectic means: it exactly conserves a slightly different "shadow" energy, so the energy error stays bounded forever. Its position error comes from a phase error instead: the satellite runs slightly ahead of or behind where it should be along the orbit. For a decay study that's the wrong trade, because along-track position and decay rate matter more than bounded energy. Once drag is added, energy isn't conserved anyway, so the symplectic advantage disappears.

![Energy vs cost](figures/energy_vs_cost.png)

## 7. Error budget: how loose can the Monte Carlo runs be?

### Drag uncertainty (estimate)

Drag acceleration: $\mathbf a_D = -\tfrac12 \rho\,\dfrac{C_D A}{m}\,|\mathbf v|\,\mathbf v$, with ballistic coefficient $B = C_D A/m$.

For a near-circular orbit this makes the semi-major axis shrink at

$$\frac{da}{dt} = -B\,\rho\,\sqrt{\mu a}.$$

If the density is off by a fraction $f$, the decay rate is off by $\Delta\dot a = f\,|\dot a|$. From Kepler's third law, $n = \sqrt{\mu/a^3}$ gives $\dot n = -\tfrac32 \tfrac{n}{a}\dot a$, so the satellite speeds up at the wrong rate. Integrating that twice and multiplying by $a$ gives the along-track error:

$$\Delta s(t) \approx \tfrac34\, n\, \Delta\dot a\; t^2.$$

Assumptions for a 3U CubeSat at 400 km: $C_D = 2.2$, $A = 0.02$ m² (tumbling average), $m = 4$ kg, so $B = 0.011$ m²/kg; $\rho = 3.725\times10^{-12}$ kg/m³ (the 400 km value in Vallado's exponential atmosphere table); constant density; non-rotating atmosphere. Density models are typically 15–30% off, and worse during geomagnetic storms, so I used $f$ = 15%, 30% and 50%.

| density uncertainty | along-track error after 30 days |
|---|---|
| ±15% | 1,819 km |
| ±30% | 3,639 km |
| ±50% | 6,065 km |

**Cross-check:** I didn't want to trust a hand-derived formula on its own. So I ran two actual simulations with drag, one at $\rho$ and one at $1.3\rho$, for 30 days. They ended up **3,594 km** apart, against the formula's 3,639 km, a ratio of 0.99. The formula is right.

These are big numbers. The $t^2$ growth means drag uncertainty quickly swamps everything else.

### Numerical error over 30 days

| method | setting | position error after 30 days | numerical / drag (15%) | force evals | wall time |
|---|---|---|---|---|---|
| DOP853 | rtol 1e-6  | 838 km    | 46%       | 47,834  | 0.35 s |
| DOP853 | rtol 1e-7  | 59 km     | 3.2%      | 64,418  | 0.41 s |
| DOP853 | rtol 1e-8  | 4.2 km    | 0.23%     | 86,546  | 0.55 s |
| **DOP853** | **rtol 1e-9** | **0.30 km** | **0.016%** | **116,078** | **0.69 s** |
| DOP853 | rtol 1e-10 | 22 m      | 0.001%    | 155,522 | 0.96 s |
| DOP853 | rtol 1e-11 | 1.6 m     | ~1e-6     | 208,202 | 1.28 s |
| DOP853 | rtol 1e-12 | 12 cm     | ~7e-8     | 278,558 | 1.84 s |
| RK4    | dt 30 s    | 55 km     | 3.0%      | 345,600 | 1.31 s |
| RK4    | dt 15 s    | 1.7 km    | 0.10%     | 691,200 | 2.64 s |
| Leapfrog | dt 2 s   | 34 km     | 1.9%      | 1,296,001 | 5.75 s |

![Error budget](figures/error_budget.png)

### Conclusion for the Monte Carlo stage

My rule: numerical error should be **under 1%** of the *smallest* drag uncertainty (15%), so that the integrator never noticeably changes the Monte Carlo spread.

- `rtol = 1e-8` is the loosest power of ten that meets the rule: 4.2 km against 1,819 km, or 0.23%.
- **I'll use `rtol = 1e-9` as the Monte Carlo default.** It's 0.016% of the drag error, so it keeps a 10x margin in case drag makes the dynamics harder to integrate, and it is still 2.4x cheaper than `1e-12`. If the Monte Carlo runs turn out to be too slow, `1e-8` is the fallback (3.2x cheaper).
- Using `1e-12` "to be safe" would just waste time: it shrinks a 0.3 km error to 0.1 m while the real uncertainty is about 2,000 km.
- RK4 and leapfrog aren't worth using. The cheapest RK4 run that meets the 1% rule (dt = 15 s) needs 8x more evaluations than DOP853 at `1e-8`. Leapfrog still misses it at dt = 2 s, which already costs 15x more.

**Caveats.** The budget is for 30 days at 400 km. Close to re-entry, density and decay rate rise sharply, so the 1% check should be repeated in the Monte Carlo stage once the full drag model is in. The tolerance search is also cheap enough to re-run then. The density and CubeSat numbers are reasonable assumptions, not measured values for a specific satellite.

## 8. Files

| File | What's in it |
|---|---|
| `src/orbit_sim/constants.py` | μ, Earth radius, seconds per day |
| `src/orbit_sim/dynamics.py` | equation of motion, energy, angular momentum, relative drift |
| `src/orbit_sim/kepler.py` | Kepler's equation, elements ↔ state, exact propagation |
| `src/orbit_sim/integrators.py` | DOP853 wrapper, RK4, leapfrog |
| `src/orbit_sim/reference_orbit.py` | the test orbit |
| `src/orbit_sim/error_budget.py` | drag decay rate and along-track error estimate |
| `src/orbit_sim/two_body_experiments.py` | tolerance search, benchmark, error budget, drag cross-check, plots |
| `tests/test_two_body.py` | 13 tests |
| `notebooks/two_body.ipynb` | quick walkthrough with outputs |
| `data/*.csv` | raw numbers behind every table here |
| `docs/figures/*.png` | the four plots |

Wall times are from a 4-core Linux cloud machine and will differ on other computers. Force-evaluation counts and errors will not.
