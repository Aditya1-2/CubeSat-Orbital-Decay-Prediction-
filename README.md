# CubeSat Orbital Decay Prediction

Predicting when a CubeSat in low Earth orbit will re-enter, and how uncertain that prediction is.
The plan is to build the orbit propagator up in stages (gravity → drag → better atmosphere models → Monte Carlo)
and test each stage before moving on.

## Progress

| Stage | What | Status |
|---|---|---|
| Two-body core | gravity-only propagator, accuracy checks, integrator benchmark, error budget | done, see [docs/two_body_report.md](docs/two_body_report.md) |
| Drag | atmospheric drag on the CubeSat | to do |
| Atmosphere models | better density models and their uncertainty | to do |
| Monte Carlo | thousands of runs to get a re-entry date with error bars | to do |

**Two-body core in one paragraph:** gravity-only propagator with three integrators (DOP853, RK4, leapfrog). DOP853 at
`rtol = 1e-12` keeps the energy drift at 1.8e-12 over 100 orbits (target < 1e-10) and lands within 4.4 mm of the
exact Kepler solution. DOP853 is by far the cheapest way to get a given accuracy. Over 30 days, density
uncertainty causes ~1,800–6,000 km of along-track error, so the Monte Carlo runs can safely use `rtol = 1e-9`, which is about 2.4x
cheaper than `1e-12` and adds only 0.3 km of numerical error.

## Folder layout

```
src/orbit_sim/     the simulator (importable package)
tests/             pytest tests
notebooks/         Jupyter notebooks for exploring results
data/              CSV outputs from experiments
docs/              write-ups for each milestone, figures in docs/figures/
```

## Setup

You need Python 3.10 or newer. Create a virtual environment and install the requirements:

```bash
python -m venv .venv
```

```bash
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
```

```bash
pip install -r requirements.txt
```

## Running things

Run the tests:

```bash
python -m pytest -v
```

Regenerate all the two-body tables (`data/`) and figures (`docs/figures/`), takes about 40 s:

```bash
PYTHONPATH=src python -m orbit_sim.two_body_experiments
```

Open the notebook:

```bash
jupyter notebook notebooks/two_body.ipynb
```

Units everywhere in the code are **km, s and km/s** unless a comment says otherwise. The drag code uses SI and
converts at the end.
