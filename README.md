# CoDyna reproducibility package

This private preparation repository contains the installable CoDyna library,
the generated datasets, and the experiment code for the four benchmarks
reported in the manuscript: Coulomb friction, FitzHugh--Nagumo, Allen--Cahn,
and inviscid Burgers. Exploratory notebooks, development ablations, baseline
working directories, and intermediate artifacts are intentionally excluded.

## Install

Python 3.11 or newer is required.

```bash
uv sync --extra experiments --extra test
```

Run Python inside the managed environment with `uv run`, for example:

```bash
uv run python codyna/final_experiments/prognosis_comparison/prognosis_runner.py --list-cases
uv run python codyna/final_experiments/prognosis_comparison/prognosis_runner.py --case fitzhugh_nagumo --seeds 0
uv run pytest
```

The primary experiment notebooks are in `codyna/final_experiments/`. The
paired five-seed DPLR-UT/particle prognosis runner and its raw case modules are
in `codyna/final_experiments/prognosis_comparison/`. Stored data and the
generators that produced them are in `codyna/experiments/datasets/`.

This repository is private while the submission release is being prepared. A
versioned public release will be archived on Zenodo and its DOI added to the
manuscript's code-and-data availability statement.
