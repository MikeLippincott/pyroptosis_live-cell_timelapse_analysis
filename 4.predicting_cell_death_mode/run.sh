#!/usr/bin/env bash
set -euo pipefail

uv run jupyter nbconvert --to script --output-dir 4.predicting_cell_death_mode/scripts 4.predicting_cell_death_mode/notebooks/*.ipynb

uv run python 4.predicting_cell_death_mode/scripts/0.train_model.py
uv run python 4.predicting_cell_death_mode/scripts/1.response_curve_ode.py
uv run python 4.predicting_cell_death_mode/scripts/2.compare_methods.py
uv run python 4.predicting_cell_death_mode/scripts/3.death_mode_information.py
uv run python 4.predicting_cell_death_mode/scripts/4.bayesian_response_curve_dynestyx.py
uvr run 4.predicting_cell_death_mode/scripts/5.plot_results.r
uv run python 4.predicting_cell_death_mode/scripts/6.baseline_shape_and_time.py
uv run python 4.predicting_cell_death_mode/scripts/7.secondary_conditions.py
