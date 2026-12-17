#!/usr/bin/env bash
set -euo pipefail

uv run jupyter nbconvert --to script --output-dir 3.compare_sytox_to_CL/scripts 3.compare_sytox_to_CL/notebooks/*.ipynb

uv run python 3.compare_sytox_to_CL/scripts/0.feature_over_time.py
uvr run 3.compare_sytox_to_CL/scripts/1.plot_feature_over_time.r
