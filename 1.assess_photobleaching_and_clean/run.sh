#!/usr/bin/env bash
set -euo pipefail

uv run jupyter nbconvert --to script --output-dir 1.assess_photobleaching_and_clean/scripts 1.assess_photobleaching_and_clean/notebooks/*.ipynb

uv run python 1.assess_photobleaching_and_clean/scripts/0.assess_photobleaching.py
uv run python 1.assess_photobleaching_and_clean/scripts/1.assess_phototoxicity.py
uvr run 1.assess_photobleaching_and_clean/scripts/2.plot_controls.r
