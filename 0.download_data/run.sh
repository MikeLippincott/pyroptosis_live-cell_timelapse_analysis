#!/usr/bin/env bash
set -euo pipefail

uv run jupyter nbconvert --to script --output-dir 0.download_data/scripts 0.download_data/notebooks/*.ipynb

uv run python 0.download_data/scripts/0.build_well_level_profiles.py
