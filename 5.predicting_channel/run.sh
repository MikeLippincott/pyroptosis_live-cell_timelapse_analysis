#!/usr/bin/env bash
set -euo pipefail

uv run jupyter nbconvert --to script --output-dir 5.predicting_channel/scripts 5.predicting_channel/notebooks/*.ipynb

uv run python 5.predicting_channel/scripts/0.cross_channel_prediction.py
uvr run 5.predicting_channel/scripts/1.plot_cross_channel_prediction.r
