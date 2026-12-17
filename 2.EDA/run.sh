#!/usr/bin/env bash
set -euo pipefail

uv run jupyter nbconvert --to script --output-dir 2.EDA/scripts 2.EDA/notebooks/*.ipynb

uv run python 2.EDA/scripts/0.PCA.py
uv run python 2.EDA/scripts/1.UMAP.py
uv run python 2.EDA/scripts/2.mAP.py
uv run python 2.EDA/scripts/3.prepare_EDA_plot_data.py
uv run python 2.EDA/scripts/4.well_and_positional_effects.py
uvr run 2.EDA/scripts/5.plot_feature_over_time.r
uvr run 2.EDA/scripts/6.plot_EDA.r
