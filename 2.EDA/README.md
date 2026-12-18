# Module 2: Exploratory Data Analysis (`2.EDA`)

## Purpose

Explore the well-level feature-selected profiles (`data/interim/well_level_feature_selected.parquet`) across treatments, time, and plate position within the active analysis window (`config/analysis_window.json`).

## Notebooks and scripts

Run via `just module 2` or `bash 2.EDA/run.sh`:

1. `notebooks/0.PCA.ipynb` (`scripts/0.PCA.py`): computes the top 100 PCs (`svd_solver="full"`) directly on upstream-normalized features, saving `results/pca_scores.parquet`, `results/pca_loadings.parquet`, `results/pca_scree.csv`, and `results/pca_params.json`.
2. `notebooks/1.UMAP.ipynb` (`scripts/1.UMAP.py`): computes a 2D UMAP embedding directly from all normalized feature-selected profiles (`UMAP1`, `UMAP2`), saving `results/umap_coordinates.parquet` and `results/umap_params.json`.
3. `notebooks/3.prepare_EDA_plot_data.ipynb` (`scripts/3.prepare_EDA_plot_data.py`): prepares `results/embedding_plot_data.csv` for plotting.
4. `notebooks/4.well_and_positional_effects.ipynb` (`scripts/4.well_and_positional_effects.py`): tests plate row/column effects beyond condition on well-averaged PCs in early/middle/late 10-frame blocks, computes well-effect ratios and residual spatial gradients, and saves `plate_layout.csv`, `positional_effects_by_pc.csv`, `control_wells_position_late.csv`, `plate_pc_map.csv`, and `plate_pc_gradients.csv`.
5. `notebooks/5.plot_feature_over_time.ipynb` (`scripts/5.plot_feature_over_time.r`): plots `Cells` and `Nuclei` `MeanIntensity` over time by cell death mode from `aggregate_profiles_from_normalized.parquet`.
6. `notebooks/6.plot_EDA.ipynb` (`scripts/6.plot_EDA.r`): draws all module 2 PNG figures at 600 dpi in `figures/`.
