# Module 2: Exploratory Data Analysis (`2.EDA`)

## Purpose

Explore the well-level feature-selected profiles (`data/interim/well_level_feature_selected.parquet`) across treatments, time, and plate position within the active analysis window (`config/analysis_window.json`).

## Notebooks and scripts

Run via `just module 2` (or execute the notebooks in numeric order):

1. `notebooks/0.PCA.ipynb` (`scripts/0.PCA.py`): standardizes features across all well × timepoint rows, computes the top 100 PCs (`svd_solver="full"`), and saves `results/pca_scores.parquet`, `results/pca_loadings.parquet`, `results/pca_scree.csv`, and `results/pca_params.json`.
2. `notebooks/1.UMAP.ipynb` (`scripts/1.UMAP.py`): computes 2D UMAP embeddings from the top 50 PCs (`UMAP1`, `UMAP2`) and from all standardized features (`UMAPall1`, `UMAPall2`), saving `results/umap_coordinates.parquet` and `results/umap_params.json`.
3. `notebooks/2.mAP.ipynb` (`scripts/2.mAP.py`): computes per-timepoint mean average precision (mAP) with `copairs` across four feature sets (`all`, `hci_all`, `sytox`, `hci_shape`) using well-level cosine similarity and 1,000-shuffle permutation tests (BH-corrected across the 13 conditions), saving `results/map_by_condition_time.parquet` and `.csv`.
4. `notebooks/3.prepare_EDA_plot_data.ipynb` (`scripts/3.prepare_EDA_plot_data.py`): prepares CSV tables for plotting (`embedding_plot_data.csv`, `map_plot_data.csv`, `map_hci_minus_sytox.csv`, `map_first_hour.csv`).
5. `notebooks/4.well_and_positional_effects.ipynb` (`scripts/4.well_and_positional_effects.py`): tests plate row/column effects beyond condition on well-averaged PCs in early/middle/late 10-frame blocks, computes well-effect ratios and residual spatial gradients, and saves `plate_layout.csv`, `positional_effects_by_pc.csv`, `control_wells_position_late.csv`, `plate_pc_map.csv`, and `plate_pc_gradients.csv`.
6. `notebooks/5.plot_EDA.ipynb` (`scripts/5.plot_EDA.r`): draws all module 2 PNG figures at 600 dpi in `figures/`.
