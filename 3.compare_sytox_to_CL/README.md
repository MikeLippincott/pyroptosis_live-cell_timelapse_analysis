# Module 3: Compare SYTOX Green to ChromaLIVE (`3.compare_sytox_to_CL`)

## Purpose

Compare matched nuclear intensity features across all four stains (`CL488`, `CL640`, `NucleoLive`, `SYTOXGreen`) over time in `apoptosis`, `pyroptosis`, and `control` wells, relative to each well's initial baseline.

## Notebooks and scripts

Run via `just module 3` (or execute the notebooks in numeric order):

1. `notebooks/0.feature_over_time.ipynb` (`scripts/0.feature_over_time.py`): selects `Nuclei` `Intensity` measures present in all four channels, computes baseline-relative trajectories (`delta_from_baseline`) for `apoptosis`, `pyroptosis`, and `control` wells, identifies the first sustained departure (6 consecutive frames = 1 h) of each treatment class mean outside the control well min-max range, and saves `results/compared_features.csv`, `results/feature_over_time_wells.csv`, `results/feature_over_time_classes.csv`, and `results/feature_leaves_control_range.csv`.
2. `notebooks/1.plot_feature_over_time.ipynb` (`scripts/1.plot_feature_over_time.r`): draws `figures/feature_over_time.png` and `figures/feature_leaves_control_range.png` at 600 dpi.
