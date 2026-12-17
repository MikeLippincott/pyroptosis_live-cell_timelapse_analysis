# Analysis Plan: Pyroptosis Live-Cell Timelapse (Wave 2, Plate 2)

Status: **Active (updated 2026-12-17)** — aligned with the implemented repository structure (`0.download_data`, `1.assess_photobleaching_and_clean`, `2.EDA`, `4.predicting_cell_death_mode`). Checkmarks reflect observed outputs on disk.

---

## 1. Scientific Hypothesis & Scope

High-content imaging (HCI) stains (**ChromaLIVE 488**, **ChromaLIVE 640**, **NucleoLive**) outperform a single live/dead permeability marker (**SYTOX Green**).

- **Primary hypothesis:** HCI morphological and intensity profiles distinguish cell death modes (**pyroptosis-associated** vs **apoptosis-associated** vs **control**) **earlier** and **more accurately** than SYTOX Green alone, and capture biological differences that membrane permeability alone cannot resolve.
- **Experimental unit:** The **well** ($n = 40$ wells: 6 apoptosis = Staurosporine, 6 pyroptosis = Nigericin+LPS, 4 control = DMSO, plus secondary conditions Flagellin, Thapsigargin, UM5856, and UM5856+MCC950). Whole wells are always held out in modeling; timepoints within a well are autocorrelated.
- **Key limits:**
  - **No orthogonal assay data yet** (e.g., LDH, IL-1β); death-mode labels are treatment-assigned.
  - **Plate-position confounding:** Treatments are blocked by column (all Staurosporine wells in column 2, all Nigericin+LPS wells in column 3; only DMSO, Flagellin, and Thapsigargin span multiple columns).
  - **Single plate / single run:** Results reflect one independent plate; no between-experiment generalization is claimed.

---

## 2. Verified Data & Execution Architecture

| Item | Details |
|---|---|
| **Acquisition** | 288 timepoints at 10-minute nominal intervals (`Interval="PT10M"`, `Iteration="288"` in `MeasurementProtocol.xml`), **48 hours** total. |
| **Source profiles** | 45,792 FOV × timepoint rows (40 wells × 4 FOVs × 288 timepoints, minus missing well C3 FOV 1). `consensus_profiles_*` are byte-identical to `aggregate_profiles_*` and skipped. |
| **Feature-selected (`data/interim/well_level_feature_selected.parquet`)** | 1,206 features (CL488 274, CL640 260, NucleoLive 275, SYTOX 256, AreaShape 141) aggregated to well × timepoint. Already normalized upstream (no extra `StandardScaler` in PCA/UMAP). |
| **Normalized (`aggregate_profiles_from_normalized.parquet`)** | 2,171 features (465 per channel); used when feature selection removed a needed feature (e.g., `Cells_` and `Nuclei_Intensity_MeanIntensity_<channel>`). |
| **Active window (`config/analysis_window.json`)** | `start_timepoint = 1`, `end_timepoint = 288`, `minutes_per_timepoint = 10.0`. |
| **Execution convention** | Notebooks (`notebooks/*.ipynb`) are the source of truth; `<module>/run.sh` and `justfile` convert them via `uv run jupyter nbconvert --to script` and run `.py` (`uv run python`) and `.r` (`uvr run`) scripts from the **git root**. |

---

## 3. Module-by-Module Status & Plan

### Module 0 — `0.download_data`
- [x] `0.build_well_level_profiles`: Reads `aggregate_profiles_from_feature_selected.parquet` from `bandicoot`, averages FOVs to well × timepoint, attaches treatment/dose/class metadata, and writes `data/interim/` (`well_level_feature_selected.parquet`, `well_metadata.parquet`, `feature_manifest.parquet`, `provenance.json`).

### Module 1 — `1.assess_photobleaching_and_clean`
Separate **photobleaching**, **phototoxicity/overgrowth**, and **real biology** in the 4 DMSO control wells (descriptive only, $n = 4$):
- [x] `0.assess_photobleaching`: Tracks per-channel `Cells_Intensity_MeanIntensity_<ch>` (z-scored) in DMSO wells, computes drift slopes, identifies sustained crossings (`0.1`, `0.25`, `0.5`, `1.0` SD for 6 consecutive frames = 1 h from the 10-frame baseline), and writes `results/window_recommendation.json`.
- [x] `1.assess_phototoxicity`: Tracks `Metadata_single_cell_count` and `Cells_`/`Nuclei_Intensity_MeanIntensity_SYTOXGreen` in DMSO wells.
- [x] `2.plot_controls` (R): Draws 600 dpi PNGs for **both** the full 48 h run and the shortened `0`–SYTOX 0.1 SD crossing window (`control_*_over_time.png` and `control_*_over_time_shortened.png`).

### Module 2 — `2.EDA`
Explore treatment separation, temporal trajectories, and plate-position confounding:
- [x] `0.PCA`: Full-SVD PCA (top 100 PCs) directly on upstream-normalized features (no `StandardScaler`), with simple file-existence caching (delete `results/` to rerun).
- [x] `1.UMAP`: 2D UMAP directly on all normalized features (no `StandardScaler`, not PCs), with simple file-existence caching (delete `results/` to rerun).
- [x] `2.mAP`: Per-timepoint `copairs` mAP across `all`, `hci_all`, `sytox`, and `hci_shape` (1,000-shuffle permutation test, BH-corrected), with simple file-existence caching (delete `results/` to rerun).
- [x] `3.prepare_EDA_plot_data`: Builds `embedding_plot_data.csv`, `map_plot_data.csv`, `map_hci_minus_sytox.csv`, and `map_first_hour.csv`.
- [ ] `4.well_and_positional_effects`: Run to generate `plate_layout.csv`, `positional_effects_by_pc.csv`, `control_wells_position_late.csv`, `plate_pc_map.csv`, and `plate_pc_gradients.csv`.
- [x] `5.plot_feature_over_time` (R): Reads `Cells_` and `Nuclei_Intensity_MeanIntensity_<channel>` from `aggregate_profiles_from_normalized.parquet` and plots `figures/feature_over_time.png` by cell death mode.
- [ ] `6.plot_EDA` (R): Run after `4.well_and_positional_effects` to generate `pca_scree.png`, `pca_umap_by_treatment.png`, `pca_by_time_and_treatment.png`, `umap_by_time_and_treatment.png`, `map_over_time.png`, `plate_layout.png`, `positional_effects_by_pc.png`, `plate_map_pc1..4.png`, and `plate_pc_gradients.png`.
- [ ] **Cache refresh needed for `0.PCA` & `1.UMAP`:** Existing `2.EDA/results/pca_*` and `umap_*` were generated before removing `StandardScaler` and switching UMAP from PCs to all features; delete those cached files once and re-run `0.PCA` and `1.UMAP` (and `3.prepare_EDA_plot_data` + `4.well_and_positional_effects` + `6.plot_EDA`).

### Module 4 — `4.predicting_cell_death_mode`
Test whether HCI predicts death mode (`apoptosis`, `pyroptosis`, `control`) better and earlier than SYTOX Green using well-grouped CV (3 folds × 10 repeats), upstream-normalized features directly (no `StandardScaler` in `utils/modeling.py`), and Nuclei-only feature sets (`hci_nuclei`, `sytox_nuclei`, `nucleolive_nuclei`, and `*_intensity`):
- [x] `0.train_model`: Per-timepoint elastic-net three-class models + position-only reference models.
- [x] `1.response_curve_ode`: Logistic ODE fits to accuracy-over-time curves + well-level bootstrap.
- [x] `2.compare_methods`: Paired window comparisons (0–6, 6–16, 16–32, 32–48 h) with bootstrap CIs, sign-flip/Wilcoxon tests, BH correction, and label-permutation nulls.
- [x] `3.death_mode_information`: Per-class recall, confusion matrices, stain coefficient weights, and dose generalization.
- [x] `4.bayesian_response_curve_dynestyx`: Per-well Bayesian logistic-ODE fits (`dynestyx`).
- [x] `5.plot_results` (R): All 12 Module 4 600 dpi PNG figures generated.
- [ ] `6.baseline_shape_and_time`: Verify whether its outputs are complete and linked in `4.predicting_cell_death_mode/README.md`.
- [ ] **Held-out secondary conditions:** Score **Flagellin**, **Thapsigargin**, **UM5856**, and **UM5856+MCC950** strictly as held-out evaluation wells (never included in training) to test pyroptosis generalization, ER-stress specificity, and NLRP3 rescue.
- [ ] **Re-run Module 4 without `StandardScaler`:** Refresh `4.predicting_cell_death_mode/results/` and `figures/` after removing `StandardScaler()` from `utils/modeling.py`.

---

## 4. What Still Needs to Be Done (Prioritized)

1. **Refresh `2.EDA` end-to-end:** Delete the pre-update `pca_*` and `umap_*` cache files in `2.EDA/results/`, run `2.EDA/run.sh` (or `just module 2`), and inspect `4.well_and_positional_effects` + `6.plot_EDA` figures.
2. **Refresh `4.predicting_cell_death_mode` & add held-out evaluation:** Re-run Module 4 without `StandardScaler` in `utils/modeling.py`, and evaluate **Flagellin**, **Thapsigargin**, **UM5856**, and **UM5856+MCC950** as held-out wells.
3. **Experimental design & validation for next plate / manuscript:**
   - Randomize treatments across plate columns/rows to break the column–death-mode confound.
   - Add orthogonal death-mode readouts (e.g., LDH, IL-1β, caspase-3/7) and/or un-imaged control wells to separate phototoxicity from crowding.
