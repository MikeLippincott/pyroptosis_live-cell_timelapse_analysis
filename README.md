# pyroptosis_live-cell_timelapse_analysis

Analysis of live-cell timelapse image-based profiles of pyroptosis in acute myeloid leukemia (AML) cells (Wave 2, plate 2).

Upstream image processing and profiling (illumination correction, segmentation, tracking, CellProfiler, CytoTable, pycytominer) is in the sibling repository `pyroptosis_live-cell_timelapse`.
This repository starts from the processed profiles.

## Hypothesis

High-content imaging (HCI) stains (ChromaLIVE 488, ChromaLIVE 640, NucleoLive) outperform a single marker (SYTOX Green).
SYTOX Green is the live/dead label.
We hypothesize that the HCI stains detect biological signal **before** SYTOX uptake, and detect it **differently** (they separate death modes that SYTOX cannot).

## Scope (current)

- **Well-level analysis only.** We use the aggregate profiles (stage 12). Single-cell profiles are not used yet.
- Plate 2 only (40x, 4 channels, 40 wells, 4 fields of view (FOV) per well, 288 timepoints).

## Modules

| Module | Purpose |
| --- | --- |
| [`0.download_data`](0.download_data) | Copy the aggregate profiles into `data/`. |
| [`1.assess_photobleaching_and_clean`](1.assess_photobleaching_and_clean) | Measure photobleaching and phototoxicity, then clean the profiles. |
| [`2.EDA`](2.EDA) | Exploratory analysis: PCA, UMAP and mean average precision (mAP). |
| [`3.compare_sytox_to_CL`](3.compare_sytox_to_CL) | Compare when and how HCI stains and SYTOX detect cell death. |
| [`4.predicting_cell_death_mode`](4.predicting_cell_death_mode) | Predict pyroptosis, apoptosis or control from HCI features, SYTOX features, or both. |

The full plan and the open questions are in [ANALYSIS_PLAN.md](ANALYSIS_PLAN.md).

## Data

### Get the data

```bash
bash 0.download_data/download_data.sh                  # use the bandicoot fallback path
bash 0.download_data/download_data.sh /path/to/processed_data
```

The script copies `12.aggregate_profiles/plate_*/aggregate_profiles_*.parquet` (about 1.3 GB) into `data/`.
`data/` is not tracked by git.

If you do not give a source path, the script uses
`/home/lippincm/mnt/bandicoot/live_cell_timelapse_pyroptosis_project_data/processed_data`.

### Files

| File | Rows | Features | Notes |
| --- | --- | --- | --- |
| `aggregate_profiles_from_feature_selected.parquet` | 45,792 | 1,206 | Default input. |
| `aggregate_profiles_from_normalized.parquet` | 45,792 | 2,171 | Use this when a feature you need was removed by feature selection. |

One row is one **well × FOV × timepoint** (median of the single cells in it).

Features per channel (feature-selected file):

| Group | Features |
| --- | --- |
| CL488 (ChromaLIVE, 488 nm excitation) | 274 |
| CL640 (ChromaLIVE, 640 nm excitation) | 260 |
| NucleoLive | 275 |
| SYTOX Green | 256 |
| Shape only (no channel) | 141 |

### Known data problems

| Problem | Effect | Status |
| --- | --- | --- |
| The profiles have **288 timepoints**. The upstream README says images were taken every ~11 min for 20 h, which gives about 109 timepoints. | Minutes per timepoint is unknown, so time axes are in frame numbers until this is fixed. | Open: confirm the imaging interval. |
| `consensus_profiles_*.parquet` files are **byte-identical** to `aggregate_profiles_*.parquet`. | The consensus step did not make a different output. | The download script skips the consensus files. Open: check the upstream pipeline. |
| **Well C3, FOV 1 is missing** (159 of 160 well-FOVs). C3 is a thapsigargin 1 µM well. | C3 has 3 FOVs instead of 4. | Open: expected drop or pipeline failure? |
| Rows are well × FOV × timepoint, not well × timepoint. | "Well level" needs one more aggregation over FOVs, or FOV is kept as a technical replicate. | Open: see ANALYSIS_PLAN.md, Q-G3. |
| Feature selection was done on all channels together. | Channel-specific feature sets (HCI-only, SYTOX-only) are subsets of a selection that saw both. This can bias the HCI vs SYTOX comparison. | Open: see ANALYSIS_PLAN.md, Q4.4. |

## Plate map (plate 2)

| Treatment | Doses | Wells | Expected death mode |
| --- | --- | --- | --- |
| DMSO 0.15% | — | B2, M3, F4, M4 | Control |
| UM5856 | 10, 3 µM | C2–H2 | Pyroptosis? |
| UM5856 + MCC950 10 µM | 10, 3 µM | G4–L4 | Rescued pyroptosis? |
| Nigericin + LPS 1 µM | 5, 3 µM | G3–L3 | Pyroptosis |
| Flagellin | 1, 0.1 µM | N3, O3, B4, C4–E4 | Pyroptosis? |
| Staurosporine | 1, 0.1 µM | I2–N2 | Apoptosis |
| Thapsigargin | 1, 0.1 µM | O2, B3, C3, D3–F3 | ER stress / apoptosis? |

The "Expected death mode" column is a working assumption. It is not confirmed (see ANALYSIS_PLAN.md, Q4.1).
