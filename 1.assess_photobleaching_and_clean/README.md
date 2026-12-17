# Module 1: photobleaching and phototoxicity

## Purpose

Separate three causes of change over the 48-hour timelapse (288 frames at 10 minutes per frame), then decide which
timepoints the later modules may use.

| Cause | What it is | How it shows |
| --- | --- | --- |
| photobleaching | the imaging light destroyed the dye | intensity falls |
| phototoxicity | the imaging light damaged the cells | SYTOX rises, cell count falls |
| real biology | the treatment changed the cells | the signal we want |

Only the DMSO control wells can separate the first two from the third,
because they received no drug.

## Notebooks and scripts

Run via `just module 1` (or execute the notebooks in order):

1. `notebooks/0.assess_photobleaching.ipynb` (`scripts/0.assess_photobleaching.py`): tracks per-channel mean cell intensity (z-scored) in the 4 DMSO control wells, computes per-well drift slopes, reports sustained threshold crossings (0.25, 0.5, 1.0 SD for 6 consecutive frames = 1 h), and writes `results/window_recommendation.json` (descriptive only; `config/analysis_window.json` is not modified automatically).
2. `notebooks/1.assess_phototoxicity.ipynb` (`scripts/1.assess_phototoxicity.py`): tracks segmented cell counts (`Metadata_single_cell_count`) and SYTOX Green intensity in the 4 DMSO control wells to separate proliferation/crowding from membrane permeabilization.
3. `notebooks/2.plot_controls.ipynb` (`scripts/2.plot_controls.r`): draws `figures/control_intensity_over_time.png`, `figures/control_cell_number_over_time.png`, and `figures/control_sytox_over_time.png` at 600 dpi.

## What it found

Measured in the control wells, in standard-deviation units. The profiles are
standardized, so a percent change is meaningless: the baseline sits near zero.

| Channel | Control drift | Drift starts | hours in | R2 |
| --- | --- | --- | --- | --- |
| CL488 | rose 1.64 SD | tp 70 | **11.7 h** | 0.96 |
| CL640 | fell 1.27 SD | tp 88 | 14.7 h | 0.84 |
| NucleoLive | fell 0.58 SD | tp 169 | 28.2 h | 0.92 |
| SYTOX Green | rose 0.60 SD | tp 174 | 29.0 h | 0.73 |

Control cell count rises 75% (365 to 638 per field of view) across the
48-hour run.

Three readings worth holding together:

* **SYTOX rises in untreated wells.** By the last timepoint a DMSO well
  reaches the same SYTOX level as a nigericin + LPS well, so the live/dead
  label stops separating late in the run.
* **No mass death in the controls.** The cell count nearly doubles, so the
  SYTOX rise is not the controls dying off.
* **Crowding is a third confound.** A 75% denser field changes intensity on
  its own, alongside bleaching and phototoxicity.

## The proposed window, and why it is not applied

The script proposes timepoints 1 to 69, which at the confirmed interval of
10 minutes per frame is **the first 11.5 hours of a 48-hour run**. It ends
just before the earliest control drift.

That cuts 76% of the data, and it removes most of the window where module 2
and module 4 find their results. It is a proposal for a person to accept or
reject, so nothing is written without `--write-window`.

**What the decision costs, now that it can be stated in hours.** HCI reaches
a balanced accuracy of 0.8 at timepoint 49, which is 8.2 hours, inside the
proposed window. SYTOX does not reach it until timepoint 89, 14.8 hours,
which is outside. So the window keeps the point where HCI becomes usable
and excludes the point where SYTOX catches up. That is favourable to the
hypothesis, which is a reason to be careful about it rather than a reason to
apply it: the cut was chosen from control drift, not from the result, but
it lands where the result lives.

Module 4's own re-run inside this window is in
`death_mode_window69.parquet`, at 15 block shuffles:

| Feature set | Accuracy | Grouping floor | Gain |
| --- | --- | --- | --- |
| HCI | 0.665 | 0.621 | **+0.044** |
| HCI + SYTOX | 0.659 | 0.606 | +0.053 |
| shape | 0.617 | 0.599 | +0.019 |
| SYTOX | 0.435 | 0.537 | **-0.102** |

The directions hold: HCI gains, SYTOX sits below its own floor, and shape's
contribution collapses, which is what the crowding confound predicts.

**But the size of the HCI gain argues against the cut.** An earlier version
of this section reported +0.079 for HCI, taken from a run with 6 block
shuffles that the audit was already flagging as too few to pin the floor.
At 15 shuffles the gain is +0.044, little more than half of it. Meanwhile
HCI gains +0.092 over the early window of the full run, timepoints 1 to 99.

So narrowing to timepoints 1-69 does **not** sharpen the result; it roughly
halves it. That is a reason to leave the window alone, and it is the
opposite of what the earlier inflated number suggested. The machinery to
apply the cut is tested and ready, and the evidence now points away from
using it.

## Open questions

* Is the CL488 RISE photobleaching at all? Bleaching lowers intensity. A
  rise is more likely crowding or biology, so cutting the window at CL488's
  onset may be far too aggressive.
* Should each channel get its own window instead of one shared cut?
* ~~The imaging interval is unconfirmed~~ **Resolved.** The acquisition
  protocol states `Interval="PT10M"` and `Iteration="288"`, so frames are
  10 minutes apart and the run is 48 hours. See the root README. Every
  timepoint above now carries its hour.
