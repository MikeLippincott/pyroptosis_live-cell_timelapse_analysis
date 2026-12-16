# Module 1: photobleaching and phototoxicity

## Purpose

Separate three causes of change over a 20 hour timelapse, then decide which
timepoints the later modules may use.

| Cause | What it is | How it shows |
| --- | --- | --- |
| photobleaching | the imaging light destroyed the dye | intensity falls |
| phototoxicity | the imaging light damaged the cells | SYTOX rises, cell count falls |
| real biology | the treatment changed the cells | the signal we want |

Only the DMSO control wells can separate the first two from the third,
because they received no drug.

## Scripts

```bash
python scripts/assess_photobleaching.py                  # report only
python scripts/assess_photobleaching.py --write-window   # also set the window
python scripts/plot_photobleaching.py
```

`--write-window` is deliberate, not the default: the window applies to every
module, so a person decides it after reading the report and the figure.

## What it found

Measured in the control wells, in standard-deviation units. The profiles are
standardized, so a percent change is meaningless: the baseline sits near zero.

| Channel | Control drift | Drift starts | R2 |
| --- | --- | --- | --- |
| CL488 | rose 1.64 SD | tp 70 | 0.96 |
| CL640 | fell 1.27 SD | tp 88 | 0.84 |
| NucleoLive | fell 0.58 SD | tp 169 | 0.92 |
| SYTOX Green | rose 0.60 SD | tp 174 | 0.73 |

Control cell count rises 75% (365 to 638 per field of view).

Three readings worth holding together:

* **SYTOX rises in untreated wells.** By the last timepoint a DMSO well
  reaches the same SYTOX level as a nigericin + LPS well, so the live/dead
  label stops separating late in the run.
* **No mass death in the controls.** The cell count nearly doubles, so the
  SYTOX rise is not the controls dying off.
* **Crowding is a third confound.** A 75% denser field changes intensity on
  its own, alongside bleaching and phototoxicity.

## The proposed window, and why it is not applied

The script proposes timepoints 1 to 69, ending just before the earliest
control drift. That cuts 76% of the data, and it removes most of the window
where module 2 and module 4 find their results. It is a proposal for a
person to accept or reject, so nothing is written without `--write-window`.

## Open questions

* Is the CL488 RISE photobleaching at all? Bleaching lowers intensity. A
  rise is more likely crowding or biology, so cutting the window at CL488's
  onset may be far too aggressive.
* Should each channel get its own window instead of one shared cut?
* The imaging interval is unconfirmed, so every timepoint here is a frame
  number, not a time.
