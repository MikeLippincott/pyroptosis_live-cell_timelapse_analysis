# Module 2: exploratory analysis and mAP

## Purpose

Describe the structure of the data and give the first quantitative result.

**mAP** (mean average precision): for each well, rank every other well by
profile similarity and ask how highly that well's own replicates rank. A
high value means a treatment has a reproducible signature. Unlike a UMAP
picture it is a number with a null distribution, so it can support a claim.

Run per timepoint, it becomes a detection curve. Run on the HCI features and
on the SYTOX features separately, it is a direct test of the hypothesis.

## Scripts

```bash
python scripts/run_map.py --time-step 8 --null-size 200
python scripts/plot_map.py
python scripts/test_hci_advantage.py
```

## What it found

Paired one-sided Wilcoxon of mAP(HCI) - mAP(SYTOX), treated conditions only:

| Window | Mean advantage | p per pair | p per treatment (n=12) |
| --- | --- | --- | --- |
| early, tp < 100 | +0.086 | 3.6e-05 | 0.032 |
| late, tp >= 100 | +0.006 | 0.42 | - |

Per treatment in the early window, the pyroptosis inducers favour HCI
(nigericin + LPS 5 uM +0.222, flagellin +0.11 to +0.12), while UM5856 alone
is the one condition favouring SYTOX (-0.134 at 10 uM).

## Cautions

* **DMSO is drawn as a floor, not averaged in.** A negative control's
  reproducibility is not detection. DMSO scores 0.226, the lowest of any
  treatment.
* **The 0.5 crossing is not a lead time.** "HCI crosses 0.5 at tp 25, SYTOX
  at tp 57" is a threshold crossing on an averaged curve. Module 3 measures
  the per-well version and does not reproduce it.
* **cosine distance ignores magnitude.** A treatment that scales every
  feature equally is invisible to mAP. Pass a different distance to test it.
* **Replicate wells are adjacent on the plate**, so absolute mAP is inflated
  by position. See the README at the repository root.
* **The position confound is UNTESTED for mAP, not cleared.**
  `test_position_encoding.py` tries to measure whether HCI features carry
  more plate position than SYTOX features, which is the specific way the
  layout could manufacture module 2's advantage. It cannot: the plate has
  4 control wells, so leave-one-well-out fits 1,348 features to 3 wells and
  returns an R2 near -1,000. That is an unidentifiable model, not an
  absence of position. The script reports INCONCLUSIVE rather than reading
  a negative R2 as an all-clear.

  Module 4 reaches the same question from the other side and CAN answer it,
  because the death-mode task has its own grouping floor to measure against.
  There the early HCI advantage does survive. Module 2's version of the
  claim does not have that control.
