# Module 3: onset timing, SYTOX versus HCI

## Purpose

Module 2 averages a curve over treatments. This module asks the same
question per well: at which timepoint does each readout first see a well
leave the control envelope?

## The fairness rule

The obvious design is to threshold SYTOX intensity and compare it against a
distance over ~1,300 HCI features. That comparison is rigged: HCI gets 1,300
chances to cross a threshold and SYTOX gets one, so HCI would look earlier
even on noise.

Here both readouts get the same treatment. Each feature set is reduced to
one distance from the control centroid in its own space, and the same onset
rule is applied. SYTOX keeps all 460 of its features.

## Scripts

```bash
python scripts/onset_timing.py                   # Euclidean distance
python scripts/onset_timing.py --metric cosine   # the metric module 2 uses
```

## What it found

| Measure | HCI earlier? |
| --- | --- |
| Euclidean | no, median lead 0 timepoints, p = 0.22 |
| cosine | no, median lead 0 timepoints, p = 0.30 |

5 wells are seen only by SYTOX; none only by HCI.

Running it with cosine changes nothing, so the disagreement with module 2 is
not about geometry. The two modules measure different things:

* mAP asks whether a treatment's replicates AGREE with each other.
* Onset asks whether a well has MOVED FAR from the controls.

Both readouts notice that something happened at about the same time. Module
4 shows that only HCI says WHAT happened, and says it early.

## Three bugs this module had

Recorded because the first two produced a confident, wrong result.

1. Control wells were selected by comparing the treatment name with the
   death-mode label, `"DMSO"` against `"control"`, so no control was found.
2. A fixed threshold from the early baseline was crossed by the controls
   themselves: 40 of 40 wells "departed". That version reported a median
   lead of +20 timepoints at p = 0.0002, entirely an artifact. The threshold
   is now an envelope recomputed at each timepoint from the controls, and a
   control is measured against the centroid of the OTHER controls.
3. Scaling by 4 control wells' baseline spread gave near-zero divisors and
   distances near 1e13. The scale is now taken over all wells and floored.
