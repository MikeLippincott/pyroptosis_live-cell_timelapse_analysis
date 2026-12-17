# Module 3: onset timing, SYTOX versus HCI

## Timepoints are 10 minutes apart

Confirmed from the acquisition protocol after this module was written, so
every timepoint below converts: **timepoint n is n/6 hours in**, and the run
is 48 hours.

That settles what this module deliberately left open. It counted SYTOX
departure calls at timepoint 10 or earlier without judging them, because the
interval was unknown. **Timepoint 2 is 20 minutes after imaging starts and
timepoint 10 is 1.7 hours.** A SYTOX departure 20 minutes in is not
pyroptotic death, so those early calls are noise, which is what the
false-positive counts already implied.

In hours, the departure summary reads:

| Readout | earliest | median | calls within 1.7 h |
| --- | --- | --- | --- |
| HCI | 1.0 h (tp 6) | **6.7 h** (tp 40) | 5 |
| SYTOX | **0.3 h** (tp 2) | 3.0 h (tp 18) | 12 |

SYTOX fires earlier and three times as often inside the first 1.7 hours,
while also carrying three times the false-positive rate in conditions
module 4 independently calls control. Firing early in a quiet well is not
detecting sooner.

Purpose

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

**2 wells are seen only by SYTOX; none only by HCI.** This read 5 until it
was checked against `onset_timing.parquet`, which gives 2, as does the
25-against-27 count further down this page. The two statements had
contradicted each other on the same page.

Only the cosine run is stored: both runs write the same file, so
`onset_timing.parquet` holds whichever ran last, and its `Meta_settings`
names the metric. The Euclidean row above comes from a run that is not on
disk, which is why only the cosine row is pinned by a test.

Running it with cosine changes nothing, so the disagreement with module 2 is
not about geometry. The two modules measure different things:

* mAP asks whether a treatment's replicates AGREE with each other.
* Onset asks whether a well has MOVED FAR from the controls.

Both readouts notice that something happened at about the same time. Module
4 shows that only HCI says WHAT happened, and says it early.

## Reconciling with module 4

`reconcile_with_module4.py` checks module 3's onsets against module 4's
labels. The two share no machinery: one is a distance from a control
centroid, the other a classifier over a different label set.

**They agree on which wells are quiet.** All 13 wells that neither readout
ever saw depart are conditions module 4 independently calls control: every
DMSO well, every flagellin 1 uM well, every UM5856+MCC950 well bar one, and
one flagellin 0.1 uM well. No silent well is a condition module 4 calls
pyroptotic or apoptotic.

**The asymmetry is SYTOX false-positiving, not SYTOX detecting more.** This
module reported more wells seen only by SYTOX than only by HCI, which reads
as SYTOX being more sensitive. Counting calls made in conditions module 4
calls control, where a departure is a false positive on the module's own
terms:

| Readout | Fired in | False positives |
| --- | --- | --- |
| HCI | 25 wells | 1 (flagellin 0.1, tp 31) |
| SYTOX | 27 wells | 3 (tp 4, tp 2, tp 10) |

Both wells seen only by SYTOX are such conditions. So SYTOX's apparent extra
sensitivity is noise in quiet wells, not detection.

SYTOX also fires much earlier overall: median onset 18 against HCI's 40, and
12 of its calls land by timepoint 10 against HCI's 5. Whether a departure
that early is biologically possible depends on the imaging interval, which
is unconfirmed, so the script counts rather than judges.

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


## A control well was judged against a threshold it helped set

The envelope is the control wells' mean distance plus three times their
spread, recomputed at every timepoint. The well being scored was in the
pool that scored it: with four controls each supplies a quarter of the
mean, so a control that drifts raises its own threshold and partly hides
itself. Only the false-positive count is affected, and only in the
optimistic direction; treated wells are never in the envelope, so their
onsets do not move.

`--leave-one-out-envelope` excludes each control from its own bound. Both
modes, cosine, at the published settings:

| Readout | Envelope | Wells fired | Control wells that fired |
| --- | --- | --- | --- |
| HCI | shared | 25 | 0 of 4 |
| HCI | leave-one-out | 26 | **1 of 4** |
| SYTOX | shared | 27 | 0 of 4 |
| SYTOX | leave-one-out | 28 | **1 of 4** |

The shared rows reproduce the published file exactly, 25 and 27, which is
how the change is known not to have altered anything else.

**A scratch measurement put this at one extra for HCI and two for SYTOX,
and that asymmetry did not survive the real script: both gain exactly
one.** The scratch harness averaged fields of view differently. It was
right that the effect exists and wrong about its shape, which is the
reason for re-running it here rather than quoting it.

### Two false-positive counts, both correct

This table says 0 of 4 controls fired, while the reconciliation table says
HCI 1 and SYTOX 3. Those count different things and neither is wrong:

- **here**: DMSO wells only, the 4 wells that define the envelope.
- **reconciliation**: every condition module 4 treats as quiet, which is
  DMSO plus both flagellin doses and both MCC950 rescue arms.

The second is the stricter test and the more interesting one. The first is
a sanity check on the envelope itself.
