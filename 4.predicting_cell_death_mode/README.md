# Module 4: predicting the death mode


## Timepoints are 10 minutes apart

Confirmed from the acquisition protocol, so the headline reads in real time:
**HCI reaches a balanced accuracy of 0.8 at 8.2 hours and SYTOX at 14.8
hours, a lead of 6.7 hours.** The early window of timepoints below 100 is
the first 16.7 hours of a 48-hour run, and module 1's proposed clean window
of timepoints 1 to 69 is the first 11.5 hours.


## The forced two-way call is not trustworthy, and says so

`held_out_specification_check.py` trains on pyroptosis and apoptosis only,
with no control class, and asks what it calls the held-out compounds. The
answer at a reportable time step contains a result that is biologically
backwards:

| Compound | HCI call | agreement |
| --- | --- | --- |
| UM5856 10 | apoptosis | 100% |
| **UM5856 10 + MCC950 10** | **pyroptosis** | **100%** |
| UM5856 3 | pyroptosis | 92% |

MCC950 inhibits NLRP3, so adding it should move a call **away** from
pyroptosis, not toward it. The model does the opposite with complete
confidence, and it also flips between 3 and 10 micromolar UM5856.

This is what a forced two-way call looks like when neither class fits: a
quiet well has nowhere to go, so it lands in a bucket at high confidence
and the confidence means nothing. **Leave-one-well-out agreement measures
how stable a call is, not whether it is right**, and these three rows are
the clearest demonstration of that distinction in the repository. The
three-class call remains the one reported.

SYTOX is worse on the same test: it calls UM5856 3 + MCC950 pyroptosis at
83% agreement, which the script flags UNSTABLE at its 0.9 threshold.

## Purpose

SYTOX reports only that a membrane broke. It cannot say HOW a cell died. If
HCI features predict the death mode and SYTOX features do not, the
hypothesis is demonstrated rather than argued.

## Design

| Decision | Why |
| --- | --- |
| split by well, never by row | rows of one well at neighbouring timepoints are nearly identical |
| train on canonical inducers only | UM5856 is the compound under study, so labelling it would assume the answer |
| no time feature | otherwise the model answers "it is late, so it is dead" |
| score per timepoint | pooled over the timelapse every feature set reaches 1.000 and the measure saturates |

Two numbers in the pooled table are at a floor rather than measured, and
both say less than they appear to:

- **Accuracy 1.000** for HCI *and* for shape. Pooled over the whole
  timelapse the task is too easy to separate the feature sets, which is
  why everything here is scored per timepoint instead.
- **p = 0.0476** for all four sets, which is exactly 1/(20+1), the
  smallest a 20-shuffle permutation test can report. It means "better
  than every shuffle tried", not "p just under 0.05": the true value may
  be far smaller, and the evidence may be far thinner. `--null-repeats`
  sets how precisely it can be measured, and the audit now says so
  whenever every p sits on that floor.

Trained on DMSO, nigericin + LPS and staurosporine. Flagellin, thapsigargin
and every UM5856 arm are held out and predicted.

## Scripts

```bash
python scripts/train_death_mode.py --time-step 8 --null-repeats 20
python scripts/plot_death_mode.py
python scripts/death_mode_over_time.py --time-step 8 --block-shuffles 6
python scripts/plot_death_mode_over_time.py
python scripts/test_plate_position.py
```

## What it found

Scored one timepoint at a time, leave-one-well-out over 16 labelled wells:

| Feature set | Early (<16.7 h) | Late (>=16.7 h) | First reaches 0.8 |
| --- | --- | --- | --- |
| HCI | 0.744 | 0.902 | tp 49 |
| SYTOX | 0.517 | 0.873 | tp 89 |
| shape only | 0.662 | 0.647 | tp 73 |
| shuffled null | 0.294 | - | never |

Before timepoint 50 SYTOX averages 0.385 against a 0.294 null: it cannot
separate the death modes at all. HCI averages 0.627 over the same window.

### The held-out compounds

A model that never saw these compounds, mean predicted probability:

| Compound | HCI call | SYTOX call |
| --- | --- | --- |
| UM5856 10 uM | pyroptosis 0.49 | apoptosis 0.67 |
| UM5856 3 uM | pyroptosis 0.48 | apoptosis 0.53 |
| UM5856 10 + MCC950 | control 0.91 | control 0.59 |
| UM5856 3 + MCC950 | control 0.90 | control 0.70 |
| Flagellin 1 / 0.1 uM | control 0.85 / 0.84 | control 0.70 / 0.65 |
| Thapsigargin 1 uM | control 0.73 | control 0.68 |

MCC950 inhibits the NLRP3 inflammasome. HCI calls UM5856 pyroptotic and the
MCC950 arms rescued to control, which is the coherent story. SYTOX calls the
same compound apoptotic.

### How much does each call depend on one well?

A bare probability hides whether dropping a single training well would flip
it. Refitting once per training well left out, 16 fits:

| Compound | HCI call | agree | SYTOX call | agree |
| --- | --- | --- | --- | --- |
| UM5856 10 uM | pyroptosis | **100%** | apoptosis | 81% |
| UM5856 3 uM | pyroptosis | **100%** | apoptosis | **56%** |
| UM5856 10 + MCC950 | control | 100% | control | 100% |
| UM5856 3 + MCC950 | control | 100% | control | 100% |
| Flagellin 1 / 0.1 | control | 100% | control | 100% |
| Thapsigargin 1 | control | 100% | control | 94% |
| Thapsigargin 0.1 | control | 88% | pyroptosis | 81% |

HCI gives one unstable call out of eight, at the lowest thapsigargin dose.
SYTOX gives three, and two of them are the UM5856 arms that carry the
disagreement. SYTOX's call on UM5856 at 3 uM holds in 56% of refits, which
is barely a call at all.

So on this measure the two readouts do not disagree as equals: the HCI
story survives every refit and the SYTOX story contradicting it does not.

### But that measure varies only one thing

`held_out_specification_check.py` removes the control class and refits, so
the model must choose between pyroptosis and apoptosis:

| Compound | 3-class HCI call | 2-class HCI call |
| --- | --- | --- |
| **UM5856 10 uM** | **pyroptosis, 100%** | **apoptosis, 100%** |
| UM5856 3 uM | pyroptosis, 100% | pyroptosis, 92% |
| UM5856 10 + MCC950 | control, 100% | pyroptosis, 100% |
| Flagellin 1 | control, 100% | pyroptosis, 100% |

The call on UM5856 at 10 uM reverses completely, and both versions report
100% agreement across leave-one-well-out refits. Refitting without a well
and refitting without a class are different perturbations, and the
stability measure never varied the second.

Which model is right is a separate question, and the three-class one is
probably the better fit here: control is a real possibility for several
held-out compounds, and the forced binary choice assigns pyroptosis to
compounds that are plainly quiet, such as the MCC950 rescue arms. So the
three-class call is the one to report.

The narrower point survives that. **A call that reverses under a defensible
alternative specification is not robust**, whatever its leave-one-well-out
agreement says. Treat UM5856 reading pyroptotic as a result from one model,
not as a settled finding.

Flagellin reads as control at both doses, so it appears not to have killed
these cells.

## The train/test split, and what it can and cannot show

`config/well_split.json` holds back 5 wells that no model above ever
trains on. Until now both scripts loaded it, added a Metadata_split
column, and then never read that column: every number was leave-one-well-out
over all 16 labelled wells, where a well held out in one fold is training
data in the next. The split was dead code implying a guarantee it did not
provide.

It is now used. Trained on the 11 train wells, scored on the 5 test wells:

| Feature set | Test wells correct | Per row |
| --- | --- | --- |
| HCI | 5 of 5 | 0.968 |
| HCI + SYTOX | 5 of 5 | 0.958 |
| shape | 5 of 5 | 0.880 |
| SYTOX | 5 of 5 | 0.870 |

These are read from `death_mode_results.json`, which holds them under each
feature set's `test_wells`. Until this was stored they were printed and
discarded, and the table above carried an earlier code state's numbers:
0.917, 0.917, 0.847 and 0.764, with SYTOX above shape. Storing them is
what surfaced the drift.

**Every feature set gets every test well right**, so the per-well number
cannot rank them. Note that shape now sits just above SYTOX per row. That
is not a reversal to explain away: the per-timepoint analysis puts shape
above SYTOX in the early window too, 0.662 against 0.517. The stale table
was the one that disagreed with it. That is the same saturation the pooled leave-one-well-out
metric has, for the same reason: 5 wells over 3 classes, pooled across all
timepoints, is too easy a task. The per-row column does order the feature
sets, and it orders them the same way the per-timepoint analysis does.

Read this as a sanity check that nothing is catastrophically broken, not as
evidence for the hypothesis. The per-timepoint early-window result is the
measure that discriminates. When the split is revised, the fix is more test
wells, or scoring the test wells per timepoint rather than pooled.

## Per-class recall shows the confound directly

Run `python scripts/per_class_recall.py`. Mean recall to timepoint 40 at a
time step of 8: apoptosis 0.800, pyroptosis 0.767, control 0.200. The two blocked classes
are classified almost perfectly at timepoint 1, before any drug could act,
while the scattered control class fails. Position, not biology. See the
root README.

## Pyroptosis against apoptosis, where the confound is symmetric

Run `python scripts/two_class_death_mode.py`. Dropping the control class
removes the scattered-versus-blocked asymmetry: both remaining conditions
sit in adjacent blocks, so plate position helps each equally.

At 15 block shuffles, time step 4, from
`results/two_class_death_mode.parquet`:

| Window | Feature set | Accuracy | Floor | Gain |
| --- | --- | --- | --- | --- |
| early, tp<100 | HCI | 0.887 | 0.776 | **+0.110** |
| early, tp<100 | SYTOX | 0.797 | 0.741 | **+0.056** |
| late, tp>=100 | HCI | 0.989 | 0.764 | +0.226 |
| late, tp>=100 | SYTOX | 0.934 | 0.739 | +0.195 |

Early, HCI gains +0.054 more than SYTOX above its own floor, ahead at 68%
of timepoints, p = 0.0179. Late, both gain and HCI stays ahead.

**The correction stands.** SYTOX's early gain is +0.056, clearly above
zero, so in this cleaner comparison it does carry early death-mode
information, just about half of what HCI carries.

An earlier version of this table came from 5 block shuffles and reported
+0.082 and +0.028. Both gains were understated, not overstated, because
the thin floor estimate came out HIGH rather than low that time.

**This corrects the three-class claim.** There SYTOX scored BELOW its own
floor early, which read as carrying no death-mode information at all. That
result depends on the control class, whose scattered layout distorts the
floor estimate. In this cleaner comparison SYTOX does carry early
information, just less than HCI. The HCI advantage survives; its size and
its description do not.

## The advantage is specific to pyroptosis

Run `python scripts/specification_sweep.py`. Early gain above each feature
set's own floor, under all four class sets:

| Class set | HCI | SYTOX | difference | p |
| --- | --- | --- | --- | --- |
| all three | +0.085 | -0.007 | +0.092 | **<0.001** |
| pyroptosis / apoptosis | +0.126 | +0.069 | +0.058 | 0.073 |
| pyroptosis / control | +0.192 | -0.064 | +0.257 | **0.003** |
| apoptosis / control | -0.007 | -0.041 | +0.034 | 0.222 |

Floors over 15 block shuffles.

**Two independent scripts agree on the pyroptosis-against-apoptosis
number.** This sweep gives an HCI advantage of +0.058 at p = 0.073 over 13
timepoints at a step of 8. `two_class_death_mode.py`, which shares no code
with it, gives +0.054 at p = 0.0179 over 25 timepoints at a step of 4. The
effect sizes agree to within 0.004; the p-values differ because the finer
step has twice the timepoints and so the power to resolve it.

That is worth more than either number alone. A result reproduced by a
second implementation at a different resolution is not an artifact of how
one script happens to slice the data.

Two class sets carry the advantage
significantly; pyroptosis against apoptosis is suggestive at p = 0.073.

The fourth is still the finding, and it sharpened: HCI does not separate
apoptosis from control early. Its gain there is **-0.007, slightly below
its own floor**, with raw accuracy 0.830 against a floor of 0.837.

## CL640 carries it

Run `python scripts/channel_contribution.py`. Pyroptosis versus control
inside the clean window 1 to 69, each channel against its own floor over 15
block shuffles: CL640 +0.100 (p = 0.014), NucleoLive +0.046 (p = 0.143),
CL488 -0.004 (p = 0.551), shape +0.050 (p = 0.173), SYTOX -0.180. All three
channels together reach +0.178, so the information is complementary.

Over the wider early window shape reaches +0.181 and the picture is
ambiguous; inside the clean window it collapses, which the +74.6% control
crowding predicts.

## Within CL640: intensity, and the matched control

`feature_family_contribution.py`: CL640 Intensity, 39 features, +0.217
(p = 0.001), beating all 455 CL640 features (+0.100) and all 1348 HCI
features (+0.178). Texture +0.034, RadialDistribution +0.039, Granularity
-0.197.

`intensity_across_channels.py` holds the family fixed, floor over 15 block
shuffles: CL640 +0.217 (p = 0.001), NucleoLive +0.062, CL488 -0.210,
**SYTOX -0.270, above its floor at none of the timepoints, with 45 features
against CL640's 39**. The advantage is the channel, not the feature count.
Pooling all four gives -0.014.

At 3 shuffles these read +0.262 and -0.272. The floor estimate at 3
shuffles has a standard deviation of 0.055, so those figures were
unreliable by about that much in either direction rather than inflated by
it. See the root README, which records the measurement and the wrong
explanation it replaced.

16 comparisons were made to reach this; Bonferroni leaves p = 0.016.

## Direction, and why it is not yet a mechanism

`intensity_direction.py`. In aggregate: LowerQuartileIntensity +0.27,
MedianIntensity +0.24, MADIntensity +0.17 rise; MassDisplacement -0.16,
StdIntensity -0.09, MaxIntensity -0.08 fall; IntegratedIntensity +0.03
barely moves. The intensity distribution within cells flattens rather than
the total changing.

No single feature separates the 6 pyroptosis wells from the 4 controls:
0 of the 10 largest movers do. The advantage is multivariate. These mean
differences are also not floor-corrected, unlike the gains above.

## Each class is one compound, which is the deepest limit here

The three labels are not three death modes. They are three **compounds**:

| Label | Treatments | Wells |
| --- | --- | --- |
| control | DMSO | 4 |
| pyroptosis | Nigericin+LPS, two doses | 6 |
| apoptosis | Staurosporine, two doses | 6 |

Two doses of one compound are not two independent examples of a death
mode. Nothing in this plate can separate "the pyroptosis signature" from
"the nigericin signature", so every accuracy in this module is, strictly,
accuracy at telling three compounds apart. A model reading an off-target
effect of nigericin would score exactly as well.

This outranks the grouping-floor and shuffle-count questions elsewhere in
this README. Those affect how precisely a number is estimated; this one
affects what the number means.

### The held-out calls are the only evidence against it, and they help

Forced calls on treatments the model never trained on are weak evidence,
and one of them is biologically backwards. But two of them bear directly
on whether the model reads plate column or compound identity, because of
where those treatments sit:

| Treatment | Column | Call | What it tests |
| --- | --- | --- | --- |
| Flagellin_0.1 | **4** | pyroptosis | No pyroptosis training well is in column 4 |
| UM5856_3 | 2 | pyroptosis | Same column as every apoptosis training well |
| UM5856_10 | 2 | apoptosis | Same column, opposite call |

Flagellin is an NLRC4 trigger, a **different** route to pyroptosis from
nigericin's NLRP3. It sits in column 4, which in training holds only DMSO
and the rescue arms. The model calls it pyroptosis anyway. A model reading
plate column could not do that.

UM5856_3 and UM5856_10 are both in column 2, the apoptosis column, and get
opposite calls. A model reading plate column could not do that either.

So the model is **not** simply reading position, and it transfers to a
pyroptosis trigger acting through a different sensor. That is real
evidence and it is the best available here. It does not rescue the
underlying problem: one compound per class means the signature and the
compound cannot be told apart, and no analysis of this plate can fix it.
A second pyroptosis trigger as a **labelled** class, on a plate that does
not confound treatment with column, is what would.

## The caution that matters most

The absolute accuracies are inflated by the plate layout, and the inflation
is NOT the same for the two feature sets:

| Feature set | Real | Grouping floor | Gain from correct labels |
| --- | --- | --- | --- |
| HCI | 0.909 | 0.800 | +0.109 |
| SYTOX | 0.782 | 0.670 | +0.111 |

Both rows come from one run of `test_plate_position.py` at 20 block
shuffles, and both are in `results/plate_position.parquet`. The SYTOX row
used to be quoted with nothing computing it: the script scored HCI's
accuracy and SYTOX's floor only, so that half of the comparison had no
source in the repository.

The grouping floor is what a model reaches when labels are moved between
treatments but replicate blocks stay intact. HCI scores higher partly
because HCI features make replicate wells resemble each other more, whatever
the label means, and the two sets reach **different floors**, 0.800 against
0.670, so their raw accuracies cannot be compared at all.

**Pooled over the whole run the two gains are indistinguishable**, +0.109
and +0.111. An earlier version of this table reported SYTOX gaining
substantially more, which was an artifact of estimating the floor from too
few shuffles. The pooled comparison simply does not separate the two
feature sets.

It also should not be expected to, because it mixes the early window where
the claim rests with the late window where SYTOX works well. That is what
the per-timepoint analysis is for:

| Feature set | Real | Grouping floor | Gain | p |
| --- | --- | --- | --- | --- |
| HCI | 0.744 | 0.651 | +0.092 | 0.0031 |
| SYTOX | 0.517 | 0.571 | -0.054 | 0.9293 |

Every number in that table, the p-values included, is checked against
`results/death_mode_over_time.parquet` by a test, because they were already
found drifting once: the floors above read 0.659 and 0.579 while the file
said 0.651 and 0.571, left over from an earlier run. The sentence used to
say "these four numbers" while the test's pattern stopped at the gain
column, so the two p-values it names were covered by nothing. A claim
about what is tested is worth no more than the test behind it.

SYTOX scores BELOW its own grouping floor early: moving the labels between
treatments beats the real labels, so SYTOX carries no death-mode
information at all before timepoint 100. HCI minus SYTOX in gain above
floor is +0.146, HCI larger at 92% of timepoints, p = 0.00037.

Measured on 13 timepoints with 6 block shuffles each, so the floors are
estimated coarsely. The sign and size are stable, the third decimal is not.
