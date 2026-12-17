# pyroptosis_live-cell_timelapse_analysis

Analysis of live-cell timelapse image-based profiles of pyroptosis in acute myeloid leukemia (AML) cells (Wave 2, plate 2).

Upstream image processing and profiling (illumination correction, segmentation, tracking, CellProfiler, CytoTable, pycytominer) is in the sibling repository `pyroptosis_live-cell_timelapse`.
This repository starts from the processed profiles.

## The imaging interval is 10 minutes, and it is now confirmed

This was the longest-standing open question in the repository, and it is
answered from the microscope's own acquisition protocol rather than from a
README:

    raw_data/plate_2/MeasurementProtocol.xml
      <icm:TimelapsSetting icm:Interval="PT10M" icm:Iteration="288" ...>

`PT10M` is an ISO 8601 duration of ten minutes. `Iteration="288"` matches
both the 288 timepoints in the profiles and `SizeT="288"` in
`MeasurementResult.ome.xml`, so two independent fields agree with it.

**The run is 288 frames at 10 minutes: 48 hours.** This contradicts the
upstream README's roughly 109 frames over 20 hours, and the instrument's
protocol is the stronger source, being what the microscope was told to do.

`config/analysis_config.yaml` now carries `minutes_per_timepoint: 10` with
`minutes_per_timepoint_is_confirmed: true` and the file it came from.
`config.hours(n)` and `config.time_label(n)` convert, and **both return
nothing unless the confirmed flag is set**, so an unconfirmed guess can
never become an axis label or a claim in hours.

Writing the test for that gate found that `Config` already had a SECOND
`minutes_per_timepoint` property, defined later in the class and so
overriding the gated one, which returned the raw value with no check. Had
anyone filled the old null slot in from the upstream README, every timing
claim would have silently acquired the wrong unit. The ungated duplicate is
removed.

### Every timing claim in this file, in real time

| Claim | timepoints | hours |
| --- | --- | --- |
| the whole run | 288 | **48.0** |
| module 1's proposed clean window | 1-69 | **11.5** |
| HCI first reaches 0.8 accuracy | 49 | 8.2 |
| SYTOX first reaches 0.8 | 89 | 14.8 |
| **HCI's lead over SYTOX** | **40** | **6.7** |
| the early window boundary | 100 | 16.7 |
| HCI median departure (module 3) | 40 | 6.7 |
| SYTOX median departure | 18 | 3.0 |
| nigericin 3 + LPS onset spread | 101 | 16.8 |

**HCI reaches usable accuracy about 6.7 hours before SYTOX does.** That is
the claim in the units the experiment was run in.

### It also settles a question module 3 deliberately left open

Module 3 counted SYTOX departure calls at timepoint 10 or earlier without
judging them, because the interval was unknown. **Timepoint 2 is 20 minutes
after imaging starts, and timepoint 10 is 1.7 hours.** A SYTOX departure 20
minutes in is not pyroptotic death; it is noise. That supports the reading
already reached on other grounds, that SYTOX's apparent extra sensitivity
is false-positive calls in quiet wells.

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

## The headline, at the confidence the data supports

**Before cells visibly rupture, HCI sees PYROPTOSIS earlier than SYTOX
does. It does not see apoptosis earlier.**

`specification_sweep.py` scores each feature set's gain above its own
grouping floor under all four class sets, early only:

| Class set | HCI gain | SYTOX gain | difference | p |
| --- | --- | --- | --- | --- |
| all three | +0.085 | -0.007 | +0.092 | **<0.001** |
| pyroptosis / apoptosis | +0.126 | +0.069 | +0.058 | 0.073 |
| **pyroptosis / control** | **+0.192** | -0.064 | **+0.257** | **0.003** |
| **apoptosis / control** | **-0.007** | -0.041 | +0.034 | 0.222 |

Floors over 15 block shuffles, 9 timepoints at a time step of 8.

HCI separates pyroptosis from control by +0.192 above its floor. On
apoptosis against control it is **-0.007: slightly BELOW its floor.** Its
raw accuracy there is 0.830, which reads as strong until the floor is read,
at 0.837.

**Two of the four weakened when the floor was properly estimated.**
Pyroptosis against apoptosis fell to p = 0.073, so it is suggestive rather
than significant, and the comparison reported in an earlier commit of this
file as "+0.054, p = 0.013" used 13 timepoints at 5 shuffles against the 9
at 15 here: it is sensitive to both. Apoptosis against control crossed from
+0.012 to -0.007, which strengthens rather than weakens the conclusion
drawn from it.

So the early advantage is not a general sensitivity to dying cells.
**Everything HCI detects early is carried by the pyroptosis signal**, and
neither readout tells staurosporine-treated wells from controls early.
That fits what the dyes report, since pyroptosis involves rapid membrane
permeabilization and swelling while early apoptosis is subtler.

The claim this supports is narrower and more defensible than the one the
module started with.

### Which channel carries it: CL640

`channel_contribution.py` scores each channel alone on pyroptosis versus
control, inside module 1's proposed clean window of timepoints 1 to 69:

| Channel | features | gain | p |
| --- | --- | --- | --- |
| CL488 | 460 | -0.004 | 0.551 |
| **CL640** | 455 | **+0.100** | **0.014** |
| NucleoLive | 433 | +0.046 | 0.143 |
| SYTOX | 460 | -0.180 | 0.999 |
| shape | 300 | +0.050 | 0.173 |
| HCI, all three | 1348 | **+0.178** | 0.003 |

Floors over 15 block shuffles.

Run over the wider early window instead, shape alone reaches +0.181 and the
picture is ambiguous. Inside the clean window shape collapses to +0.050
(p = 0.173), which is what the +74.6% control crowding predicts, while
**CL640 remains the only single channel that stays significant**. CL488
falls to -0.004: at a properly estimated floor it carries nothing at all.

The three channels together still beat any one of them, +0.215 against
+0.119, so the information is complementary rather than concentrated in
CL640.

**What CL640 reports biologically is not something this analysis can say,
and checking it against the dye's documented behaviour is the obvious next
move.** If it tracks membrane permeabilization, the mechanism and the
statistics agree.

### And within CL640: intensity, 39 features

`feature_family_contribution.py` splits CL640 by feature family, same
window, same comparison:

| Family | features | gain | p |
| --- | --- | --- | --- |
| **Intensity** | 39 | **+0.217** | **0.001** |
| Texture | 156 | +0.034 | 0.210 |
| Granularity | 48 | -0.197 | 0.999 |
| RadialDistribution | 212 | +0.039 | 0.084 |
| CL640, all | 455 | +0.100 | 0.014 |

**39 intensity features beat all 455 CL640 features (+0.100) and all 1348
HCI features (+0.178).** Adding the other 416 dilutes the signal. That
survived the floor correction: both comparisons held when every figure in
this table shrank. So it lies in how much
CL640 signal a cell carries, not how that signal is spatially arranged.

#### The matched control, which is the strongest test here

A 39-feature winner invites the objection that this is dimensionality, not
channel: fewer features cannot memorize which well is which, so they face a
lower floor. Holding the family fixed and varying only the channel settles
it. `intensity_across_channels.py`:

| Intensity features of | n | floor | gain | above floor at | p |
| --- | --- | --- | --- | --- | --- |
| CL488 | 45 | 0.565 | -0.210 | 11% | 1.000 |
| **CL640** | 39 | 0.524 | **+0.217** | 78% | **0.001** |
| NucleoLive | 41 | 0.533 | +0.062 | 67% | 0.106 |
| **SYTOX** | 45 | 0.597 | **-0.270** | **0%** | 1.000 |
| all four pooled | 170 | 0.544 | -0.014 | 56% | 0.551 |

Floor averaged over 15 block shuffles at a time step of 4.

**With MORE features than CL640, SYTOX intensity is above its floor at none
of the 18 timepoints.** The advantage is the channel, not the feature count.

Pooling all four destroys the signal, +0.003, because CL488 and SYTOX
contribute noise the model cannot ignore.

On multiplicity: CL640 was picked after seeing it win among 4 channels and
Intensity among 4 families, so 16 comparisons. Bonferroni leaves p = 0.016.
The matched comparison above was specified before it was run.

### Which direction, and the limit of the mechanism story

`intensity_direction.py` asks whether any one of those 39 features moves
interpretably. In aggregate the pattern is coherent, pyroptosis minus
control in SD units:

| Rises | | Falls | |
| --- | --- | --- | --- |
| LowerQuartileIntensity | +0.27 | MassDisplacement | -0.16 |
| MedianIntensity | +0.24 | StdIntensity | -0.09 |
| MeanIntensityEdge | +0.18 | MaxIntensity | -0.08 |
| MADIntensity | +0.17 | | |
| IntegratedIntensity | +0.03 | | |

The low end and middle of each cell's intensity distribution rise while its
maximum and spread fall, and the total barely moves. That reads as the CL640
signal becoming more UNIFORM within a cell rather than accumulating or
leaving.

**But no single feature is diagnostic.** Checked well by well, the six
pyroptosis wells and four controls overlap on all ten largest movers. The
classifier's +0.262 comes from combining 39 features, so **there is no
single measurement here to take to the bench.**

Two further limits. The per-feature shifts are 0.2 to 0.35 SD. And these
mean differences are NOT floor-corrected, unlike every gain figure above: a
difference between blocked treatment groups can carry plate position, and
nothing in this particular analysis removes it.

What it does give is a direction to look: the SHAPE of the intensity
distribution within cells, not the total. Testing that properly wants
single-cell distributions rather than well aggregates, which module 0
deliberately does not download.

### The general form of the comparison Comparing pyroptosis against apoptosis, where both
conditions sit in adjacent plate blocks so the layout helps each equally,
HCI gains +0.082 above its own grouping floor early against SYTOX's +0.028,
a difference of +0.054 with HCI ahead at 77% of timepoints, p = 0.013.

An earlier version of this README said SYTOX carries NONE. That came from
the three-class setup, which includes the control class, and DMSO is the
only condition whose wells are scattered rather than blocked. That asymmetry
reaches the floor estimate, and there SYTOX scored below its own floor.
Removing it, SYTOX scores above its floor, by less than HCI. Less, not
none.

The claim survives every control built for it: per-well splits, a shuffled
null, per-timepoint scoring to defeat saturation, a per-feature-set grouping
floor for the plate-position confound, a re-run inside module 1's clean
window, and the two-class comparison above where the confound is symmetric
between the classes. On the held-out compounds, HCI calls UM5856 pyroptotic in 100% of
refits while the SYTOX call contradicting it holds in 56%.

What is NOT established: that HCI detects death earlier. Both readouts notice
that something happened at about the same time (module 3). The difference is
in saying what happened, not when.

Reproduce it all with `bash run_all.sh`, then `python check_results.py`.

## Results so far

All results are preliminary. The analysis window is still the full timelapse,
and module 1 proposes cutting it (see below).

### Module 1: the control wells drift without any drug

Measured in the DMSO wells, in standard-deviation units, over 288 timepoints:

| Channel | Control drift | Starts at | R2 |
| --- | --- | --- | --- |
| CL488 | rose 1.64 SD | tp 70 | 0.96 |
| CL640 | fell 1.27 SD | tp 88 | 0.84 |
| NucleoLive | fell 0.58 SD | tp 169 | 0.92 |
| SYTOX Green | rose 0.60 SD | tp 174 | 0.73 |

By the last timepoint an untreated well reaches the same SYTOX level as a
nigericin + LPS well, so the live/dead label stops separating late in the run.
The control cell count rises 75% over the same period, so crowding is a third
confound alongside photobleaching and phototoxicity.

### Module 2: HCI profiles are more reproducible early, uncontrolled

mAP (mean average precision) measures how reproducibly a treatment's profile
matches its own replicate wells. Paired one-sided Wilcoxon of
mAP(HCI) - mAP(SYTOX), treated conditions only:

| Window | Mean advantage | p per pair | p per treatment (n=12) |
| --- | --- | --- | --- |
| early, tp < 100 | +0.086 | 3.6e-05 | 0.032 |
| late, tp >= 100 | +0.006 | 0.42 | - |

Two things this does NOT establish, both of which an earlier version of this
README claimed:

* **It is not a lead time.** "HCI reaches mAP 0.5 at timepoint 25, SYTOX at
  57" is a threshold crossing on a curve averaged over treatments, not a
  per-well measurement of when anything was detected. Module 3 measures the
  per-well version and finds no difference.
* **It is not controlled for plate position.** mAP rewards a well for
  resembling its replicates, and replicates are neighbours on this plate.
  Module 4 showed the two feature sets do not share a grouping floor, so the
  worry is concrete. `test_position_encoding.py` tries to settle it and
  cannot: 4 control wells cannot identify a 1,348-feature regression.

Module 4 asks the same question with a control module 2 lacks, and that is
where the claim rests.

A third limit, and the sharpest: **mAP ranks a rescued control above the
canonical pyroptosis inducers.** Both nigericin + LPS arms score 0.335 and
0.428, inside the range of conditions modules 3 and 4 independently call
quiet, while UM5856 10 + MCC950 reaches 0.465. The averages do separate
(0.330 against 0.633, p = 0.0093), but the ranking fails exactly where the
hypothesis lives, because mAP rewards replicates for AGREEING and a
reproducibly quiet well agrees as readily as a reproducibly dying one.

A likely reason, and a finding in its own right: **nigericin + LPS replicate
wells die badly out of step.** Their HCI onsets are 9, 84 and 110, a spread
of 101 timepoints, while staurosporine and UM5856 replicates depart within
2 to 6 timepoints of each other. Replicates that are in different states at
any given timepoint cannot resemble each other, which is exactly what mAP
penalises, even though the biology is real in every well. Across the eight
treatments, mAP runs opposite to onset spread (Spearman rho = -0.67), but
with n = 8 that is p = 0.071: suggestive, not established.

The practical consequence does not depend on the correlation. **Pooling
nigericin wells by timepoint averages cells in very different states**, so
any per-timepoint statistic over those wells is mixing a well that departed
at timepoint 9 with one that had not departed by 84.

Modules 3 and 4 also corroborate each other. The 13 wells module 3 never saw
depart are exactly the conditions module 4 independently calls control, and
the wells module 3 saw only through SYTOX are all such conditions too, so
that asymmetry is SYTOX false-positiving rather than detecting more. See
`3.compare_sytox_to_CL/scripts/reconcile_with_module4.py`.

### Module 3: the same claim, measured per well, does NOT hold

Module 2 averages a curve over treatments. Module 3 asks the same question
per well: at which timepoint does each readout first see a well leave the
control envelope? Both readouts are reduced to one distance in their own
feature space and judged by the same rule, so SYTOX keeps all 460 of its
features rather than being reduced to a single intensity threshold.

| Measure | HCI earlier? |
| --- | --- |
| Module 2, mAP curves | yes, +0.086 early, p = 0.032 |
| Module 3, per-well onset, Euclidean | no, median lead 0, p = 0.22 |
| Module 3, per-well onset, cosine | no, median lead 0, p = 0.30 |

Running module 3 with cosine, the metric module 2 uses, changes nothing, so
the disagreement is not about geometry. The two modules measure different
things:

* mAP asks whether a treatment's replicate wells AGREE with each other and
  differ from other treatments.
* Onset asks whether a well has MOVED FAR from the controls.

The reading these support together is narrower than "HCI is earlier": both
readouts notice that something happened at about the same time, but HCI
tells the treatments apart sooner. That is consistent with module 4, where
HCI identifies the death mode and SYTOX does not. Treat "HCI detects
earlier" as unresolved, and "HCI is more specific" as the supported claim.

### Module 4: HCI identifies the death mode about 40 timepoints earlier

"Earlier" here is not the claim module 3 just failed to support, and the
two are easy to run together when skimming headings. Module 3 asks when a
well first LEAVES the controls, and finds the two readouts notice that at
the same time. Module 4 asks when a model can first say WHICH death mode
a well is in, and finds HCI gets there 40 timepoints, 6.7 hours, before
SYTOX. A readout can depart from control at the same moment as another
and still carry far more information about what the departure means.
Detection timing is unresolved; identification timing is this table.

Scored one timepoint at a time, leave-one-well-out over the 16 labelled
wells. Scoring the whole timelapse at once is useless here: every feature
set reaches a per-well accuracy of 1.000, so the measure saturates.

| Feature set | Early (tp<100) | Late (tp>=100) | First reaches 0.8 |
| --- | --- | --- | --- |
| HCI | 0.744 | 0.902 | tp 49 |
| HCI + SYTOX | 0.733 | 0.880 | tp 49 |
| SYTOX | 0.517 | 0.873 | tp 89 |
| shape only | 0.662 | 0.647 | tp 73 |
| shuffled labels (null) | 0.294 | - | never |

Paired by timepoint, HCI minus SYTOX:

| Window | Mean advantage | HCI wins | p |
| --- | --- | --- | --- |
| early, tp < 100 | +0.226 | 85% | 0.00049 |
| late, tp >= 100 | +0.029 | 39% | 0.037 |

Before timepoint 50 SYTOX averages 0.385, barely above the 0.294 null: it
cannot tell the death modes apart at all. HCI averages 0.627 over the same
window. The two converge once cells are visibly dead.

This is the measure that resolves the module 2 and module 3 disagreement.
Both readouts notice that something happened at the same time (module 3),
but HCI says WHAT about 40 timepoints sooner.

### Module 4: the held-out compounds

A model trained only on DMSO, nigericin + LPS and staurosporine, then asked
about compounds it never saw. HCI alone beats HCI + SYTOX, so SYTOX adds
nothing to a death-mode call.

HCI and SYTOX disagree about UM5856, and the HCI story is the coherent one:
HCI calls UM5856 pyroptotic and calls the MCC950 arm rescued to control,
which is what an NLRP3 inhibitor should do. SYTOX calls it apoptotic.

Flagellin reads as control at both doses, so it appears not to have killed
these cells.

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

## The plate confound, seen directly

`4.predicting_cell_death_mode/scripts/per_class_recall.py` splits the
headline balanced accuracy into its three classes. The average hides this:

| Class | Mean recall to tp 40 | Wells |
| --- | --- | --- |
| apoptosis | 0.750 | two adjacent blocks |
| pyroptosis | 0.717 | two adjacent blocks |
| **control** | **0.275** | **B2, F4, M3, M4, scattered** |

Sampled at a time step of 4, which is what `run_all.sh` runs and what
`per_class_recall.parquet` records. This table previously read 0.800,
0.767 and 0.200 from a step-8 run, and the sentence here compared those
against a step-24 run whose numbers no file holds. The comparison is
dropped rather than restated: the point it was making, that the two dying
classes are recalled far better than the controls, is visible in the
table itself at every sampling tried.

At timepoint 1, before any drug could have acted, HCI already classifies the
dying treatments at 83 to 100 percent. There is no biological signal to find
that early, so that is not detection: it is the model recognizing which
wells are which, which on this plate is the same as recognizing where they
sit.

The one class that fails is the control, and DMSO is the one condition whose
wells are scattered rather than blocked. Plate position cannot identify it,
so it does not get the free accuracy the others do.

That is the confound visible directly rather than inferred, and it is why
the headline number is the GAIN above each feature set's own grouping floor
rather than the raw accuracy. The gain is correctly near zero at timepoint 1.

## How the infrastructure checks itself

Every script that produces a number a README quotes writes a **stamped**
parquet: the analysis window it ran under, and the settings it used.
`check_results.py --strict` reads those stamps and fails when any file
does not describe the window in force, when a run is too coarse to
publish, or when its grouping floor came from too few block shuffles.
`run_all.sh` ends on that check, so the pipeline cannot report success
while leaving a stale result behind.

Beyond the audit, the test suite enforces rules the audit cannot see:

| Rule | Why it exists |
| --- | --- |
| No script pins a timepoint range to a literal, by comparison or by stride | Five did, silently ignoring the configured window |
| Every stated number matches the file that produced it | Numbers in four tables had drifted from their sources |
| A script writing results at module level refuses to be imported | One import overwrote a real result with a smoke run |
| Every script writing results takes `--output`, and uses it | Two exploratory runs destroyed published files |
| Every stamped script appears in `run_all.sh` | A stamped file nothing regenerates goes stale forever |
| A script other scripts import does nothing at module level | Six scripts imported `build_model` from a script; it now lives in `utils.models` |
| A label covering one compound is documented as such | All three did, and it was written down nowhere |
| A path flag is honoured by every read of that file | One flag was honoured in one place and ignored in another |
| Reading outside the shared window is justified in the code | Three do it on purpose; a fourth should have to argue for it |
| A script whose module quotes an effect size writes it to a stamped file | Three printed their numbers and wrote nothing |
| The audit reads every format that appears under `results/` | The two most-quoted result sets were JSON, which it ignored |
| A p-value sitting on its permutation floor is reported as such | All four pooled p-values were 1/21 and read as "just under 0.05" |
| A figure is drawn after the results it plots | A regenerated result with an un-redrawn figure passed every other check |

A refactor is checked by re-running a script at its **published settings**,
read from the stamp, and diffing every numeric column against the file on
disk. Moving `build_model` into `utils` came back at 0.00e+00 across both
scripts tried. The first attempt compared a step-8 run against a step-4
file and reported a changed row count, which was my comparison being wrong
rather than the code: the stamp records the settings precisely so a
re-run can match them, and I had not read it.

Each of these was written after the thing it prevents had already
happened, which is the honest account: none was foreseen.

### Three block shuffles are too few, and I got the reason wrong

The grouping floor was averaged over 3 block shuffles, and at that count the
gain figures moved by up to 0.1 between time steps. Raising it to 15 steadied
them and also moved them, in this instance so that the floor came out higher
and the gain smaller.

For CL640 Intensity, pyroptosis versus control at a time step of 4:

| Shuffles | floor | gain |
| --- | --- | --- |
| 3 | 0.478 | +0.262 |
| 15 | 0.524 | **+0.217** |

I read those two rows as a systematic bias, wrote that "too few shuffles
under-sample the accuracy reachable from replicate grouping alone", and
repeated it in ten places including the audit's own warning text.

**That was wrong, and measuring it says so.** Twelve floor estimates at
each shuffle count, on the same data:

| Shuffles | Mean floor | Spread (sd) | Bias against 30 |
| --- | --- | --- | --- |
| 3 | 0.781 | **0.055** | +0.001 |
| 5 | 0.773 | 0.041 | -0.007 |
| 10 | 0.789 | 0.032 | +0.009 |
| 15 | 0.787 | 0.029 | +0.006 |
| 30 | 0.780 | 0.023 | 0.000 |

The mean barely moves. **The spread is what shrinks**, from 0.055 to
0.023. A thin floor estimate is not systematically low; it is noisy, and a
gain computed from one can be wrong by about 0.05 in **either** direction.

The 0.478-against-0.524 pair that started this is a 0.046 difference where
the standard deviation at 3 shuffles is 0.055. It is less than one
standard deviation. I took a single draw from a wide distribution, called
it a bias, and supplied a mechanism for it.

Two things follow. The threshold stands, for the corrected reason: more
shuffles buy precision, not an unbiased estimate they already had. And any
number quoted from an earlier commit of this file is **unreliable** by
roughly 0.05, not inflated by it. Every gain here was regenerated at 15
shuffles rather than adjusted, so no figure in this README was ever
corrected using the wrong mechanism.

#### Which way does floor noise move the p-value?

Having been wrong once about a direction, the next question was checked
before it was asserted. The gain is accuracy minus floor, tested per
timepoint with a paired Wilcoxon. Noise in the floor adds variance to each
paired difference without moving its mean, so the reasoning says the test
should get harder to pass, and the significant results already reported
should be conservative.

Measured on the pyroptosis-against-apoptosis comparison, 25 timepoints:

| Shuffles | Mean gain | sd of gain | p |
| --- | --- | --- | --- |
| 3 | 0.067 | 0.092 | 0.0021 |
| 5 | 0.099 | 0.098 | 0.0001 |
| 10 | 0.108 | 0.097 | <0.0001 |
| 15 | 0.092 | 0.080 | <0.0001 |
| 30 | 0.088 | 0.073 | <0.0001 |

The mean gain does not trend; it bounces between 0.067 and 0.108, which is
what an unbiased noisy estimate looks like. The spread falls, but only
from 0.092 to 0.073, because most of that variance is genuine
timepoint-to-timepoint variation rather than floor noise. The p-value
improves.

**That is suggestive and it is not proof, because this is one run at each
shuffle count.** A single draw per level is exactly the evidence that
misled the bias claim above, and the same caution applies to reading this
table: the direction is consistent with the reasoning, and establishing it
would need the repeats that the bias measurement used.

What can be said without over-reading: there is no mechanism by which
floor noise would make the test anti-conservative, and nothing here
suggests one. The significant results are not at risk from it. The claim
that they actively understate their case is **not** established.

The conclusions are unchanged. CL640 Intensity stays strongly positive and
significant; SYTOX Intensity stays strongly negative and above its floor at
none of the timepoints.

### A column that no script produced, and that was mislabelled

Both READMEs carried a column headed **"First holds 0.8"** reading 49, 49,
73 and 89. No script produced those numbers: I computed them by hand and
typed them in, which is the same unreproducibility this file complains
about elsewhere.

They were also mislabelled. They are the first timepoint each set
**reaches** 0.8, which is not holding it. HCI reaches 0.8 at timepoint 49
and then dips to 0.78 once, at timepoint 201, so the first timepoint from
which it never falls below is 209. The numbers are right; the verb was not.

`death_mode_over_time.py` now reports both definitions, so the difference
is visible rather than hidden behind a word, and the column is renamed to
"first reaches 0.8".

### The pipeline was reporting success while leaving a stale headline

The first end-to-end run of `run_all.sh` after all of the above **exited 0
with a STALE headline**, for two reasons that each hid the other:

- it passed `--block-shuffles 6` to `death_mode_over_time.py`, a literal
  left behind when the other scripts were given a `CHECK_SHUFFLES`
  variable, and 6 is below the threshold the audit enforces;
- it then called `check_results.py` without `--strict`, so the audit
  printed STALE and the script reported success anyway.

Fixing either alone still leaves a pipeline that can lie about its own
result, so both are fixed and a test covers both. `run_all.sh` now ends in
`check_results.py --strict`, and passes no literal shuffle count.

**A green run that is not green is worse than a red one**, and nothing but
running the whole thing end to end would have shown it: every individual
script was correct, and the audit was correct, and the wiring between them
was not.

### Six scripts would have clobbered their own results if imported

The experiment that corrected the bias claim imported
`two_class_death_mode` to reuse its data. That module does all its work at
module level, writing its results file as it goes, so the import silently
replaced a real 25-timepoint run with a 6-timepoint smoke run. The audit
caught it, but only afterwards.

Six scripts in module 4 have that shape. Each now **refuses the import**
with a message saying why, and a test keeps them that way: any script
calling `write_results` outside a function must carry the guard.

Rewriting that experiment to stop importing the script introduced a
second bug immediately: it re-typed module 4's leave-one-well-out scorer
rather than sharing it, dropped the seed argument `build_model` requires,
and failed at the first call. The scorer now lives in
`utils.leave_one_well_out_score` and both the experiment and its test use
it. **A scorer copied between scripts is a scorer that drifts between
them**, which matters more than the duplication: two scripts reporting the
same quantity have to compute it the same way. `two_class_death_mode.py`
still carries its own copy, which is the next thing to remove.

**That hazard is now closed.** Every script writing stamped results takes
`--output`, twelve of them, and a test asserts both that the flag exists
and that it is **wired**: a first attempt added the argument to six
parsers without connecting it to the write, which promises a protection
that is not there and is worse than no flag.

Wiring it exposed one more thing, and I fixed it twice before getting it
right. Scripts printed the file they had written with `relative_to(...)`,
which raises when the path is not inside the repository, which is exactly
where `--output` can point. The run then crashed *after* the write had
succeeded: correct file, failure exit code.

The first fix grepped for two spellings of that call and repaired four
scripts. **There was a third spelling, `relative_to(repo_root())`, in
twelve more places**, and the full pipeline found it by crashing on a
relative `--output` path, which fails the check even though it is inside
the repository. All of them now use `utils.describe_path`, which handles
a relative path, an absolute one inside the repository, and one outside
it.

The lesson is about the fix, not the bug: grepping for the spellings I
remembered writing found a third of them. Counting all the call sites
first would have found all of them.

### Where the drift was, and why

Module 2 reproduces its README exactly: the per-treatment mAP table and
the paired early advantage of +0.086 at p = 3.6e-05 both recompute from
`map_over_time.parquet` to the stated digits.

Module 3 did not. It stated **5 wells are seen only by SYTOX** two
paragraphs above a table giving 25 wells for HCI and 27 for SYTOX, a
difference of 2, and its own file gives 2. Both statements sat on the same
page, and the readings that matter, the onset medians and the false
positives, were all correct.

So the diagnosis that drift lives only where files are re-run was too
tidy. Module 3's error is a different kind: not a number left behind by a
re-run, but one that was never right and was never checked, in a sentence
nobody reread because the table beside it looked fine.

What the two share is that **a number living only in prose has nothing to
disagree with**. Seven tests now pin stated numbers to the files that
produce them, across modules 2, 3 and 4, including one that checks a
README against itself.

### Death mode is perfectly confounded with plate column

Checked directly against the data rather than assumed:

| Class | n wells | plate columns |
| --- | --- | --- |
| pyroptosis | 6 | **3, only** |
| apoptosis | 6 | **2, only** |
| control | 4 | 2, 3, 4 |

**Every pyroptosis well is in column 3 and every apoptosis well is in column
2, with no overlap.** This is a property of the plate layout, so no
train/test split can break it: the first-pass split is stratified 3/4/4
train and 1/2/2 test, and its test pyroptosis wells are still column 3.
Resplitting cannot help, and neither can a better-chosen seed.

**The test set is thin enough to be decorative, and control thinnest of
all.** One control well means well-level control recall can only be 0% or
100%, with nothing in between, so balanced accuracy over the five test
wells takes very few distinct values. This is why every headline number in
this repository comes from leave-one-well-out cross-validation over the
training wells rather than from that test set.

It follows from the rule rather than from bad luck: `make_split.py` holds
back one well per labelled *treatment*, control is one treatment (DMSO)
while apoptosis and pyroptosis are two each. DMSO also has a fourth well
that the uniform rule never uses. By the flag's own stated criterion, that
one well per treatment "is the largest value that still leaves 2 wells to
train on", control could give up two test wells and still leave two to
train on, which is what every other treatment already does. That would
remove the coin flip at the cost of halving control's training wells.
Both readings are defensible and the choice is the user's, so the split is
unchanged pending that decision.

**This is the single most important reason the headline statistic is a gain
above a grouping floor and not an accuracy.** The block shuffle moves
labels between treatments with replicate blocks intact, so when the blocks
are plate columns the shuffled model inherits exactly the same positional
information as the real one. Whatever a classifier can learn from column
position is inside the floor, and only what rises above it is attributable
to the biology.

Two things follow that are worth stating plainly:

* A raw accuracy from this plate means little on its own, and the
  per-timepoint accuracies in this repository should never be quoted
  without their floors. The README tables carry both for that reason.
* **A thinly estimated floor is not a minor imprecision here, it is the
  whole measurement.** At 3 block shuffles the floor estimate has a
  standard deviation of 0.055, so a gain of +0.05 is indistinguishable
  from zero. That matters more on a plate laid out like this one, where
  the floor is most of the accuracy, than it would on a randomized plate.

What this design cannot answer is whether a model distinguishing pyroptosis
from apoptosis has learned the death mode or the column, in any absolute
sense. The gain above floor is the best available answer and it is a
comparative one. Breaking the confound needs a plate where treatments are
randomized across positions.

### The figures carry hours

Every plot now has an hours scale across the top and keeps frame numbers
along the bottom, from one helper in `utils/plotting.py`. It adds the scale
**only when the config reports a confirmed interval**, and a test covers
the unconfirmed case: a figure saying "hours" is read as fact, and nothing
on the page tells a reader where that number came from, so a guess must
never reach one.

The death-mode figure is worth looking at now that it has a time axis. In
the lower panel SYTOX sits **below zero gain for roughly the first 12
hours**, meaning moving the labels between treatments does better than the
real labels, while HCI is above zero almost immediately. That is the
hypothesis in one picture, on the axis the experiment was run on.

### The audit is green, and what that did and did not prove

With the headline regenerated at 15 block shuffles, `check_results.py
--strict` reports **every results file and figure matches the window in
force**, and `run_all.sh` now ends on that check, so the pipeline can no
longer report success without it.

One honest caveat about the shuffle guard. It demands at least 10 block
shuffles **per comparison**, and the headline file averages 36 timepoints,
so it was already pooling many shuffle fits. The +0.05 floor bias that
motivated the guard was measured on a single-comparison cross-check at 3
shuffles, where nothing averages it away. The guard is therefore stricter
than it needs to be for averaged files and exactly right for the
cross-checks, and it is left strict: loosening a guard so a file passes is
the wrong direction, and raising the pipeline's shuffle count was the
correct fix in any case.

### The audit now catches a thinly estimated floor

A coarse time step at least shows up as a jagged curve. **A thin floor shows
up as nothing**: the gain is simply too large, and a reader has no way to
see it from the number. So `check_results.py` now flags any results file
whose settings record fewer than 10 block shuffles, and says which way the
bias runs.

Run against the repository as it stood when the guard was added, it flagged
exactly the three files written before the correction:
`channel_contribution.parquet`, `feature_family_contribution.parquet` and
`death_mode_over_time.parquet`. That is an independent confirmation of
which numbers were inflated, rather than my own list of them.

### The audit now catches an underpowered cross-check

A one-sided Wilcoxon over n paired timepoints cannot return a p-value below
1/2**n: at 6 timepoints the floor is 0.016, at 5 it is 0.031. So a
cross-check run too coarsely reports a non-significant p-value for an
effect that is there, which reads as a negative result rather than as too
little data.

That happened in this session. `intensity_across_channels.py` at a time
step of 12 gave 6 timepoints and **p = 0.078 for the effect that is
p = 0.001 at a step of 4**, and the stamped file recorded it. The audit now
flags any results file whose settings record fewer than 8 timepoints, and
names the p-value floor so a reader can see the number carries no
information.

**A test that names files always lags the directory.** Four scripts were
found hardcoding a cutoff, fixed, and a test written naming those four. It
did not catch the fifth, `two_class_death_mode.py`, which had the same bug
and was simply not on the list. The test now walks every script in the
repository and looks for a literal timepoint comparison, so a new script
cannot escape it by not being named. It was verified by planting a script
that violates the rule and confirming the test fails.

Five of them were **hardcoding a cutoff of 69 or 100 timepoints**,
which silently ignored the window in force and defeated the point of
carrying one tunable window in an intermediate file. They now go through
`utils.config.narrowed_timepoints`, which bounds any narrowing by the
configured window. The `--max-timepoint 69` defaults remain, because that
is where the channel result separates from the crowding confound, but they
can no longer reach outside the window.

## The analysis window, and how it reaches every module

`config/analysis_config.yaml` carries the window, and
`utils.load_profiles` applies it **by default**. No script has to remember
to honour it, which is the point: the failure mode worth designing against
is a module quietly analysing a range the configuration does not describe.

Three scripts read the whole timelapse on purpose, each saying why where
the code is:

| Script | Why |
| --- | --- |
| `assess_photobleaching.py` | It decides the window, so it must see every frame |
| `plot_photobleaching.py` | The figure shows the whole run on purpose |
| `make_split.py` | It splits wells, and wells do not depend on the window |

A fourth has to argue for itself in a test rather than appear silently.
`make_split.py` is the one worth spelling out: applying the window there
would make the train/test split depend on it, so narrowing the window
could reshuffle train and test.

**The window is still the full 1-288.** Module 1 proposes 1-69 and nothing
has applied it, because the evidence now argues against: HCI gains +0.044
inside that range against +0.092 over timepoints 1-99. That decision is
yours; the machinery is tested and waiting on `--write-window`.

## Each class is one compound

The three labels are three compounds, not three death modes: DMSO,
nigericin+LPS at two doses, staurosporine at two doses. Nothing here can
separate a pyroptosis signature from a nigericin signature, so every
accuracy is strictly accuracy at telling three compounds apart.

This outranks every estimation question in this README. Those affect how
precisely a number is pinned; this affects what it means.

The held-out calls push back on it. Flagellin, an NLRC4 trigger rather
than nigericin's NLRP3, sits in plate column 4, where training has no
pyroptosis well at all, and the model calls it pyroptosis. UM5856 at two
doses sits in column 2 with every apoptosis well and gets opposite calls.
**A model reading plate position could do neither.** So the model is not
reading position, and it transfers to a different route to pyroptosis.
It does not fix the limit: that needs a second labelled pyroptosis
trigger on a plate that does not confound treatment with column. Module 4
has the detail.

## A limit of this plate's design

Each treatment's replicate wells are adjacent: staurosporine is I2, J2, K2;
nigericin + LPS is G3, H3, I3. Replicate identity, treatment identity and
plate position are therefore the SAME partition of the wells, and no
analysis of this plate can separate them.

How much this matters, measured on the HCI features:

| Labels | Balanced accuracy |
| --- | --- |
| real | 0.909 |
| moved between treatments, replicate blocks kept | 0.800 |
| shuffled per well, blocks broken | 0.294 |
| plate row and column alone, no image features | 0.583 |

Three of those rows come from `plate_position.parquet`. The per-well
shuffle does not: `test_plate_position.py` computes only the block
shuffle, so that row is the early-window null pooled over the four
feature sets in `death_mode_over_time.parquet`, a different analysis
under a different window. It is quoted here because a label shuffle that
breaks the replicate blocks is the right comparison for the two rows
above it, but it is not from the same run, and it was carried as 0.29
when the file gives 0.294.

Most of the accuracy comes from replicate wells resembling each other,
which on this layout cannot be told apart from them being neighbours. The
real labels add **+0.109** on top of that. Quote the +0.109, not the 0.909,
as the part that depends on the labels being correct.

Note the fourth row: **plate row and column alone, with no image data at
all, classify the death mode at 0.583.** That is the confound in its
rawest form.

**The grouping floor is NOT the same for the two feature sets**, so the raw
accuracies cannot be compared directly. Pooled over timepoints:

| Feature set | Real | Grouping floor | Gain from correct labels | p |
| --- | --- | --- | --- | --- |
| HCI | 0.909 | 0.800 | +0.109 | 0.143 |
| SYTOX | 0.782 | 0.670 | +0.111 | 0.095 |

Floors over 20 block shuffles at a time step of 8.

HCI scores higher in absolute terms partly because HCI features make
replicate wells resemble each other more, whatever the label means: its
floor is 0.800 against SYTOX's 0.670. **So the raw accuracies cannot be
compared directly**, and each gain above its own floor is the figure to
read.

#### This table changed three times as the floor was estimated better

| Shuffles, step | HCI gain | SYTOX gain | gap |
| --- | --- | --- | --- |
| few, 24 | +0.123 | **+0.185** | 0.062 |
| 15, 24 | +0.137 | +0.162 | 0.025 |
| **20, 8** | **+0.109** | **+0.111** | **0.002** |

An earlier version of this README read the first row as SYTOX gaining MORE
than HCI from the labels being correct, and drew a conclusion from it. **At
a properly estimated floor the two are equal**, and the apparent SYTOX
advantage was an artifact of a thin floor and a coarse time step. Both
p-values are also non-significant, so pooled there is no difference to
explain in either direction.

That is a cleaner result than either earlier version. Pooled, the two
readouts gain the same amount from correct labels, because **the late
window where SYTOX works well cancels the early window where it does
not**. Splitting by timepoint is what makes the difference visible, which
is why `death_mode_over_time.py` exists and why the claim rests there.

#### Every permutation p in this repository, and its floor

Sweeping for the same problem elsewhere found three p-values of this form,
each bounded by its own resampling count:

| Check | Resamples | Smallest reachable p |
| --- | --- | --- |
| `test_plate_position.py` block shuffle | 20 | 0.048 |
| `train_death_mode.py` shuffled-label null | 20 | 0.048 |
| the per-timepoint Wilcoxon tests | 13 pairs | 0.00012 |

The first two sit right at the boundary. At 20 resamples a permutation p
can only be 0.048, 0.095, 0.143 and so on, so **the only significant value
reachable is the smallest one**, and a single null run matching the real
score moves the result from significant to plainly not. That is a fragile
test rather than a broken one, and both scripts now print a NOTE saying so
where the number is read.

The Wilcoxon tests are bounded by the number of paired timepoints rather
than by resampling, and 13 pairs is ample; the guard in `check_results.py`
covers the case where a coarse run leaves too few.

#### A second p-value floor, found here

This check's p-value is a permutation p, so its smallest possible value is
1/(shuffles+1). **At 15 shuffles nothing can score below 0.0625**, however
large the effect, and both rows above duly came back non-significant
(0.125 and 0.0625) in a way that says nothing about the effect.

That is the same failure as the Wilcoxon floor recorded below, in a
different form, and it was invisible for the same reason: a non-significant
p-value reads as a weak result rather than as an impossible test. The
default is now 20, the minimum at which p < 0.05 is reachable, and the
script prints a NOTE when the count is too low to reach it.

The pooled comparison "HCI beats SYTOX" therefore does not survive on raw
accuracy, since the floors differ. On gain above each own floor the two are
level pooled.

Measured in the EARLY window on its own, where the claim actually rests,
the correction reverses. Per timepoint before tp 100, gain above each
feature set's own grouping floor:

| Feature set | Real | Grouping floor | Gain | Above floor | p |
| --- | --- | --- | --- | --- | --- |
| HCI | 0.744 | 0.651 | **+0.092** | 77% of tp | 0.0031 |
| HCI + SYTOX | 0.733 | 0.640 | +0.093 | 85% | 0.0052 |
| shape | 0.662 | 0.589 | +0.073 | 62% | 0.108 |
| SYTOX | 0.517 | 0.571 | **-0.054** | 23% | 0.93 |

Floors over 15 block shuffles.

**SYTOX scores BELOW its own grouping floor early**, so moving the labels
between treatments does better than the real labels do.

Read on its own that says SYTOX carries no early death-mode information at
all. **An earlier version of this README said exactly that, and it is
overstated.** The three-class setup includes the control condition, whose
wells are scattered rather than blocked, and that asymmetry reaches the
floor estimate. Scoring pyroptosis against apoptosis only, where both sit
in adjacent blocks, SYTOX gains +0.069 above its own floor rather than
falling below it. Less than HCI, not nothing. See the headline at the top
of this file.

HCI minus SYTOX in gain above floor: +0.146, HCI larger at 92% of
timepoints, p = 0.00024.

This table was regenerated at 15 block shuffles and barely moved: at 6 it
read +0.085, +0.083, +0.069 and -0.061, with the difference at p = 0.00037.
The per-timepoint result over 36 timepoints is the sturdiest figure in the
repository. The narrow-window channel tables, computed over 10 wells, were
the ones the floor correction moved.

So the early advantage survives the confound correction, and is cleaner
than the raw accuracies suggested. The pooled comparison fails only because
pooling mixes this window with the late one where SYTOX works well.

### It also survives module 1's proposed window

Module 1 proposes cutting to timepoints 1-69, before any control drift. The
result lives entirely inside that window, so it does not depend on any
timepoint module 1 flagged as suspect:

| Feature set | Real | Gain above own floor | Above floor | p |
| --- | --- | --- | --- | --- |
| HCI + SYTOX | 0.722 | +0.104 | 83% of tp | 0.0024 |
| HCI | 0.711 | +0.079 | 83% | 0.017 |
| shape | 0.637 | +0.015 | 58% | 0.38 |
| SYTOX | 0.463 | **-0.094** | 17% | 0.997 |

HCI minus SYTOX in gain above floor: +0.173, HCI larger at 92% of
timepoints, p = 0.0061.

Two things to read off this. First, SYTOX is still BELOW its own grouping
floor, so it carries no death-mode information in the clean window either.
Second, the shape advantage largely disappears (+0.069 to +0.015, p 0.15 to
0.38), which fits the crowding confound module 1 found: the control cell
count rises 75% over the run, and shape features notice that. The stain
result is not explained the same way.

For the next plate, scatter each treatment's replicates across the plate.
That one change makes the three partitions different and the confound
testable.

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
