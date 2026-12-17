# Analysis plan: pyroptosis live-cell timelapse (Wave 2, plate 2)

Status: **draft, round 2** (2026-12-16). Decisions from round 1 are recorded below.
Questions marked **[blocker]** must be answered before that module's code is written.

## Hypothesis

High-content imaging (HCI) stains (ChromaLIVE 488, ChromaLIVE 640, NucleoLive) outperform a single marker (SYTOX Green).
SYTOX Green is the live/dead label.
We hypothesize the HCI stains pick up biological signal **before** SYTOX uptake, and pick it up **differently**.

## Decisions made (round 1)

| Decision | Effect on the plan |
| --- | --- |
| Well-level analysis for now. | No single-cell work, no tracks. |
| Aggregate profiles only. | Only stage 12 is copied (1.3 GB). Stages 10 and 11 stay on bandicoot. |
| Copy the data into this repo's `data/`. | Done. `data/12.aggregate_profiles/plate_2/`. |
| Module 2 renamed `2.UMAP_and_PCA` to `2.EDA`, and mAP added to it. | mAP (mean average precision) gives the quantitative result that UMAP cannot. |
| Module 1 covers photobleaching **and phototoxicity**. | Two different problems; see module 1. |
| Module 4 added: `4.predicting_cell_death_mode`. | Predict pyroptosis / control / apoptosis from HCI, SYTOX, or both. |
| SYTOX is the live/dead label, not the target to beat on its own terms. | Module 3 compares *timing* and *content*, not accuracy against itself. |
| No orthogonal assay data (LDH, IL-1beta) yet. | Death-mode labels come from the treatment, not from a measurement. |

## Data facts (verified in the copied files)

| Fact | Effect |
| --- | --- |
| 45,792 rows = 40 wells x 4 FOV x 288 timepoints, minus one missing well-FOV. | A row is a well x FOV x timepoint, **not** a well x timepoint. |
| **288 timepoints at 10 minutes, so 48 hours.** CONFIRMED from the microscope's own protocol (`raw_data/plate_2/MeasurementProtocol.xml`, `icm:Interval="PT10M" icm:Iteration="288"`). | The upstream README's "every ~11 min for 20 h" (about 109 frames) is wrong. Figures carry hours on a second axis; `utils` withholds hours whenever the interval is not flagged confirmed. |
| `consensus_profiles_*` files are **byte-identical** to `aggregate_profiles_*`. | The consensus step produced no distinct output. The download script skips them. |
| **Well C3 FOV 1 is missing.** C3 is thapsigargin 1 uM. | C3 has 3 FOVs. |
| Feature-selected file: 1,206 features. CL488 274, CL640 260, NucleoLive 275, SYTOX 256, shape-only 141. | Channel splits for the HCI vs SYTOX comparison are feasible. |
| Normalized file: 2,171 features, 465 per channel, evenly. | Use this when feature selection removed a feature a module needs. |

## Global questions

- **Q-G1 [blocker]** "Well level" is ambiguous here, because a row is a well x FOV x timepoint. Which do you want?
  (a) Aggregate the 4 FOVs into one value per well x timepoint, treating FOV as technical noise. n = 40 wells.
  (b) Keep FOV as the unit and treat the 4 FOVs as technical replicates nested in a well. n = 159 well-FOVs.
  Why it matters: (b) gives 4x the rows and better power, but the FOVs within a well are not independent, so any test that treats them as independent will report a p value that is too small.
- **Q-G2** Which is the replicate unit for statistics: the well (3 wells per condition) or the FOV (12 per condition)? With 3 wells per condition, power is low.
- **Q-G3** Which file is the default: feature-selected (1,206) or normalized (2,171)? Proposal: feature-selected for modules 2 to 4, normalized for module 1, because feature selection may have dropped the raw intensity features that photobleaching needs.
- **Q-G4 ANSWERED.** 10 minutes, 288 frames, 48 hours total, read from the acquisition protocol rather than from a README. Corroborated by `SizeT="288"` in `MeasurementResult.ome.xml`. Every duration below that said "20 h" was wrong by more than a factor of two.
- **Q-G5** What is UM5856, and is pyroptosis expected to be NLRP3-dependent, so that MCC950 rescues it? This defines the specificity test.
- **Q-G6** Environment: reuse the upstream repo's `uv` setup, or per-module conda environments as in the apoptosis analysis repo?
- **Q-G7** Will code be ported from `live_cell_timelapse_apoptosis_analysis` (its UMAP, PCA and mAP modules), or written fresh?
- **Q-G8** How was normalization done upstream: per plate, per timepoint, or against DMSO? This changes module 1 completely. If normalization was per timepoint against DMSO, photobleaching is already largely removed and module 1 can only confirm it.
- **Q-G9** Figures: one standard style across modules (a shared plotting helper), or each module's own?

---

## Module 0 — `0.download_data` (done)

**Goal:** copy the aggregate profiles into `data/` from a configurable path, with a bandicoot fallback.

**State:** done. `download_data.sh` copies only `aggregate_profiles_*.parquet` (1.3 GB), skips the identical consensus files, and `data/` is in `.gitignore`.

Questions:
- **Q0.1** Should the script record a manifest (file sizes and checksums) so results can be traced to a data version?
- **Q0.2** Should it be able to also pull the normalized single-cell profiles (stage 10 or 11) behind a flag, for when the analysis goes single-cell later?
- **Q0.3** Should it fetch the plate map from the upstream repo too, so the treatment annotations live with the data rather than being hard-coded in each module?

---

## Module 1 — `1.assess_photobleaching_and_clean`

**Goal:** separate three causes of signal change over time, then clean the profiles.
1. **Photobleaching** — the dye emits less light because the light source destroyed it. A technical artifact.
2. **Phototoxicity** — the light damaged the cells, so they change or die. A biological effect, and a confounder.
3. **Real biology** — the treatment changed the cells. The signal we want.

**Why this is hard:** all three make the DMSO control drift over 48 h. Photobleaching lowers intensity. Phototoxicity can *raise* SYTOX (cells die from the light, not the drug). Both look like a treatment effect.

**Proposed approach:**
1. Per-channel intensity over time in the DMSO wells. Fit decay (exponential or linear on log intensity). Report half-life and percent loss at the last frame.
2. Phototoxicity read from DMSO as well: does SYTOX rise, does cell count fall, do nuclei shrink or round up over time, in wells that got no drug?
3. Compare channels. CL488 uses a 200 ms exposure, 4x the others, so it should bleach and damage most. If CL488 is worst on both counts, that supports a light-dose explanation rather than biology.
4. Decide per channel: no action, correct by the fitted DMSO curve, drop that channel's intensity features, or truncate late timepoints.
5. Clean: apply the existing `cqc` outlier flags, handle the missing C3 FOV 1, flag wells whose cell count collapses.

Questions about **why**:
- **Q1.1 [blocker]** Do you already see photobleaching or phototoxicity in this data, or is this module a precaution? If you have seen it, in which channel?
- **Q1.2** Which is the bigger worry? Bleaching weakens the signal, which costs sensitivity. Phototoxicity *creates* a false death signal, which costs validity. The second is worse for this project's claim.
- **Q1.3** If the DMSO control shows real phototoxic death by 48 h, does that cap how late the analysis can run? Should the plan include "analysis window = frames 1 to N" as an output of this module?
- **Q1.4** Is a corrected dataset a deliverable that modules 2 to 4 consume, or is this module only a report that justifies dropping features?

Questions about **how**:
- **Q1.5 [blocker]** Correct features, or just exclude them? Correcting intensity by a fitted DMSO curve assumes bleaching is the same in treated wells, which is false if treated cells die early and stop bleaching. Excluding is blunt but safe. Which do you prefer?
- **Q1.6** Should the baseline come from DMSO wells only (4 wells), or from all wells' early timepoints, where nothing has happened yet?
- **Q1.7** Texture and granularity features depend on intensity too. Same treatment as intensity features, or assessed separately?
- **Q1.8** How do we tell phototoxicity from the normal growth and crowding of AML cells over 48 h? Do we have a no-imaging or lower-frequency control to compare against?
- **Q1.9** Should the fit be per well, per FOV, or pooled? Per FOV catches uneven illumination, but with 288 points per FOV the fits may overfit noise.
- **Q1.10** What is the decision rule that ends this module? For example: "drop a channel's intensity features if DMSO loses more than 20 percent." Or a judgment call on the plots?
- **Q1.11** Should SYTOX be treated differently? Its signal is *meant* to rise. Fitting a decay to it mixes bleaching with real death.
- **Q1.12** Does the output go to `data/` as a new parquet file, or stay a list of features and timepoints to exclude, applied by each later module?

---

## Module 2 — `2.EDA`

**Goal:** describe the structure of the data and give the first quantitative result. PCA, UMAP and mAP.

**mAP (mean average precision):** for each well, rank all other wells by profile similarity and ask how highly its own replicates rank. High mAP means a treatment has a reproducible profile. It is a number, so unlike UMAP it can support a claim.

**Proposed approach:**
1. PCA. Variance explained, top loadings per component, and whether the main axes are time, treatment or channel.
2. UMAP on the PCA components. Color by treatment, dose, inhibitor, time, well and FOV.
3. Trajectory plots: one line per well through PCA space over time, which is the natural view for a timelapse.
4. mAP per treatment, computed **per timepoint** or per time window, so we get a curve of "how reproducible is this treatment's signature at time t".
5. Repeat PCA, UMAP and mAP on feature subsets: all, HCI-only (CL488 + CL640 + NucleoLive), SYTOX-only, and shape-only. This is the first test of the hypothesis.

Questions about **why**:
- **Q2.1 [blocker]** Is the mAP-over-time curve the key figure of this module? It would directly show the hypothesis: the HCI mAP curve rising before the SYTOX one.
- **Q2.2** mAP against what grouping? Replicate wells of the same treatment and dose? Or the same death mode, pooling treatments? The first measures reproducibility; the second measures death-mode signal.
- **Q2.3** What would make you abandon the hypothesis at this stage? For example, if HCI-only mAP never exceeds SYTOX-only mAP at any timepoint.
- **Q2.4** Is NucleoLive HCI, or a third thing? It is a nuclear stain, so it is closer to a single marker than ChromaLIVE is. Grouping it with HCI may inflate the HCI result.

Questions about **how**:
- **Q2.5** mAP needs replicates. With 3 wells per condition, is the comparison within-well-FOV (12 per condition) instead? That mixes technical and biological replication. Which grouping do you want?
- **Q2.6** One global UMAP across all timepoints, or one per timepoint? Global gives comparable coordinates over time. Per-timepoint shows separation at each moment.
- **Q2.7** Should the embedding include SYTOX features? If it does, the main axis is likely to be "dead", which hides the HCI structure.
- **Q2.8** Does mAP use cosine similarity on all features, or on PCA components? Should features be scaled again at the well level?
- **Q2.9** Does a null or shuffled-label mAP baseline get included? (Recommended: yes, so "high" mAP has a reference.)
- **Q2.10** Which DMSO wells are the reference: all four, or is M4 or F4 positioned differently on the plate and so a possible edge-effect confound?

---

## Module 3 — `3.compare_sytox_to_CL`

**Goal:** show *when* and *how differently* HCI detects the death response, compared with SYTOX.
Since SYTOX is the label, this module is not about beating SYTOX at its own task. It is about earliness and distinct content.

**Proposed approach:**
1. **Define the SYTOX event per well.** Onset time = the first frame where the well's SYTOX intensity passes a threshold set from the DMSO distribution (for example mean + 3 SD), or a change point in the SYTOX curve.
2. **Define the HCI event per well** the same way, in a SYTOX-free feature space: distance from the DMSO centroid using HCI features only, with the same threshold rule.
3. **Compare the two onset times** per well. The hypothesis predicts HCI onset is earlier. Paired test across wells, per treatment.
4. **"Differently" test.** Are the HCI changes correlated with SYTOX, or orthogonal to it? For example: residualize the HCI features against SYTOX intensity and ask whether what is left still separates treatments. If it does, HCI carries information SYTOX does not.
5. Specificity: do the HCI features separate nigericin + LPS from staurosporine, where SYTOX cannot (both end in membrane rupture)?

Questions about **why**:
- **Q3.1 PARTLY ANSWERED.** The interval is confirmed, so earliness can be stated in minutes: the measured median lead of 22 frames is 3.7 hours. Which unit to *report* is still open, and a fraction of the time to SYTOX onset remains the more robust choice, because it does not depend on where the window ends.
- **Q3.2** Which claim is the headline: **earlier** (a lead time) or **different** (separate information)? They need different figures and both are in the hypothesis.
- **Q3.3** If HCI onset is earlier in all treatments including DMSO, that is drift, not detection. Is DMSO the negative control for this test?
- **Q3.4** What lead time would be meaningful biologically? A lead of 2 frames may be statistically clear but scientifically irrelevant.

Questions about **how**:
- **Q3.5 [blocker]** How is "HCI onset" defined? Options: distance from DMSO centroid crosses a threshold, a change point on PC1 of HCI features, or the first frame where a classifier calls the well treated. Each gives a different lead time, so the choice should be fixed before looking at the result.
- **Q3.6 [blocker]** Which features count as HCI? CL488 and CL640 only, or also NucleoLive? And what about the 141 shape-only features? Segmentation used a channel, so shape is not channel-free. Which channel were the masks made from?
- **Q3.7** Should the two onsets use the *same* threshold rule, so the comparison is fair? If SYTOX uses an intensity threshold and HCI uses a multivariate distance, HCI has 800 chances to cross and SYTOX has 1. That alone makes HCI earlier. How do we control this? Proposal: give SYTOX the same multivariate treatment using its 256 features.
- **Q3.8** Is the unit the well or the FOV for onset? Per-FOV onsets could be averaged into a per-well onset with an error bar.
- **Q3.9** Should onset be smoothed first? Well-level curves over 288 frames will be noisy, and a single noisy frame can set a false early onset.
- **Q3.10** How do we handle wells that never reach onset, for example DMSO and rescued wells? Censor them, as in survival analysis?

---

## Module 4 — `4.predicting_cell_death_mode`

**Goal:** predict the death mode (pyroptosis, apoptosis, or control) from HCI features, from SYTOX features, and from both. Compare the three.

**Why this is the strongest test of the hypothesis:** SYTOX reports only that the membrane broke. It cannot say *how* the cell died. If HCI predicts the death mode and SYTOX does not, the claim is demonstrated rather than argued.

**Proposed approach:**
1. Label wells by treatment: pyroptosis (nigericin + LPS, flagellin, UM5856?), apoptosis (staurosporine), control (DMSO), and a decision on thapsigargin and the MCC950 rescue wells.
2. Three feature sets: HCI-only, SYTOX-only, both. Same model, same splits.
3. Split by **well**, not by row, so the model cannot memorize a well. Grouped cross-validation with the well as the group.
4. Report balanced accuracy or macro F1 and a confusion matrix per feature set, and a per-timepoint accuracy curve.
5. Baselines: shuffled labels, and shape-only features.

Questions about **why**:
- **Q4.1 [blocker]** What is each treatment's true death mode? My assumptions need checking:
  - Nigericin + LPS = pyroptosis (standard NLRP3 trigger).
  - Staurosporine = apoptosis (standard).
  - DMSO = control.
  - Flagellin = pyroptosis via NLRC4? Does it work in these AML cells?
  - UM5856 = pyroptosis? This is the compound under study, so its mode may be what we are trying to learn, in which case it cannot be a training label.
  - Thapsigargin = ER stress leading to apoptosis? Or its own class?
  - UM5856 + MCC950 = which label? If MCC950 rescues, it is closer to control. If it does not, it stays pyroptosis. Using it as training data assumes the answer.
- **Q4.2** Should UM5856 and the MCC950 wells be held out as a **test case** rather than training labels, so the model trained on known inducers can classify them? That turns the module into a result rather than a circular fit.
- **Q4.3** Is this per well, per well-timepoint, or per well-trajectory? A per-timepoint model answers "when does the mode become apparent"; a trajectory model answers "can the whole time course be classified".

Questions about **how**:
- **Q4.4 [blocker]** Feature selection upstream was done over all channels together. The HCI-only and SYTOX-only sets are therefore subsets of a selection that saw both, which may favor one. Should we redo feature selection within each channel set, or use the normalized file (465 features per channel, even across channels) for a fair comparison? The even split in the normalized file is a strong argument for using it here.
- **Q4.5** Which model? Logistic regression or elastic net is interpretable and names the features. Gradient boosting is stronger but harder to read. Given that "which features change" is scientifically interesting, I suggest the interpretable one first.
- **Q4.6** How do we keep timepoint leakage out? Rows from the same well at adjacent frames are nearly identical. Grouping by well handles this, but should early and late frames also be split?
- **Q4.7** With only 3 or 4 wells per treatment, grouped cross-validation leaves very few wells per fold. Is leave-one-well-out the right scheme? Should doses be pooled to increase the group count?
- **Q4.8** Should the time axis be a feature, or should a separate model be fit per timepoint? Including time lets the model use "it is late, so probably dead", which is a shortcut rather than morphology.
- **Q4.9** Does the comparison need matched feature counts? HCI has roughly 800 features and SYTOX 256 in the feature-selected file, so HCI may win on count alone. Should SYTOX be compared against a random 256-feature HCI subset as well?
- **Q4.10** What is the success criterion? For example: "HCI-only balanced accuracy is above 0.8 while SYTOX-only is near chance for telling pyroptosis from apoptosis."
- **Q4.11** Should "both" be tested for whether it beats HCI alone? If adding SYTOX to HCI adds nothing, that is a strong statement that SYTOX is redundant.

---

## Measurement problems found while building (round 2)

These were found by running the code, not by reading it. Each one changed a
result.

| Problem | Why it matters | Status |
| --- | --- | --- |
| Percent change on standardized data | The control baseline sits near zero, so a percent change explodes: module 1 reported "-516%". | Fixed: drift is reported in SD units with a linear fit. |
| 9 features are always NaN | AreaShape_NormalizedMoment_0_0, _0_1 and _1_0 are constant by definition, so standardizing them divides by zero. copairs rejected the whole dataset. | Fixed: drop_degenerate_features removes constant and all-NaN features (63 in total). |
| DMSO averaged into the detection curve | A negative control's reproducibility is not detection, so including it hid the contrast. | Fixed: DMSO is drawn as a floor. |
| Accuracy measured per row | Rows of one well are not independent, so 288 rows overstate 16 wells of evidence. | Fixed: a per-well majority vote is reported beside it. |
| **Per-well accuracy saturates** | With 16 wells and 3 classes, EVERY feature set scores 1.000 over the full timelapse, SYTOX and shape included. The measure cannot rank them. | Fixed: scored per timepoint instead, where early timepoints are hard. |
| cosine distance ignores magnitude | A treatment that scales every feature equally is invisible to mAP. | Documented, with the distance made a parameter. |

## Next step

Answer the blockers: Q-G1, Q-G3, Q1.1, Q1.5, Q2.1, Q3.1, Q3.5, Q3.6, Q4.1, Q4.4.
Then I will update this plan and start module 1.
