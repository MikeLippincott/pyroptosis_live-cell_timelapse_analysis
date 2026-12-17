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

---

## Module 2 — `2.EDA` ✅

notebook analyses:

0.PCA ✅
    - calculate the scree too out to the top 50-100 PCs and save all PC dimensions 
1.UMAP ✅
    - calculate the UMAP embedding and save the coordinates
2.mAP ✅
    - calculate the mean average precision and save the result
3.plot_PCA_UMAP_mAP ✅ (`3.prepare_EDA_plot_data` + `5.plot_EDA`)
    - plot the PCA and UMAP embeddings, colored by treatment, and the mAP results
4.well_and_positional_effects ✅
    - Use the PCs to test for well and positional effects, and plot the results.


---

## Module 3 — `3.compare_sytox_to_CL` ✅

use specific features to compare the feature value against time for SYTOX and HCI channels. ✅ `0.feature_over_time` (the three Nuclei intensity measures present in all four stains; baseline-subtracted $\Delta x_{w,t}$) and `1.plot_feature_over_time` (R).

---

## Module 4 — `4.predicting_cell_death_mode` (partly done)

Status of the "How to do it" list below: ✅ elastic net; ✅ coefficients saved (`results/coefficients.parquet`); ✅ CV split by well; ✅ per-timepoint accuracy; ✅ shuffled-label baseline (`permutation_null.csv`); ✅ shape-only baseline and ✅ time as a variable (`6.baseline_shape_and_time`); ✅ baseline-adjusted features (same notebook). Not done: saving the fitted model with joblib, a decision on thapsigargin / MCC950 wells, the secondary-condition evaluation, tests, and a hierarchical dynestyx ODE on raw features.

**Goal:** predict the death mode (pyroptosis, apoptosis, or control) from HCI features, from SYTOX features, and from both. Compare the three.

**Why this is the strongest test of the hypothesis:** SYTOX reports only that the membrane broke. It cannot say *how* the cell died. If HCI predicts the death mode and SYTOX does not, the claim is demonstrated rather than argued.

**Proposed approach:**
1. Label wells by treatment: pyroptosis (nigericin + LPS, flagellin, UM5856?), apoptosis (staurosporine), control (DMSO), and a decision on thapsigargin and the MCC950 rescue wells.
2. Three feature sets: HCI-only, SYTOX-only, both. Same model, same splits.
3. Split by **well**, not by row, so the model cannot memorize a well. Grouped cross-validation with the well as the group.
4. Report balanced accuracy or macro F1 and a confusion matrix per feature set, and a per-timepoint accuracy curve.
5. Baselines: shuffled labels, and shape-only features.


**How to do it:** Use sklearn;s elastic net and save the model and the coefficients. Use the coefficients to identify which features are most predictive of each death mode. Use a CV split by well to avoid overfitting. 

Use time as a variable in the model, but also report the accuracy per timepoint to see if the model is picking up early signals of death mode.
# PLAN.md — Module 4: Predicting Cell Death Mode

## 1. Objective

Implement the `4.predicting_cell_death_mode` analysis module to investigate whether high-content imaging (HCI) features can distinguish pyroptosis-associated, apoptosis-associated, and control treatment conditions.

The central scientific hypothesis is:

**High-content morphological profiling captures treatment-associated signatures that distinguish pyroptosis-associated from apoptosis-associated responses earlier than membrane-permeability measurements (SYTOX), providing complementary information about the temporal progression of cell death.**

The analysis must distinguish three claims:

1. **Classification:** HCI features discriminate treatment-defined classes.
2. **Complementarity:** HCI provides predictive information beyond SYTOX measurements.
3. **Temporal discrimination:** HCI distinguishes treatment-associated classes earlier than SYTOX.

The current dataset contains one independent experimental run, well-level HCI features, matched SYTOX measurements, and time-lapse acquisitions every 10 minutes.

Do not claim individual-cell fate prediction, definitive death-mode identification, or between-experiment generalization.

---

## 2. Agent Permissions and Working Rules

- Inspect and read all relevant repository files, notebooks, documentation, configurations, and data schemas.
- Create and modify Python scripts, notebooks, configuration files, documentation, and tests.
- Install or update dependencies when necessary, using the repository's established environment management approach.
- Execute computational analyses, tests, linting, and validation.
- Do not interact with Git. Do not run Git commands, commit, push, pull, checkout, reset, or modify Git configuration.
- Never overwrite original experimental data.
- Preserve existing pipeline conventions and avoid unnecessary changes outside Module 4.
- Do not invent feature names, treatment mappings, dose assignments, acquisition schedules, or data locations.
- Do not silently discard observations or features.
- Document assumptions and unresolved questions.
- Stop and request clarification when a missing experimental detail materially affects scientific validity.
- Prefer reusable, modular Python code over notebook-only implementations.
- Keep computational outputs, intermediate datasets, and final figures reproducible.

## 3. Scientific Design

### 3.1 Experimental classes

Primary classification:

| Treatment | Assigned class |
|---|---|
| LPS + Nigericin | Pyroptosis-associated |
| Staurosporine | Apoptosis-associated |
| DMSO | Control |

Primary binary classification:
- Pyroptosis-associated versus apoptosis-associated.

Secondary multiclass classification:
- Pyroptosis-associated.
- Apoptosis-associated.
- Control.

Secondary experimental conditions:

| Condition | Intended use |
|---|---|
| Flagellin | Independent pyroptosis-associated treatment generalization |
| Thapsigargin | Exploratory ER-stress response characterization |
| MCC950 rescue | Evaluate suppression of NLRP3-associated morphological signatures |

Do not automatically assign thapsigargin to apoptosis.

Verify the flagellin delivery mechanism and biological context before assigning it to a pyroptosis-associated class.

MCC950 rescue wells must remain separate from primary training and evaluation.

Treatment identity is the current ground-truth label. Describe all model outputs as treatment-associated predictions rather than confirmed biological death modes.

### 3.2 Experimental hierarchy

The modeling observation unit is:

**One well × one timepoint.**

The experimental hierarchy is:

Experiment → Plate → Well → Timepoint.

Individual cells and FOVs have already been aggregated into well-level HCI profiles.

Do not re-aggregate cell-level data unless inspection reveals that the existing well-level profiles are insufficient or incorrectly constructed.

Retain the original well-level features.

### 3.3 Acquisition schedule

Nominal imaging interval: 10 minutes.

Preserve:
- Actual elapsed time.
- Acquisition index.
- Treatment-to-imaging delay.
- Missing timepoints.
- Irregular acquisition intervals.

Do not assume that acquisition index zero represents the exact treatment initiation time.

Do not interpolate missing timepoints by default.

---

## 4. Repository and Data Inspection

Before implementation:

1. Inspect the repository structure.
2. Identify existing Module 4 directories or related analysis modules.
3. Inspect existing HCI feature tables and SYTOX data.
4. Inspect notebooks and scripts that generate well-level profiles.
5. Identify treatment metadata and dose information.
6. Identify the actual timepoint representation.
7. Identify feature naming conventions and biological compartment annotations.
8. Identify the existing Python environment and dependencies.
9. Inspect existing visualization and reporting conventions.

Produce an initial inspection report documenting:

- Data file locations.
- Table schemas.
- Number of wells.
- Number of plates.
- Number of treatment conditions.
- Number of doses per condition.
- Number of timepoints.
- Number of features.
- HCI/SYTOX matching status.
- Missingness.
- Available acquisition metadata.
- Feature provenance.

Do not begin model fitting until data integrity has been established.

### Required data validation

Verify:

- Unique well/timepoint identifiers.
- Consistent treatment labels within wells.
- Consistent dose assignments within wells.
- Matching HCI and SYTOX observation identifiers.
- Expected acquisition frequency.
- Duplicate observations.
- Missing wells and timepoints.
- Missing and non-finite features.
- FOV and cell counts, where available.
- Plate-position distribution by treatment.
- Acquisition-order distribution by treatment.
- Potential treatment/dose/plate confounding.

Generate a machine-readable QC report and human-readable summary.

---

## 5. Data Architecture

Create a canonical well-timepoint metadata table containing:

- `experiment_id`
- `plate_id`
- `well_id`
- `treatment`
- `dose`
- `timepoint`
- `time_minutes`
- `n_fov`
- `n_cells`
- `qc_status`
- `treatment_class`

Use actual existing column names where appropriate and document the mapping.

Maintain separate feature matrices:

1. HCI-only.
2. SYTOX-only.
3. HCI + SYTOX.

All feature matrices must use identical observation identifiers and ordering.

Preserve original feature tables and create derived datasets separately.

Recommended intermediate outputs:

- `well_timepoint_metadata.parquet`
- `hci_features.parquet`
- `sytox_features.parquet`
- `combined_features.parquet`
- `feature_manifest.parquet`

Every output must have a documented schema.

---

## 6. Feature Engineering

### 6.1 Feature families

Identify and map features into:

- Nuclear morphology.
- Non-nuclear morphology.
- Cell shape.
- Organelle morphology.
- Intensity.
- Texture.
- SYTOX.

Use actual feature metadata and segmentation compartment information.

Do not infer biological feature families solely from ambiguous column names.

### 6.2 Feature exclusions

Exclude from predictive features:

- Well identifiers.
- Plate identifiers.
- Treatment labels.
- Dose metadata.
- Acquisition metadata.
- Timepoint metadata, except in explicitly designated temporal models.
- SYTOX-derived features from HCI-only models.
- Features that encode the target label directly.

Retain technical metadata for QC and diagnostic analyses.

### 6.3 Feature ablation

Implement the following feature sets:

| Feature set | Purpose |
|---|---|
| HCI all | Complete morphological information |
| HCI nuclear | Nuclear contribution |
| HCI non-nuclear | Non-nuclear contribution |
| HCI shape | Geometric contribution |
| HCI texture/intensity | Texture and intensity contribution |
| SYTOX | Membrane permeability |
| HCI + SYTOX | Combined information |

### 6.4 Baseline-relative features

Implement both absolute and baseline-adjusted HCI profiles.

For feature \(j\), well \(w\), and timepoint \(t\):

`$$\Delta X_{w,j,t} = X_{w,j,t} - \frac{1}{3}\sum_{s=1}^{3} X_{w,j,s}$$ (the implemented baseline: first three timepoints)`

Verify that baseline measurements precede the biological response being evaluated.

Do not use future observations to construct baseline-relative features.

Retain absolute profiles as the primary representation and baseline-adjusted profiles as a sensitivity analysis.

---

## 7. Dose Handling

Dose information is mixed across treatments.

Do not automatically combine all doses without evaluating dose confounding.

Implement three analyses:

### A. Primary dose-controlled analysis

Identify a scientifically justified primary dose subset based on:

- Experimental coverage.
- Number of wells.
- Comparable dose-response context.
- Biological rationale.
- Data quality.

Do not select doses based on model performance.

If no defensible dose-controlled subset exists, document this and request clarification rather than silently selecting one.

### B. Dose-stratified analysis

Evaluate classification performance separately across available doses.

### C. Dose generalization

Where sufficient wells exist, evaluate training on selected doses and testing on held-out doses.

Ensure all observations from a well remain in one partition.

Document limitations caused by the single experimental run.

---

## 8. Model Development

### 8.1 Primary model

Use elastic-net logistic regression.

Recommended sklearn configuration:

- `LogisticRegression`
- `solver="saga"`
- `penalty="elasticnet"`
- `class_weight="balanced"`
- `max_iter=10000`
- Fixed random seed.
- StandardScaler.
- Median imputation.

Implement preprocessing and modeling in an sklearn Pipeline.

### 8.2 Hyperparameter search

Initial search space:

- `C`: 0.01, 0.1, 1.0, 10.0
- `l1_ratio`: 0.1, 0.5, 0.9

Use nested grouped cross-validation where the number of wells permits.

If nested CV is not feasible, use a prespecified regularization configuration and clearly document the limitation.

Never tune hyperparameters using held-out test wells.

### 8.3 Baselines

Implement:

- DummyClassifier.
- Time-only classifier.
- SYTOX-only classifier.
- Shape-only classifier.

Random or shuffled-label baselines must preserve the well-level grouping structure.

### 8.4 Secondary model

A random forest may be implemented as an exploratory nonlinear comparison.

Elastic-net logistic regression remains the primary model.

Do not expand into extensive model benchmarking without scientific justification.

---

## 9. Cross-Validation

Use grouped cross-validation with `well_id` as the grouping variable.

Initial approach:

`StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`

Before execution, verify that the number of independent wells per class supports the requested folds.

Reduce the number of folds when necessary.

Requirements:

1. All timepoints from a well must remain in the same fold.
2. All modalities must use identical fold assignments.
3. All feature preprocessing must be fitted on training data only.
4. All feature selection must occur inside training folds.
5. Hyperparameter tuning must not access outer test folds.
6. Save training and testing well IDs for every fold.

Do not describe cross-validation folds as independent biological experiments.

The dataset contains one independent experiment. Claims must remain restricted to within-experiment held-out well discrimination.

---

## 10. Primary Analysis: Per-Timepoint Classification

At each acquisition timepoint, independently train and evaluate:

1. HCI-only.
2. SYTOX-only.
3. HCI + SYTOX.
4. HCI nuclear-only.
5. HCI non-nuclear.
6. HCI shape-only.
7. HCI texture/intensity-only.

Primary task:

Binary pyroptosis-associated versus apoptosis-associated classification.

Secondary task:

Three-class classification including DMSO.

Use identical held-out wells for all feature-set comparisons at each timepoint.

Calculate:

- Balanced accuracy.
- Macro F1.
- Per-class precision.
- Per-class recall.
- Confusion matrices.
- ROC-AUC where estimable.
- PR-AUC where estimable.
- Log loss.

Save held-out predictions and class probabilities.

Primary comparison:

$$\Delta BA = BA_{HCI} - BA_{SYTOX}$$

Incremental HCI information:

$$\Delta BA_{incr} = BA_{HCI+SYTOX} - BA_{SYTOX}$$

Do not interpret HCI outperforming SYTOX as automatically demonstrating incremental information. Use the combined-versus-SYTOX comparison for that claim.

---

## 11. Temporal Analysis

This is the primary scientific component of Module 4.

### 11.1 Per-timepoint performance curves

Generate balanced accuracy and macro-F1 curves for:

- HCI.
- SYTOX.
- Combined features.

Use actual elapsed time in minutes.

Plot class-specific recall where possible.

### 11.2 Baseline-relative morphology

Compare:

- Absolute HCI.
- Baseline-adjusted HCI.
- SYTOX.
- Baseline-adjusted HCI + SYTOX.

Use identical folds and observation identifiers.

### 11.3 Pooled temporal model

Train a pooled model with time represented explicitly.

Evaluate:

- HCI.
- SYTOX.
- HCI + SYTOX.
- Time-only.
- HCI + time.
- SYTOX + time.
- HCI + SYTOX + time.

Keep all observations from the same well in one fold.

### 11.4 Temporal generalization

Implement cross-timepoint train/test evaluation.

Examples:

- Early → intermediate.
- Early → late.
- Intermediate → late.
- Late → early.

Train/test wells must be disjoint.

Treat late-to-early evaluation as diagnostic rather than prospective prediction.

### 11.5 Time to discrimination

Calculate the earliest timepoint at which classification reaches a prespecified balanced-accuracy threshold for a prespecified number of consecutive timepoints.

Threshold and persistence criteria must be configurable and documented before evaluating final results.

Include permutation-based baselines and uncertainty.

Report the temporal resolution as 10-minute acquisition intervals, not exact biological onset times.

---

## 12. Feature Interpretation

For each model, save:

- Coefficients.
- Selected features.
- Feature selection frequency across folds.
- Coefficient sign consistency.
- Held-out permutation importance.
- Feature-family ablation performance.

Compare:

1. All HCI.
2. Nuclear-only.
3. Non-nuclear-only.
4. Shape-only.
5. Texture/intensity-only.

Generate:

- Class-specific coefficient heatmaps.
- Feature selection frequency plots.
- Feature-family performance comparisons.
- Temporal feature importance plots.

Do not interpret the largest coefficient as automatically representing the most biologically important feature.

Account for correlated features and standardization.

Use held-out permutation importance as a complementary interpretation method.

---

## 13. Secondary Biological Evaluation

Do not include secondary conditions in primary training.

Train and freeze the primary classifier before evaluating:

### Flagellin

Determine whether the classifier predicts a pyroptosis-associated phenotype.

Verify the flagellin delivery mechanism and biological interpretation.

### Thapsigargin

Evaluate predicted class probabilities.

Do not assume that thapsigargin must be apoptotic.

### MCC950 rescue

Compare predicted probabilities between:

- LPS + Nigericin.
- LPS + Nigericin + MCC950.
- DMSO.

Calculate temporal changes in predicted pyroptosis-associated probability.

Interpret this as an NLRP3-associated rescue analysis, not universal pyroptosis inhibition.

### Out-of-distribution considerations

Assess whether secondary conditions are outside the primary training distribution.

Do not interpret confident predictions as proof of biological generalization.

Document applicability limitations.

---

## 14. Statistical Analysis

Use matched held-out predictions for modality comparisons.

Perform well-level resampling while preserving all timepoints belonging to each well.

Do not independently bootstrap timepoint rows.

Implement well-level label permutation.

For every comparison, report:

- Point estimates.
- Fold-level results.
- Uncertainty.
- Number of wells.
- Number of timepoints.
- Number of independent experiments.

Avoid treating CV folds as independent biological replicates.

Avoid unsupported population-level significance claims.

Prioritize effect sizes and consistency over isolated p-values.

---

## 15. Required Figures

Generate publication-quality figures.

### Figure 1 — Morphological landscape

- PCA of well-level HCI profiles.
- Treatment labels.
- Timepoint representation.
- Dose annotation where useful.

### Figure 2 — Classification performance

- Confusion matrices.
- HCI versus SYTOX versus combined.
- Fold-level performance distributions.

### Figure 3 — Temporal discrimination

- Balanced accuracy versus time.
- HCI, SYTOX, combined.
- Binary and multiclass results.
- Uncertainty representation.

### Figure 4 — Morphological signatures

- Coefficient heatmaps.
- Nuclear versus non-nuclear comparisons.
- Feature selection stability.

### Figure 5 — Early discrimination

- Baseline-adjusted HCI.
- SYTOX temporal profiles.
- Time-to-discrimination comparisons.

### Figure 6 — Biological validation

- Flagellin predictions.
- MCC950 rescue probability trajectories.
- Thapsigargin exploratory predictions.

All figures must be generated from saved analysis outputs rather than manually assembled values.

Clearly distinguish illustrative plots from actual experimental results.

---

## 16. Reproducibility and Output Management

Save:

- Prepared feature tables.
- Feature manifests.
- Fold assignments.
- Model configurations.
- Fitted models.
- Out-of-fold predictions.
- Class probabilities.
- Evaluation metrics.
- Coefficients.
- Feature importance.
- QC reports.
- Figures.
- Final analysis summary.

Use:

- Parquet for feature and prediction tables.
- JSON for configurations and metadata.
- Joblib for sklearn model persistence.
- PNG, SVG, or PDF for figures.

Every model artifact must include sufficient metadata to identify:

- Feature set.
- Classification task.
- Training wells.
- Testing wells.
- Timepoint.
- Dose subset.
- Hyperparameters.
- Preprocessing configuration.
- Software versions.

Do not overwrite source data or original intermediate files.

---

## 17. Testing Requirements

Create tests for:

- Well/timepoint uniqueness.
- Consistent well-level labels.
- HCI/SYTOX matching.
- Feature-set separation.
- Exclusion of SYTOX features from HCI-only models.
- Exclusion of target and metadata columns.
- Group separation between training and test folds.
- Preservation of all well timepoints within a fold.
- Preprocessing fitted only on training data.
- Baseline feature calculation.
- Missing timepoint handling.
- Dose stratification.
- Metric calculation.
- Reproducibility of fold assignments.

Run the tests before full model execution.

Perform a small pilot analysis before running the complete temporal analysis.

---

## 18. Implementation Phases and Completion Criteria

### Phase 1 — Repository and data inspection

Deliver:
- Repository inspection report.
- Data schema report.
- QC report.
- Treatment and dose mapping.
- Feature provenance mapping.

Completion criterion: Data structure and treatment assignments are sufficiently understood to construct the modeling dataset.

### Phase 2 — Feature preparation

Deliver:
- Canonical metadata table.
- HCI, SYTOX, and combined matrices.
- Feature-family manifests.
- Baseline-adjusted features.
- Feature QC figures.

Completion criterion: All feature matrices have consistent well/timepoint identifiers and verified feature provenance.

### Phase 3 — Classification

Deliver:
- Grouped fold assignments.
- Binary classification.
- Multiclass classification.
- Modality comparisons.
- Confusion matrices.
- Saved models and predictions.

Completion criterion: Reproducible held-out predictions are available for all primary feature sets.

### Phase 4 — Temporal analysis

Deliver:
- Per-timepoint performance curves.
- Baseline-adjusted classification.
- Pooled temporal models.
- Temporal generalization.
- Time-to-discrimination analysis.

Completion criterion: All temporal comparisons use matched wells and documented validation splits.

### Phase 5 — Interpretation and secondary validation

Deliver:
- Feature importance.
- Nuclear/non-nuclear ablation.
- Dose sensitivity.
- Flagellin evaluation.
- MCC950 rescue evaluation.
- Thapsigargin evaluation.

Completion criterion: Biological interpretations are supported by saved predictions and documented limitations.

### Phase 6 — Final reporting

Deliver:
- `reports/analysis_summary.md`
- Publication-quality figures.
- Complete model artifact inventory.
- Reproducibility instructions.
- Documented unresolved limitations.

Completion criterion: Another researcher can reproduce the analysis from the documented inputs and configuration.

---

## 19. Final Scientific Interpretation Constraints

The following restrictions must be maintained throughout the analysis and reporting:

1. The labels represent treatment identity, not experimentally confirmed death mode.
2. The observational unit is the well, not the individual cell.
3. Individual-cell fate prediction is not supported because individual cells are not tracked.
4. One independent experiment does not establish between-experiment reproducibility.
5. Temporal classification does not establish cellular commitment to death.
6. HCI outperforming SYTOX does not by itself prove independent information; the combined-versus-SYTOX comparison is required.
7. Dose and treatment effects must be considered separately.
8. MCC950 results must be interpreted in the context of NLRP3 inhibition.
9. Flagellin results must account for its delivery mechanism and inflammasome context.
10. Negative findings must be reported rather than concealed through selective feature or timepoint selection.

## 20. Final Deliverable

The completed Module 4 should provide a reproducible computational framework answering:

1. Can well-level HCI profiles distinguish pyroptosis-associated, apoptosis-associated, and control treatment conditions?
2. Does HCI provide incremental information beyond SYTOX?
3. At what point during the 10-minute acquisition series does HCI distinguish treatment-associated phenotypes?
4. Does baseline-relative morphology improve classification?
5. Are nuclear features particularly informative?
6. Are morphological signatures consistent across different doses?
7. Does the classifier generalize to flagellin-induced responses?
8. Does MCC950 shift the predicted phenotype toward control?
9. Which morphological features are consistently associated with each treatment-defined class?

The primary scientific deliverable is a rigorous comparison of HCI and SYTOX for early discrimination of pyroptosis-associated versus apoptosis-associated treatment responses.

**Implementation priority: data integrity → feature preparation → grouped classification → temporal analysis → biological interpretation.**

Do not prioritize model complexity over experimental validity.
