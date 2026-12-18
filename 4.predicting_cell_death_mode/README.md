# 4. Predicting the cell-death mode: HCI (ChromaLIVE) vs SYTOX

Can a well's death mode (apoptosis, pyroptosis, control) be called from HCI features, from SYTOX Green, or from both, and how soon?

**Null hypothesis.** HCI features and single-marker live/dead (SYTOX) features determine a well's death mode equally well.
**Unit of analysis.** The well (6 apoptosis = Staurosporine, 6 pyroptosis = Nigericin+LPS, 4 control = DMSO), 288 timepoints (10 min each, nominal). Whole wells are always held out.

## Notebooks (run in order; the R notebook only draws)

| Notebook | What it does |
|---|---|
| `0.train_model` | the question and design; six feature sets; elastic-net three-class model at every timepoint, 3 folds x 10 repeats; position-only reference models |
| `1.response_curve_ode` | logistic ODE fitted to the accuracy-over-time curve; onset (slope shift), steepest rise, 90% time; well-level bootstrap |
| `2.compare_methods` | paired tests per comparison and window (bootstrap CI, exact sign-flip, Wilcoxon, BH); label-permutation null per method |
| `3.death_mode_information` | per-class recall, confusion, coefficient weight by stain, dose generalization, interval widths |
| `4.bayesian_response_curve_dynestyx` | per-well Bayesian logistic-ODE and ODE+noise fits with [dynestyx](https://github.com/BasisResearch/dynestyx) (needs `uv sync --group bayes`, or `uv pip install dynestyx`) |
| `5.plot_results` (R) | figures of notebooks 0-4 in `figures/` |
| `6.baseline_shape_and_time` | baseline-adjusted (delta) features, a shape-only baseline, and pooled models with time as a variable (hourly timepoints) |
| `7.hierarchical_response_curves` | hierarchical (class-pooled) logistic curves fitted to the raw well features of each stain, onset difference HCI minus SYTOX, posterior predictive check, correlated-error variant; convergence gate. Closed-form solution of the logistic ODE in NumPyro; the dynestyx filter was too slow (CPU and GPU) |
| `8.plot_hierarchical` (R) | `hierarchical_fits.png`, `hierarchical_onset_difference.png` |

New to the ODE curve fits (notebooks 1, 4, 7)? See [ODE_README.md](ODE_README.md) for a plain-English explanation.

Outputs: `results/` (tables), `figures/` (600 dpi PNG). `_superseded/` holds the earlier module 4 outputs and scripts, kept for reference and not produced by these notebooks.

## Feature sets (Nuclei compartment only)

| Set | Contents | Features |
|---|---|---|
| `hci_nuclei` | all Nuclei features of CL488, CL640, NucleoLive + Nuclei AreaShape | 317 |
| `sytox_nuclei` | all Nuclei features of SYTOX Green + Nuclei AreaShape | 135 |
| `nucleolive_nuclei` | NucleoLive Nuclei features + Nuclei AreaShape | 135 |
| `hci_intensity` / `sytox_intensity` / `nucleolive_intensity` | Nuclei Intensity-category features only | 24 / 5 / 9 |

Comparisons: **1a** `hci_nuclei` vs `sytox_nuclei`, **1b** `hci_intensity` vs `sytox_intensity`, **1c** `nucleolive_nuclei` vs `sytox_nuclei`, **1d** `nucleolive_intensity` vs `sytox_intensity`.

## What the results say (details and numbers in each notebook's closing cell)

**Q1. Is there a difference?** Yes in accuracy, mostly early. Balanced accuracy (chance 0.33), paired by well:
- 1a nuclei profile: HCI better in every window, +0.09 / +0.17 / +0.08 / +0.04 (0-6, 6-16, 16-32, 32-48 h; all BH q <= 0.004).
- 1b intensity only: HCI better early (+0.27, +0.34, +0.17), no difference in the last window (+0.04, q = 0.38).
- 1c and 1d (NucleoLive alone vs SYTOX): NucleoLive better at 6-16 h (+0.16, +0.21); SYTOX equal or better later (1d last window -0.16, not significant after correction).

**Q2. What does each method reveal?** Errors are mostly with the control class. HCI nuclei at 6-16 h: apoptosis 0.97, pyroptosis 0.91, control 0.81 correct. SYTOX intensity is near chance for pyroptosis and control until about 16-32 h. The SYTOX nuclei-profile model is carried by shared nuclear shape features (56-77% of its weight), so the intensity-only comparisons (1b, 1d) are the clean stain-vs-stain test.

**Q3. Quicker or more accurate? More reliable?** HCI is quicker in accuracy terms. The ODE onset (slope shift) of the class-level accuracy curve is 3.6 h (HCI nuclei) vs 11.9 h (SYTOX nuclei), but the bootstrap interval of the difference includes 0 and the per-well dynestyx fits do not identify onset times (credible intervals span the run), so timing is **not** established; the window-accuracy comparison above is the evidence. Reliability: HCI nuclei generalizes best between doses through 32 h; SYTOX intensity reaches 0.74 on an unseen dose only at the end.

## Limits that apply to every result

- **Treatment is confounded with plate column** (apoptosis wells in column 2, pyroptosis in column 3; DMSO in 2-4). Column alone gives 0.69 balanced accuracy.
- **HCI features already classify at t = 1** (0.73-0.76) before drugs can act, against 0.45-0.48 for SYTOX: a well-level offset (position, density, staining). The early HCI lead sits on top of this offset. Notebook 6 ran the baseline-subtracted (delta) feature set: it does not remove the early HCI classification (0.76-0.78 at t = 1), so the early window is not informative about death mode for any set.
- 16 wells, one plate; p-values describe this plate. HCI sets also have more features than SYTOX (317 vs 135; 24 vs 5).
- Upstream feature selection used the whole plate; time is nominal; out-of-fold probabilities are model outputs.
- The effective regularization (C = 1, l1_ratio = 0.5) is fixed, not tuned; no hyperparameter search.
