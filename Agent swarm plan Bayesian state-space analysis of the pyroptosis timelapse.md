# Agent swarm plan: Bayesian state-space analysis of the pyroptosis timelapse

Dec 18, 2026 · @Mike

## How to run this plan

Nine questions, five workstreams, three gates. No agent makes a claim about real data until the model it is using has been shown to recover known parameters from simulated data.

The swarm is not nine agents on nine questions. Six of the nine questions share one latent-state model, and agents that fit different models cannot compare their numbers. So the work is organised as one blocking foundation phase, one gate, then five workstreams that each own a model variant and a results file.

**Phase 0 (one agent, blocking).** Builds the data contract, the observation reduction, and a shared `dsx_utils` module holding every model constructor. Nothing else starts until this lands.

**Phase 1 (four agents, parallel, synthetic data only).** Each takes one model class and shows it recovers known parameters, or shows it cannot. Agents here are forbidden from loading `data/`. Their output is a go/no-go on each model class and a prior that survives a prior predictive check.

**Phase 2 (five workstreams, parallel).** Each owns one model variant, one output file, and two to three of the nine questions. Workstreams may read each other’s stamped outputs; none may write to another’s.

**Phase 3 (serial).** Cross-checks between workstreams, then the write-up. A workstream whose conclusion contradicts another’s is a Phase 3 finding, not a bug to be quietly resolved by whichever agent notices first.

The rabbit-hole lane runs alongside Phase 2 with its own budget and a promotion rule, so an interesting side question does not stall a workstream or silently become one.

*Diagram: Phase 0 blocks everything; nothing touches real data until the gate (swarm topology · 2 gates, 5 workstreams, 1 side lane)*

Workstream A sits alone between the gate and the other three because it produces the baseline they condition on; E and the rabbit-hole lane hang off to the side because nothing waits on them.

### The one rule that makes the swarm work

Every Phase 2 agent builds its model by calling a constructor in `dsx_utils`, and no agent defines a state-evolution, observation model or scorer inline. An agent that needs a model the constructors do not cover files a change request against Phase 0 and waits, rather than writing its own.

This is not tidiness. The repository already learned it the expensive way: a scorer copied between two scripts drifted between them, and the fix was moving it into `utils.leave_one_well_out_score` so both callers compute the same quantity the same way. A swarm reproduces that failure five times over in parallel unless the constructors are shared from the first commit.

### What every agent is told at the start

The imaging interval is confirmed at 10 minutes per timepoint from `raw_data/plate_2/MeasurementProtocol.xml`, so 288 timepoints is 48 hours. Agents report time in hours through `config.hours(n)`, never in frame numbers alone, and never by multiplying by 10 themselves.

## Non-negotiables every agent inherits

The repository’s test suite encodes rules that were each written after the failure they prevent had already happened. A swarm writing new scripts bypasses those tests unless the rules are restated as agent instructions. These are not suggestions; a workstream that breaks one is rejected at Phase 3 regardless of its result.

| Rule | Why it exists | Checked by |
| --- | --- | --- |
| Every script writing results takes `--output` and is wired to use it | Two exploratory runs destroyed published files; a later fix added the flag to six parsers without connecting it to the write | Existing test; extend to `5.ssm/` |
| A script other scripts import does nothing at module level | Six scripts wrote their results on import, replacing a 25-timepoint run with a 6-timepoint smoke run | Existing test, extended to new scripts |
| No timepoint range pinned to a literal, by comparison or by stride | Five scripts hardcoded a cutoff of 69 or 100 and silently ignored the configured window | `utils.config.narrowed_timepoints`; the test walks every script |
| Every stated number matches the file that produced it | Numbers in four tables had drifted from their sources; module 3 stated 5 wells where its own file said 2 | `check_results.py --strict` |
| A permutation p-value sitting on its floor is reported as such | All four pooled p-values were 1/21 and read as just under 0.05 | Existing guard; see the new MCMC version below |
| Every stamped script appears in `run_all.sh` | A stamped file nothing regenerates goes stale forever | Existing test |
| Paths printed through `utils.describe_path` | Three spellings of `relative_to(...)` crashed after a successful write | Existing test |

### Five gates added for the Bayesian work

These have no analogue in the classifier pipeline, and each closes a way of being confidently wrong that MCMC makes easy.

1. **No real-data claim without simulation-based calibration.** Before a model class is fitted to `data/`, it must recover its own known parameters from data it generated, at the same well count, timepoint count and noise level. A model that cannot do that on synthetic data is not measuring anything on real data; it is reporting its prior. This is the Bayesian analogue of the grouping floor, and it occupies the same place in the argument.
2. **Convergence is reported, never assumed.** Every stamped posterior file records R-hat and effective sample size per parameter, and the audit fails the file if any R-hat exceeds 1.01 or any bulk ESS falls below 400. A posterior from four chains that did not mix is not a posterior.
3. **A credible interval is not a confound correction.** Every pyroptosis well is in plate column 3 and every apoptosis well in column 2, with no overlap. A tight posterior on a treatment effect fitted only to the labelled wells is a tight posterior on treatment-or-column, and saying so is mandatory in every file that reports one. Workstream D exists because the unlabelled wells are the only lever on this.
4. **Prior predictive check before posterior inference.** An agent draws from the prior, simulates trajectories, and confirms they span the observed data’s range without being absurd. A prior that cannot generate the data cannot be updated into a credible claim about it.
5. **Pre-registration of the falsification criterion.** Before running the fit, each agent writes to `pre_registration.md` in its own directory: what it expects, what result would falsify its hypothesis, and what it would conclude from each of at least two outcomes. This is cheap, and the repository’s history is a list of claims that weakened when examined more carefully. An agent whose file says only what it hopes to find has not pre-registered.

### One thing agents must not do

No agent re-runs or re-reports the existing classifier results. Those numbers are settled, stamped, and audited. The state-space work is a second, independent line of evidence, and its value depends on it being independent. An agent that finds itself tuning a model until it agrees with the +0.217 CL640 gain has stopped doing inference.

## Phase 0: foundation, one agent, blocking

One agent, working alone, in a new module `5.state_space_models/`. Nothing in Phase 1 or 2 starts until all six deliverables land and the existing audit passes. Expect this to be the longest single-agent stretch in the plan, and resist the urge to parallelise it: five of the six deliverables are decisions that every later agent depends on, and a decision made twice is two incompatible decisions.

### Deliverable 1: the data contract

A single loader producing a `(well, timepoint, channel)` array with a documented well index, from `aggregate_profiles_from_feature_selected.parquet`. The open question the README records as Q-G3 must be answered here and recorded, not deferred: FOV is either averaged into the well or kept as a nested plate level, and Workstream E needs it kept, so keep it and let other workstreams average at the point of use. Well C3 has three FOVs instead of four; the loader carries that as an explicit mask rather than dropping the well, because dynestyx handles ragged observations natively and C3 is a thapsigargin well that Workstream D needs.

### Deliverable 2: the observation reduction

This is the highest-stakes decision in the plan. dynestyx models a latent state of a few dimensions, observed through a handful of channels; it does not consume 1,206 features. The reduction from 1,206 features to roughly two to six observation channels determines what every workstream can see, and a reduction fitted on all timepoints leaks late-run information into early-window claims.

The agent produces exactly one reduction with these properties, and writes down why each alternative was rejected:

- Per-channel, so HCI and SYTOX remain separable. A joint reduction destroys the comparison the whole project exists to make.
- Fitted on control wells only, or on the first 20 timepoints only, so the reduction is not trained on the signal it will be used to detect. State which, and why.
- Reported alongside the variance it retains per channel, so a workstream can tell whether a null result is biology or a lossy reduction.

Begin with the 39 CL640 intensity features the repository already isolated, since they are the one feature family with an established effect and a matched control behind it. The reduction is a modelling choice to be reported, not a preprocessing detail to be buried.

### Deliverable 3: `dsx_utils`

Every model constructor the swarm will use, each taking explicit arguments and returning a `DynamicalModel`, with no module-level work and no results written on import. At minimum: a progression-plus-bleaching linear-Gaussian model, a two-channel observation model with per-channel loadings, a discrete-state HMM constructor for Workstream C, and a shared posterior-summary function that every workstream calls instead of writing its own. The verified skeleton in the last section of this plan is the starting point.

### Deliverable 4: the SBC harness

A function that takes a model constructor and a parameter draw, simulates a dataset at the real study’s dimensions (40 wells, 288 timepoints, the chosen channel count), fits it, and reports rank statistics per parameter. Phase 1 agents are consumers of this harness, not authors of their own version.

### Deliverable 5: audit extension

`check_results.py` gains three checks for stamped posterior files: R-hat above 1.01 fails; bulk ESS below 400 fails; a file with no recorded SBC result for its model class fails. Verify each by planting a file that violates it and confirming the audit fails, the way the existing hardcoded-cutoff test was verified.

### Deliverable 6: a running end-to-end example

One script that loads real data for one treatment’s three wells, fits the simplest model, and writes a stamped parquet. Its purpose is not a result; it is proof that the loader, the reduction, the constructors, the stamp and the audit compose. If this script does not run, no Phase 2 agent will get further than it did.

## Phase 1: the identifiability gate

Four agents, in parallel, on synthetic data only. None of them may read `data/`. Each takes one model class, generates data from known parameters at the real study’s dimensions, fits it, and reports which parameters it recovers and which it cannot.

This phase exists because of a result already in hand. The skeleton at the end of this plan fits a two-channel progression-plus-bleaching model to 8 simulated wells over 60 timepoints. Five of its seven parameters land inside their 90% intervals. Two do not: the mean progression rate comes back at 0.044 against a true 0.060, and the bleaching loading on the HCI channel comes back at -0.49 against a true -0.80, both with intervals too narrow to cover the truth.

That is what a parameter trade-off looks like from the inside. A rising HCI signal can be explained by faster progression or by a less negative bleaching coefficient, and with eight wells the data does not separate them. The posterior is confident and wrong in a specific, structured direction.

One caution about that result, which this repository has earned the right to insist on: it is a single draw at one setting, 300 samples on one chain. The README records a case where a single pair of floor estimates was read as a systematic bias, a mechanism was invented for it, and the explanation was repeated in ten places before measurement showed the effect was noise at slightly over one standard deviation. The honest statement is that the trade-off is visible and worth designing around, and that establishing it needs the repeats Phase 1 is for. Do not quote these two numbers as the measured bias.

### The four model classes

| Agent | Model class | Question it unlocks | Pass condition |
| --- | --- | --- | --- |
| 1A | Linear-Gaussian, progression + bleaching, two channels | Q1, Q2, Q3 | Both loadings and the progression rate recover at 40 wells |
| 1B | As 1A plus a per-well random effect on onset and on rate separately | Q4, Q5, Q8 | The two random effects are distinguishable from each other |
| 1C | Discrete-state HMM over death stages | Q6 | State-dwell times recover; the state count is chosen by predictive score, not assumed |
| 1D | Two-compartment ODE with a conserved total | Q7 | Exchange rate recovers from aggregate moments alone |

### What each Phase 1 agent delivers

1. A rank-statistic plot or table per parameter from the SBC harness, at 40 wells and 288 timepoints. Uniform ranks mean the model and its fitting procedure are consistent; a sloped or U-shaped histogram means they are not, and says which way.
2. A written statement of which parameters are identified, which are identified only jointly, and which are not identified at all. A pair that trades off is reported as a pair, with the direction of the trade.
3. A prior that passes a prior predictive check at the real data’s scale, with the draws plotted against the observed range.
4. A go/no-go recommendation. An agent is expected to be able to return no-go; a model class that cannot recover its own parameters at 40 wells should be reported as such and dropped, not weakened until it passes.

### How to break the trade-off, when one is found

The fix is usually structural rather than statistical, and the plate layout offers one directly. The four DMSO wells have, by hypothesis, near-zero progression; whatever drift they show is bleaching, crowding and phototoxicity. Fitting bleaching jointly across all 40 wells, with the control wells carrying the bleaching information and the treated wells carrying the progression information, is a stronger design than fitting each treatment separately. This is Workstream A’s first task and it is why Workstream A comes before the others.

A second lever: the control cell count rises 75% over the run and is measured, so crowding enters as a known control input `u_t` rather than as a free parameter. Every parameter moved out of the posterior and into a measured covariate is one less thing for the sampler to trade off.

## Phase 2: five workstreams

| Workstream | Questions | Owns | Starts after |
| --- | --- | --- | --- |
| A. Baseline and drift | Q3 bleaching as dynamics, Q5 cost of pooling | `baseline_posterior.parquet` | Phase 1 gate |
| B. Onset and lead | Q1 per-well onset, Q2 HCI against SYTOX | `onset_posterior.parquet` | A |
| C. Death-mode states | Q6 discrete switch, Q9 held-out compounds | `state_posterior.parquet` | A |
| D. What varies between wells | Q4 onset against rate, Q8 FOV against well, plate position | `variance_posterior.parquet` | A |
| E. Mechanism in CL640 | Q7 two-compartment exchange | `compartment_posterior.parquet` | Phase 1 gate |

A runs first and alone, because it produces the bleaching and crowding posterior that B, C and D all condition on. B, C and D then run in parallel. E is independent and can start with A.

### A. Baseline and drift

Fit the drift the control wells show, as explicit dynamics rather than as a reason to truncate. The model carries three separable components: a monotone bleaching term, a crowding term driven by the measured cell count as a control input, and a slow progression term shared with the treated wells.

The prize is the analysis window. The window is currently the full 1 to 288, module 1 proposes cutting to 1 to 69, and nothing has applied it because the evidence argues against: HCI gains +0.044 inside that range against +0.092 over 1 to 99. If bleaching is identifiable and removable, the question stops being which 24% of the run to keep.

The second task is Q5. Fit per-well onset, time-align the wells, and compare the aligned mean trajectory against the raw pooled one. The README asserts that pooling nigericin wells averages cells in very different states; this measures the size of that effect. Pre-register the direction: if alignment barely changes the pooled curve, the assertion was overstated and should be softened in the README.

**The trap.** Bleaching and progression trade off, as Phase 1 will have shown. Do not resolve it by tightening the bleaching prior until the sampler behaves. Resolve it by fitting all 40 wells jointly so the control wells carry bleaching, and report the posterior correlation between the two parameters so a reader can see how much separation the data actually provided.

### B. Onset and lead

The headline question, reframed. One latent progression state, two observation models, and the comparison becomes a comparison between the parameters of a single model rather than between two classifiers’ accuracies against separately estimated floors.

Two quantities to report. First, per-well onset as a posterior distribution with a credible interval, against module 3’s integer onsets. A median lead of zero with wide overlapping posteriors is a different finding from a median lead of zero with tight ones, and module 3 cannot tell them apart. Second, each channel’s observation noise and its loading on the latent state, which is where “HCI is earlier” lives in this formulation.

This workstream is the one most likely to contradict existing results, and that is its value. Module 2 found an mAP advantage early, module 3 found no per-well onset difference, and module 4 found a 40-timepoint identification advantage. A latent-state model gives a fourth answer that is not a tiebreaker; it is a different measurement, and Phase 3 has to say how all four fit together.

**The trap.** Reporting the lead as a single number. The quantity is a posterior over a difference, and the fraction of posterior mass above zero is the answer, not the posterior mean.

### C. Death-mode states

A discrete-state HMM over death stages, using the exact forward filter in `dynestyx.inference.hmm_filters`. States along the lines of live, primed, permeabilized, ruptured, with channel-specific emissions, give per-well per-timepoint posterior state probabilities.

This replaces module 4’s leave-one-well-out accuracy over 16 wells with something that needs no cross-validation and no grouping floor, because plate position cannot enter an emission model the agent writes itself. The identification-timing claim becomes: the posterior probability of the permeabilized state crosses 0.95 at timepoint X under HCI emissions and timepoint Y under SYTOX emissions.

The state count is chosen by predictive score across two, three, four and five states, and reported with the scores. It is not assumed from the biology, and a two-state model winning is a publishable result about what the data can resolve.

Q9 follows directly. Fit on DMSO, nigericin + LPS and staurosporine; score flagellin, UM5856, UM5856 + MCC950 and thapsigargin by predictive log-likelihood under each fitted death-mode parameterization. A continuous score with uncertainty beats a hard label, and the existing finding that HCI calls UM5856 pyroptotic in 100% of refits while the contradicting SYTOX call holds in 56% becomes a likelihood ratio.

**The trap.** Label switching. Run with ordered state constraints or relabel post hoc, and verify on synthetic data that the recovered state order is stable, or every state-specific number is meaningless.

### D. What varies between wells

Three variance questions and the plate confound, which belong together because they are all about what differs between wells that are nominally the same.

**Q4, the out-of-step nigericin replicates.** HCI onsets of 9, 84 and 110 in three replicate wells, against 2 to 6 timepoints of spread for staurosporine and UM5856. Put per-well random effects on onset and on progression rate separately, and read which one carries the spread. Stochastic triggering with identical kinetics and heterogeneous response magnitude are different biology and have different consequences for every per-timepoint statistic in the repository.

**Q8, FOV against well.** A nested plate, FOV within well, estimating variance at each level. This answers the README’s open Q-G3 directly, and the posterior tells you whether FOV is a technical replicate to average or a real source of heterogeneity. Well C3’s three FOVs need no special handling.

**The plate position lever, which is the part worth being excited about.** Every pyroptosis well is in column 3 and every apoptosis well in column 2 with no overlap, so no classifier trained on the labelled wells can separate class from column. But the unlabelled wells do span columns: UM5856 in column 2, UM5856 + MCC950 in column 4, flagellin in columns 3 and 4, thapsigargin in columns 2 and 3. A classifier cannot use them because it needs labels. A state-space model can, because the death state is latent and gets inferred rather than supplied.

So fit a column effect on all 40 wells with latent progression, and the column effect becomes partially identifiable. Partially, and the caveats are load-bearing: it rests on the progression model being right, and it is not a randomized plate. But it is the first estimate of the column effect this dataset has permitted, and the README’s claim that plate row and column alone classify death mode at 0.583 gets a counterpart that is a parameter rather than a null model.

**The trap.** Presenting the column estimate as having solved the confound. It has not. Write the limitation into the results file’s own stamp, not only into the prose.

### E. Mechanism in CL640

The one workstream pointed at a mechanism rather than a comparison. The repository’s `intensity_direction.py` found that within CL640, the lower quartile and median intensity rise while the maximum and spread fall, and the integrated total barely moves: a redistribution, not an accumulation or a loss.

Write that as a two-compartment ODE with a conserved total and fit it with dynestyx’s ODE support, using the aggregate intensity moments as observations. If a conserved-total exchange model fits and a leak model does not, the verbal mechanism becomes a quantitative one with an exchange rate attached.

Two honest limits to carry into the file. The per-feature shifts behind this are 0.2 to 0.35 SD, and those mean differences are the one set of numbers in the repository that are not floor-corrected, so plate position may be inside them. And the real test wants single-cell intensity distributions rather than well aggregates, which module 0 deliberately does not download. A good outcome for E is a fitted model plus a precise statement of what single-cell data would confirm or kill it.

**The trap.** Fitting a conserved-total model to data and concluding the total is conserved. The total being flat is an input to the model, not a finding from it. The finding is whether the exchange rate is identifiable and what it is.

## The rabbit-hole lane

### First, one thing that is not a rabbit hole

The README contradicts itself about flagellin. The held-out-compounds section states that flagellin reads as control at both doses, so it appears not to have killed these cells. The section on each class being one compound states that flagellin sits in plate column 4, where training has no pyroptosis well at all, and that the model calls it pyroptosis. Both claims cannot describe the same model output.

This is the failure mode the README itself diagnosed: a number living only in prose has nothing to disagree with, and module 3 stated 5 wells two paragraphs above a table giving 2. Resolve it against the stamped file before Workstream C scores anything on the held-out compounds, because one of those sentences is C’s baseline and the other is not.

It also matters biologically, and the two readings point opposite ways. NAIP/NLRC4 senses flagellin in the cytosol, and extracellular flagellin typically does not activate the inflammasome without a delivery route, so “flagellin did not kill these cells” is the unremarkable outcome and “the model calls it pyroptosis” is the one that would need explaining. Worth one literature check before anyone builds an argument on either.

### The lane’s rules

One agent, running alongside Phase 2, with a budget per question stated up front. A rabbit hole produces a note in `rabbit_holes/`, not a stamped result file. It is promoted to a full workstream, with its own pre-registration and output file, only if it produces something that would change a Phase 2 conclusion. Otherwise it lands as a documented observation with its evidence, and is explicitly allowed to end in “interesting, unresolved”.

The lane may not consume more than a fifth of total compute, and it may not block Phase 3.

### R1: the control drift runs in opposite directions

In untreated wells, CL488 rises 1.64 SD while CL640 falls 1.27 SD over the same 288 timepoints, both with high R-squared, 0.96 and 0.84. Photobleaching reduces signal; it does not raise one channel while lowering another in the same cells.

Three candidate explanations, and they are distinguishable. Spectral bleed-through, in which one channel’s apparent rise is the other’s decay leaking into it, predicts that the drift in one channel is close to a deterministic function of the other’s level, with the same relationship in treated wells. Energy transfer between the dyes predicts a specific nonlinear coupling. A real slow physiological response to imaging stress predicts that the drift responds to treatment, and that it is not recoverable from the other channel at all.

The test is a model comparison Workstream A is already set up for: one shared bleaching state with signed channel-specific loadings, against two independent bleaching states, scored predictively. **Budget: one day.** This is the rabbit hole most likely to be promoted, because if CL488’s rise in untreated cells is physiology rather than optics, it is a slow stress response that sits inside every late-window claim in the repository.

### R2: the control wells are dying too

SYTOX rises 0.60 SD in the DMSO wells starting around timepoint 174, which is 29 hours, and by the last timepoint an untreated well reaches the same SYTOX level as a nigericin + LPS well. The README treats this as the live/dead label losing its ability to separate. Read the other way, it is a measurement: the controls are dying, slowly, from phototoxicity and crowding.

So fit every well, controls included, with the same latent death process, and let the controls take a near-zero rate rather than defining an envelope by assumption. Two things follow. The control envelope that module 3’s departure test depends on becomes a fitted baseline with uncertainty instead of a definition. And the question of whether control drift is artifact or death gets an answer: if the controls’ SYTOX rise is absorbed by the same progression state that fits nigericin death, it is the same process at a slower rate; if it needs its own component, it is something else.

**Budget: two days.** High promotion probability, because it changes what “departure from control” means everywhere in the repository.

### R3: is nigericin triggering stochastic?

The nigericin + LPS replicates have HCI onsets of 9, 84 and 110, a spread of 101 timepoints or 16.8 hours, while staurosporine and UM5856 replicates depart within 2 to 6 timepoints of each other. A 16.8-hour spread between wells given the same drug is a large thing to leave unexplained.

If NLRP3 activation is effectively all-or-none per cell and rare per unit time, then well-level onset is a first-passage time and the between-well spread is the expected consequence, not a quality problem. The strong version of this test wants single-cell profiles, which module 0 deliberately does not download, so the lane cannot settle it.

But one consequence is testable on the aggregates in hand. If triggering is stochastic within a well as well as between wells, then the well-level median trajectory is a smeared transition, and its sharpness should be lower for nigericin than for staurosporine. Workstream D’s model has a transition-sharpness parameter per well; compare its posterior across treatments. **Budget: one day, plus half a day to write the power statement** for what single-cell data would be needed and what each hypothesis predicts from it.

### R4: what CL640 reports, from the dye’s documentation rather than from the data

The README says plainly that what CL640 reports biologically is not something this analysis can say, and that checking it against the dye’s documented behaviour is the obvious next move. It is still the obvious next move, and it is cheap.

If ChromaLIVE 640’s documented readout tracks membrane permeabilization, the mechanism and the statistics agree and Workstream E’s redistribution finding has a physical story. If it tracks something else, E’s two-compartment model needs a different interpretation and possibly a different structure. **Budget: half a day, literature only, no fitting.** This is the cheapest item in the plan and it gates the interpretation of the single strongest statistical result the repository has.

## Phase 3: integration

Serial, and deliberately run by agents that did not produce the work. The repository already uses this pattern: a refactor is checked by re-running a script at its published settings, read from the stamp, and diffing every numeric column against the file on disk. Phase 3 applies the same discipline to the swarm’s output.

### The re-run check

One agent, which has not seen any workstream’s reasoning, takes each stamped posterior file, reads its settings from the stamp, re-runs the script at exactly those settings, and diffs. The README records that the first attempt at this compared a step-8 run against a step-4 file and reported a changed row count, which was the comparison being wrong rather than the code. The stamp exists so the re-run can match; read it.

### Cross-checks that must be run and reported

| Pair | What must agree | What a disagreement means |
| --- | --- | --- |
| A and B | Onsets fitted with and without the bleaching component | If removing bleaching moves onsets materially, every onset number depends on A’s model and must say so |
| B and C | B’s departure timing against C’s state-identification timing | This is the module 3 against module 4 tension in new form; the gap should reappear or be explained |
| C and module 3 | The 13 wells module 3 never saw depart | C should assign those wells the live state throughout; if it does not, one of the two is wrong |
| C and module 3 | The wells module 3 saw only through SYTOX | These should appear as SYTOX emission false positives under C’s model, corroborating the existing reading |
| D and A | The variance decomposition | D must not reassign A’s bleaching to between-well variance; check the components sum sensibly |
| E and R4 | The fitted compartment model against the dye’s documented behaviour | Agreement makes the mechanism story; disagreement means E’s structure is wrong, not its fit |

### The four-way reconciliation

Four measurements now bear on whether HCI sees something before SYTOX, and they are not four attempts at one number. Module 2 measured replicate agreement by mAP and found an early advantage. Module 3 measured per-well departure and found none. Module 4 measured death-mode identification and found 40 timepoints, 6.7 hours. Workstream B measures the parameters of a single latent-state model and will produce a fourth.

Phase 3 has to write down what each one measures and why they differ, in a form that survives someone reading only the headings. The README already warns that module 3’s and module 4’s “earlier” are easy to run together when skimming. A fourth answer makes that worse unless the distinction is stated once, clearly, and the four are presented as complementary rather than competing.

The honest summary may well be that the latent-state model agrees with module 4 and not with module 3, or the reverse, and either is a result. What is not acceptable is quietly adopting whichever of the four best supports the headline.

### Contradiction protocol

If two workstreams reach incompatible conclusions, neither agent resolves it. The contradiction is written to `CONTRADICTIONS.md` with both results and both pre-registrations, and it is resolved by a third agent that reads both files and the two pre-registration documents. An agent that discovers a contradiction and fixes it alone has removed the evidence that the two approaches disagreed, which is usually the most informative thing the swarm produced.

### What gets written down, and where

A new section in the README, not an edit to the existing results. The classifier results are stamped, audited and settled; the state-space work is a second line of evidence and its value depends on staying independent. Every number in the new section is pinned to its file by a test, the way the existing seven tests pin modules 2, 3 and 4.

Three things the new section must carry, whatever the results turn out to be: which parameters were identified and which were not, the posterior correlations for any pair that traded off, and the statement that a credible interval fitted to the labelled wells alone is an interval on treatment-or-column. A reader who takes only the headline from that section should still come away knowing that this plate confounds treatment with position.

## The agent contract

Every Phase 1 and Phase 2 agent receives this brief, filled in. An agent that starts without one has no owned output path, which is how two exploratory runs destroyed published files the first time round.

```markdown
# Agent <id>: <workstream>

## You own
- Directory: 5.state_space_models/<workstream>/
- Output: results/<name>_posterior.parquet   (nothing else writes here)
- Figures: figures/<workstream>/

## You may read
- data/ through dsx_utils.load_profiles() only
- Any other workstream's stamped results file, read-only
- The repository's existing results, read-only, for comparison in prose

## You must not
- Write outside your own directory, ever
- Define a state evolution, observation model or scorer inline
  (call a dsx_utils constructor; if none fits, file a change request and wait)
- Load data/ at all, if you are a Phase 1 agent
- Re-run, re-report or tune toward the existing classifier results

## Before you fit anything
Write pre_registration.md containing:
  1. The question, in one sentence
  2. What you expect, with a number where you can give one
  3. What result would falsify it
  4. What you conclude from at least two outcomes, one being failure
A file stating only what you hope to find is not a pre-registration.

## Every script you write
- Takes --output and is wired to use it
- Does nothing at module level; refuses import if it writes results
- Gets its timepoint range from utils.config.narrowed_timepoints
- Prints paths through utils.describe_path
- Reports time in hours via config.hours(n), never frame numbers alone
- Is listed in run_all.sh

## Every stamped file records
- Analysis window, time step, well set, feature reduction and its version
- R-hat and bulk ESS per parameter
- The SBC result for this model class
- Posterior correlations for any parameter pair Phase 1 flagged

## Done means
- check_results.py --strict passes
- Your figures were drawn after the results they plot
- findings.md states the result, the uncertainty, and what you could not settle
- Your pre-registration is unedited since before the first fit
```

### Two notes on the contract

The pre-registration is unedited after the first fit, and Phase 3 checks its timestamp. The point is not ceremony. This repository’s history is a sequence of claims that weakened when the floor was estimated properly, and in one case a mechanism was invented to explain a difference that turned out to be noise. A prediction written before the fit is the cheapest protection against the same thing happening in a posterior.

The instruction to report what could not be settled is not a formality either. A Phase 1 agent returning no-go on its model class, or a Phase 2 agent reporting that two parameters could not be separated, has done the job. The failure mode to design against is an agent that produces a confident number because it was asked for one.

## Compute sequencing

Cheap and exact before expensive and approximate. Two of the three model classes in this plan have exact marginal likelihoods, and an agent that reaches for a particle filter before trying the Kalman filter has spent a day to get a noisier answer.

### Measured, not estimated

The skeleton below, on a single CPU core: 8 wells by 60 timepoints, two channels, simulated in 7.7 seconds; NUTS with 300 warmup and 300 samples, one chain, Kalman-marginalised, in 14.4 seconds.

The real study is 40 wells by 288 timepoints, roughly 24 times the data, and the Kalman filter is linear in both, so expect around six minutes per 300-plus-300 chain, and a four-chain run in the tens of minutes rather than hours. That is cheap enough that there is no excuse for skipping convergence diagnostics. These timings came from a two-core container; scale them to whatever the swarm actually runs on before planning around them.

### The order

1. **Linear-Gaussian with the exact Kalman filter.** Workstreams A, B and D start here. Exact likelihood, fast, and the diagnostics are trustworthy.
2. **Exact HMM forward filter** for Workstream C. Also exact, also cheap, and it needs no cross-validation.
3. **ODE with the deterministic solver** for Workstream E, on aggregate moments.
4. **Nonlinear or particle methods only where the residuals from step 1 demand it**, with the residual plot that motivated the move committed alongside.

### Development discipline

Develop on 3 wells and 60 timepoints; nothing about the API or the model structure needs the full dataset, and a 20-second loop is worth more than a 20-minute one. Thin the time axis during development and run full resolution only for the published fit.

Always stamp the time step. The README records a cross-check that compared a step-8 run against a step-4 file and reported a changed row count, which was the comparison being wrong rather than the code. The same mistake in a swarm is five agents comparing numbers from four different time steps.

### Two technical notes for Phase 0

**Check float64.** Kalman covariance recursions run 288 steps, and in float32 a covariance can lose positive-definiteness along the way. Phase 0 should compare the marginal likelihood under `jax_enable_x64` against float32 on the same data and record the difference. If it matters, enable x64 globally in `dsx_utils` and say so in every stamp; if it does not, say that too, because the next person will wonder.

**Scale parameters must be clipped transforms.** dynestyx raises a hard runtime error on a non-finite or negative standard deviation, rather than returning a negative-infinity log-density the way NumPyro usually would. A divergent warmup step that pushes a scale to NaN therefore kills the whole chain instead of being rejected. Sample scales as unconstrained normals and map them through a clipped exponential, as the skeleton does. This cost an hour to discover and it will cost every agent the same hour if it is not in `dsx_utils` from the start.

### Parallelism

Four chains in parallel per fit for R-hat, and the five workstreams in parallel on top of that. On a small machine, prefer four chains on one workstream over one chain on four workstreams: a single chain cannot produce R-hat, and a fit without R-hat does not pass the audit, so it is not a result.

## The verified skeleton

This runs, on dynestyx 0.10.0 with JAX 0.12.1 on CPU. It simulates 8 wells of two-channel data from a progression-plus-bleaching model and fits it back with Kalman-marginalised NUTS. Phase 0 starts from this rather than from the tutorials, because four of the five gotchas below cost an hour each to find.

```python
import math, time, jax, jax.numpy as jnp, jax.random as jr, numpy as np
import numpyro, numpyro.distributions as dist, dynestyx as dsx
from dynestyx import (DynamicalModel, LinearGaussianStateEvolution,
                      LinearGaussianObservation, DiagonalCovariance,
                      DiscreteTimeSimulator, Filter)
from dynestyx.configs.filters import KFConfig
from numpyro.infer import Predictive, MCMC, NUTS

N_WELLS, N_TP = 8, 60
TIMES = jnp.arange(N_TP, dtype=float)

def make_dynamics(rate, rho, h_b, s_p, q_sd, r_sd):
    """Latent x = [progression, bleaching].
    HCI loads on both, SYTOX on progression only.
    rate may be scalar or (n_wells,): leading plate axes are allowed on bias."""
    A = jnp.array([[1.0, 0.0], [0.0, rho]])
    bias = jnp.stack([rate, jnp.zeros_like(rate)], axis=-1)
    H = jnp.array([[1.0, h_b], [s_p, 0.0]])
    return DynamicalModel(
        initial_condition=dist.MultivariateNormal(jnp.zeros(2), 0.01 * jnp.eye(2)),
        state_evolution=LinearGaussianStateEvolution(
            A=A, cov=DiagonalCovariance(sd=jnp.full(2, q_sd)), bias=bias),
        observation_model=LinearGaussianObservation(
            H=H, R=DiagonalCovariance(sd=jnp.full(2, r_sd))),
        state_dim=2, observation_dim=2, t0=None)   # t0=None: infer from times

def model(obs_values=None, fixed=None):
    g = (lambda n, d: jnp.asarray(fixed[n])) if fixed else numpyro.sample
    pos = lambda v: jnp.clip(jnp.exp(v), 1e-5, 10.0)   # see gotcha 3
    mu_rate = g("mu_rate",   dist.Normal(0.0, 0.5))
    tau     = pos(g("log_tau",   dist.Normal(-4.0, 0.7)))
    rho     = jax.nn.sigmoid(g("logit_rho", dist.Normal(3.5, 1.0)))
    h_b     = g("h_b",       dist.Normal(0.0, 1.0))
    s_p     = pos(g("log_s_p",   dist.Normal(-0.7, 0.7)))
    q_sd    = pos(g("log_q_sd",  dist.Normal(-3.0, 0.7)))
    r_sd    = pos(g("log_r_sd",  dist.Normal(-1.9, 0.7)))
    tt = jnp.broadcast_to(TIMES, (N_WELLS, N_TP))
    with dsx.plate("well", N_WELLS):              # no dim= argument
        rate = numpyro.sample("rate", dist.Normal(mu_rate, tau))
        dyn = make_dynamics(rate, rho, h_b, s_p, q_sd, r_sd)
        if obs_values is None:
            dsx.sample("traj", dyn, predict_times=tt)          # simulate
        else:
            dsx.sample("traj", dyn, obs_times=tt, obs_values=obs_values)

TRUTH = dict(mu_rate=0.06, log_tau=math.log(0.015),
             logit_rho=math.log(0.97 / 0.03), h_b=-0.8,
             log_s_p=math.log(0.5), log_q_sd=math.log(0.05),
             log_r_sd=math.log(0.15))

with DiscreteTimeSimulator():
    draw = Predictive(numpyro.handlers.seed(model, jr.PRNGKey(0)),
                      num_samples=1)(jr.PRNGKey(1), fixed=TRUTH)
y = draw["traj_observations"].reshape(N_WELLS, N_TP, 2)

mcmc = MCMC(NUTS(model), num_warmup=300, num_samples=300,
            num_chains=1, progress_bar=False)
with Filter(KFConfig()):                           # exact marginal likelihood
    mcmc.run(jr.PRNGKey(2), obs_values=y)
```

### Five gotchas, each found by hitting it

| What goes wrong | The fix |
| --- | --- |
| `dsx.plate(..., dim=-1)` is rejected outright | Omit `dim`; dynestyx plates do not take it |
| `obs_times` with `obs_values=None` raises | Simulate with `predict_times`; the two observation arguments must both be present or both absent |
| A `HalfNormal` scale kills the chain mid-warmup | Sample unconstrained, map through a clipped `exp`. dynestyx raises a hard runtime error on a non-finite or negative sd rather than returning `-inf` |
| `t0=0.0` with times starting at 0 raises a tracer error from inside the error handler | Pass `t0=None` and let it infer, or set `t0` strictly before the first time |
| The simulated output is not under the name you gave | Sites come back as `traj_observations`, `traj_states`, `traj_times`, with a leading sample axis and an extra singleton axis inside the plate |

### What it returns, and why Phase 1 exists

On one run, five of the seven parameters recover inside their 90% intervals. The mean progression rate comes back at 0.044 against a true 0.060, and the bleaching loading on HCI at -0.49 against a true -0.80, both with intervals too narrow to cover the truth.

That is the progression-against-bleaching trade-off, visible in 22 seconds on simulated data, before anyone has touched a real well. It is one draw at one setting and should not be quoted as a measured bias. It is, however, exactly the thing that would have been invisible if the model had been pointed at `data/` first and its output believed.

## How this fails as a swarm

These are failure modes of the parallelism, not of the science. One analyst working through the nine questions in sequence would hit none of them.

**Five agents, five reductions.** The shared constructor rule stops an agent writing its own model. It does not stop an agent deciding its reduction is nearly right and improving it locally, after which two workstreams report numbers in different units and nobody notices until Phase 3. The reduction’s version goes in every stamp, and the audit fails a file whose reduction version does not match Phase 0’s.

**Agreement by contagion.** Agents that read each other’s `findings.md` converge on whichever narrative was written first, and five agreeing agents look like five independent confirmations. Until Phase 3, workstreams read each other’s stamped numbers, not each other’s prose. The prose is where the interpretation lives, and interpretation is what must stay independent.

**The caveat gets laundered.** Workstream A writes a careful limitation about the plate confound, B cites A’s result without it, C cites B, and by Phase 3 the confound is handled because three files say so. This is why the limitation goes in the stamp rather than only in the prose: a file that carries its caveat as data cannot be cited without it.

**A green run that is not green.** The repository has already had one: `run_all.sh` exited 0 while leaving a stale headline, because a literal shuffle count was below the audit’s threshold and the audit was called without `--strict`. Every individual script was correct, the audit was correct, and the wiring between them was not. A swarm produces five times the wiring. Phase 3 runs the whole pipeline end to end before anything is believed, and five passing per-agent audits do not substitute for one passing pipeline.

**Nobody owns the contradiction.** The agent that finds the disagreement is the one with the least incentive to preserve it, since resolving it quietly is faster than escalating. `CONTRADICTIONS.md` and the third-agent rule exist because the disagreement between two approaches is usually the most informative output the swarm has.

**Correlated seeds.** Five agents all starting from `PRNGKey(0)` produce results that look independent and are not. Seeds are drawn per agent, recorded in the stamp, and checked for collisions at Phase 3.

**More code than the repository can audit.** The existing test that catches hardcoded timepoint cutoffs was first written naming four scripts and missed the fifth, which had the same bug and was simply not on the list; it now walks every script in the repository. Phase 0 must confirm it walks `5.state_space_models/` too, and verify that by planting a violating script and watching the test fail. A test that names files always lags the directory, and a swarm adds files faster than anyone updates a list.

**The swarm produces results because it was asked for results.** This is the one with no mechanical fix. Nine questions handed to five workstreams with a deadline will produce nine answers, and some of the honest answers are that the data cannot say. The pre-registration, the explicit permission to return no-go, and the requirement to report what could not be settled are all aimed at this. They will only work if a workstream that returns “not identified, here is why” is treated as having done the job, because the alternative is a confident number with a posterior behind it, which is harder to argue with and no better founded.
