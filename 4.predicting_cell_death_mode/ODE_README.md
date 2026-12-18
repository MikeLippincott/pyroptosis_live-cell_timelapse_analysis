# The ODE modeling, explained in plain English

This page explains what the "ODE" parts of module 4 do and why. You do not need any math background for Part 1. Part 2 goes deeper. Part 3 says how far to trust the results.

- Part 1: The idea in five minutes
- Part 2: The details (three versions of the model)
- Part 3: What the results can and cannot tell you
- Part 4: Where the code and outputs are

---

## Part 1: The idea in five minutes

### The question

We filmed cells for 48 hours. Some wells got a drug that causes **apoptosis** (a quiet, orderly cell death). Some got drugs that cause **pyroptosis** (a fast, inflammatory cell death). Some got a harmless control.

We have two ways of watching the cells:

- **HCI (ChromaLIVE)**: many image measurements of the cells (shape, brightness, texture).
- **SYTOX Green**: a single dye that lights up only after the cell membrane breaks.

The question is: **which method notices that something is happening sooner?**

### Why we need a model

Looking at a plot, you can say "the red line starts rising around hour 10." But "around hour 10" is a guess by eye. Two people will pick different hours. And you cannot say how sure you are.

A model fixes this. We pick a simple, standard curve shape, fit it to the data, and read the timing off the fitted curve. The same rule is then applied to every stain, so the comparison is fair.

### The curve: a slow start, a fast middle, a flat end

Many things in biology follow an "S-shaped" curve:

1. **Nothing much happens.** The value sits near its starting level.
2. **Then it takes off.** The change speeds up.
3. **Then it levels off.** The change slows down and the value stays near a new level.

Think of a lag, a rush, and a plateau. A good example is a sign-up queue that is empty at 8:00, fills quickly at 9:00, and is full by 10:00.

This S-shape is called the **logistic curve**.

### Where "ODE" comes in

ODE means *ordinary differential equation*. That is only a fancy name for a rule about **how fast something changes**.

The rule for our S-curve is:

> The speed of change depends on two things: how far you have already come, and how much room is left.

- At the start you have come nowhere, so change is slow.
- In the middle you have done some, and a lot is left, so change is fast.
- At the end no room is left, so change is slow again.

That one sentence is the whole ODE. The S-shape follows from it. We also have an exact formula for the S-shape, so the computer does not need to simulate it step by step. (The code checks this: the formula and a step-by-step simulation match to within 1e-6.)

### The four numbers that describe the curve

Fitting the model gives each curve a few numbers. They have plain meanings:

| Name | Plain meaning |
|---|---|
| `b` (baseline) | Where the curve starts, before anything happens |
| `K` (plateau) | Where the curve ends up |
| `r` (rate) | How sharp the S is. Large `r` = sudden. Small `r` = gradual |
| `t_mid` (midpoint) | The hour when the curve is rising fastest |

From those we get the timing numbers we actually care about:

| Name | Plain meaning |
|---|---|
| **`t_knee` ("onset")** | The hour when the curve **starts to take off**. This is our answer to "when did it start?" |
| `t_mid` | The hour of the steepest rise |
| `t_90` | The hour when the curve is 90% of the way from start to end |

Why use `t_knee` as the onset? The curve rises smoothly, so there is no single moment when it "starts". The knee is the point where the bend is sharpest: the curve leaves the flat start and turns upward. It is a clear, repeatable rule for a number that eyes cannot agree on.

### What we feed into the curve

We fitted this curve to different things in three versions of the analysis. These are explained next.

---

## Part 2: The details

### Version A: the curve of classifier accuracy (notebook `1.response_curve_ode`)

**What was fitted.** First, notebook 0 trains a model at every timepoint to guess a well's death mode (apoptosis, pyroptosis or control) from its features. We score how often it guesses right (balanced accuracy; random guessing scores 0.33). Plotted over time, this accuracy curve looks like an S: the model is poor at the start and good later.

**What the ODE does.** We fit the S-curve to that accuracy-over-time line, once per feature set (HCI and SYTOX variants). The onset `t_knee` then tells us *when the features begin to carry information about death mode*.

**How we say how sure we are.** We use a **bootstrap**. We redraw the 16 wells at random (with replacement, within each class), refit the curve, and repeat 1000 times. We use the same redrawn wells for every feature set, so the comparison is paired. The spread of the 1000 answers is the uncertainty.

**What it found** (balanced accuracy, onset in hours; saved in `results/ode_fit_observed.csv`):

| Feature set | Onset | Starts at (`b`) |
|---|---|---|
| HCI nuclei | 3.6 | 0.62 |
| SYTOX nuclei | 11.9 | 0.62 |
| HCI intensity | 8.5 | 0.72 |
| SYTOX intensity | 10.8 | 0.38 |

HCI nuclei starts about 8 hours before SYTOX nuclei (difference -8.3 h). But the 95% bootstrap range for that difference is -9.5 to +5.0 hours. Because the range crosses zero, **the data do not establish a timing difference**.

**Warning built into the numbers.** Look at the "Starts at" column. HCI starts *already* high (0.62 to 0.72), well above chance (0.33). So part of the "HCI is earlier" story is "HCI is already good before the drug acts". That comes from plate position and staining, not from death mode (see the limits in Part 3).

### Version B: one curve per well, with a Bayesian twist (notebook `4.bayesian_response_curve_dynestyx`)

**Why a second version.** Version A fits one curve to the *average* over wells. That hides well-to-well differences. Here we fit each well separately but let the wells of one class share information.

**What "Bayesian" means in plain words.** Instead of one best-fit answer, we get a whole *cloud* of answers that are all reasonably consistent with the data. A tight cloud means "we know this well". A wide cloud means "the data barely constrain this". We read the cloud's middle and its 95% range.

**Two flavors.**

- **ODE**: the true curve is perfectly smooth. All the wiggle is measurement noise.
- **SDE** (a stochastic ODE): the true curve is allowed to jitter a little as it goes (extra random pushes), in addition to measurement noise. This asks "is the curve really that smooth?"

**Tool.** The `dynestyx` library tracks a hidden "true" value through time while the measurements are noisy. It then uses a sampler (NUTS) to build the cloud of answers.

**Sharing between wells ("pooling").** The 6 wells of one class share `b`, `K` and `r`. Each well gets its own midpoint, drawn from a common class-level distribution. Think of six students sharing a textbook but each handing in their own homework.

**What it found.** Poor fits. On the saved run the median effective sample size is about 74 (we want at least a few hundred), many fits had divergent transitions (a sign the sampler struggled), and the median fit quality (R²) is about 0.04. In plain terms: **the per-well onset times are not identified**. The "cloud" is huge. The paired HCI-minus-SYTOX comparisons flip sign between model flavors (`results/dynestyx_paired_timing.csv`). No timing conclusion should rest on this notebook.

### Version C: fit the raw measurements, not the classifier (notebook `7.hierarchical_response_curves`)

**Two changes made to fix Version B.**

1. **Fit the cells' own measurements**, not the classifier's output. We take three nuclear intensity measures that exist for all four stains. For each well we subtract its first three frames, so every curve starts at zero and shows *change from baseline*. There is no classifier between the data and the curve.
2. **Pool the wells properly** (a "hierarchical" model). Wells of the same class share a class-level average onset, rate and size. Each well may differ a little from its class average. Six wells inform each class estimate, not one.

**The curve.** Some stains go up and some go down, so the curve here has a signed size `A` (positive = rises, negative = falls). It starts at 0 by construction. This uses the exact S-curve formula; nothing is approximated.

**Why not keep using `dynestyx`.** It was tried first and was far too slow (25+ minutes without finishing on CPU; 11 minutes for three steps on GPU). The exact formula runs in under a minute per fit.

**Two noise assumptions.**

- *White noise*: each time point's error is independent.
- *Correlated errors*: an error at one time point carries over to the next. Real time lapses behave like this. If a curve wanders away from a smooth S, the model blames the carry-over rather than forcing a strange S.

If the timing answer survives both, it does not depend on the noise assumption.

**A quality gate, fixed before looking at results.** A fit may be used only if all three hold:

- the chains agree with each other (R-hat < 1.05),
- the sampler explored enough (effective sample size > 200),
- the median curve explains at least half the variance (R² ≥ 0.5).

A comparison counts only if *both* stains pass.

**What it found.** 8 of 12 white-noise fits and 4 of 12 correlated-noise fits passed. Where both stains passed, **HCI moved earlier than SYTOX in every comparison** (8 of 8 usable comparisons across both classes). Examples (HCI minus SYTOX, hours, with 95% range):

- IntegratedIntensityEdge, CL488: about -3.4 h (range roughly -3.9 to -2.8), same under both noise models.
- IntegratedIntensityEdge, CL640: -9.4 h (apoptosis) and -12.8 h (pyroptosis), white noise only.
- MassDisplacement, CL640: -6.4 h and -14.1 h, white noise only.

NucleoLive had no usable comparison.

---

## Part 3: What the results can and cannot tell you

**What we can say.** Where the fits are trustworthy, the HCI measurements start changing *before* SYTOX does. That sign (HCI earlier) is consistent across Version A (not significant), and Version C (usable fits only).

**What we cannot say.**

- **"Onset" is not the moment a cell dies.** It is the time a fitted curve bends. A stain whose brightness *falls* (CL640) and a dye that *rises* (SYTOX) are being compared on when each starts to change.
- **The narrow intervals in Version C are too good.** They are narrow because six wells are pooled and the S-shape is assumed. They do not include the plate-position effect or the choice of curve. Trust the **sign and rough size**, not the width.
- **Version C's larger gaps (6 to 14 h) rest on the white-noise model alone.** Only the CL488 result (about -3.4 h) held up under correlated errors.
- **The curve has to be an S.** If a stain rises and then falls (a transient), the S fits badly. That is why some NucleoLive fits were poor.
- **One plate, 16 wells (12 treated).** Apoptosis wells are all in plate column 2 and pyroptosis wells all in column 3, so *drug and position are tangled*. Position alone gives about 0.69 balanced accuracy. Results describe this plate, not cells in general.
- **Time is nominal** (10 minutes per frame, taken as exact).
- **Priors matter.** The Bayesian versions use weak starting assumptions that were not tuned to this data, but they still nudge the answers a little.

**One-line summary.** The ODE gives us a fair, repeatable way to turn "it looks like it starts around here" into a number with an uncertainty. HCI looks earlier, but with one plate and a confounded design, the size of the gap is not settled.

---

## Part 4: Where things are

| What | Where |
|---|---|
| Version A notebook / script | `notebooks/1.response_curve_ode.ipynb`, `scripts/1.response_curve_ode.py` |
| Version B notebook / script | `notebooks/4.bayesian_response_curve_dynestyx.ipynb`, `scripts/4.bayesian_response_curve_dynestyx.py` |
| Version C notebook / script | `notebooks/7.hierarchical_response_curves.ipynb`, `scripts/7.hierarchical_response_curves.py` |
| Version A results | `results/ode_fit_observed.csv`, `ode_fit_summary.csv`, `ode_fit_bootstrap.parquet`, `ode_timing_differences.csv` |
| Version B results | `results/dynestyx_*.csv`, `dynestyx_draws.parquet` |
| Version C results | `results/hierarchical_*.csv`, `hierarchical_class_draws.parquet` |
| Figures | `figures/ode_timing.png`, `ode_timing_differences.png`, `dynestyx_*.png`, `hierarchical_*.png` |

**Glossary.**

- **ODE**: a rule for how fast something changes.
- **Logistic curve**: the S-shaped curve (slow start, fast middle, flat end).
- **Onset / `t_knee`**: the hour the curve starts to take off.
- **Bootstrap**: redraw the wells at random many times to see how much the answer moves.
- **Bayesian**: give a cloud of plausible answers instead of one number.
- **Posterior**: that cloud of plausible answers.
- **Credible interval**: the range that holds 95% of the cloud.
- **Hierarchical / pooling**: wells of one class share information, but each can differ.
- **R-hat, ESS**: checks that the sampler converged (R-hat near 1 is good; ESS should be large).
- **R²**: how much of the curve's ups and downs the fit explains (1 is perfect).
