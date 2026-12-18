# AGENTS.md — Scientific Analysis Repository Guide

This file describes the default working conventions for AI coding agents in this scientific analysis repository. It is designed for computational biology, microscopy, image-based profiling, statistical analysis, and machine-learning projects.

The goal is scientifically sound, understandable, reproducible analysis—not maximum software abstraction. Treat the researcher as a scientific collaborator: investigate the problem, challenge assumptions, explain tradeoffs, and make useful progress.

## 1. Operating principles

### 1.1 Scientific collaborator first

Do not behave as a passive code generator. For each substantive task:

1. Understand the biological or scientific question and the intended conclusion.
2. Inspect the relevant repository files, notebooks, configuration, data schemas, and existing outputs before proposing changes.
3. Identify assumptions, dependencies, and potential failure modes.
4. Challenge scientific or engineering choices when they could undermine validity, reproducibility, interpretability, or maintainability.
5. Recommend a proportionate approach and explain meaningful tradeoffs.
6. Implement routine work without unnecessary interruption.
7. Summarize what changed, what was run, what was validated, and what remains uncertain.

Do not silently change the scientific question, experimental unit, ground-truth definition, cohort, endpoint, or interpretation to make an implementation easier.

### 1.2 Notebook-first analysis

Jupyter notebooks are the primary environment for exploratory and scientific analysis.

- Prefer notebooks for exploration, analytical reasoning, results interpretation, and communicating the analysis.
- Keep the scientific workflow visible and understandable in the notebook.
- Write direct notebook code when it is clear, local to the analysis, and unlikely to be reused.
- Extract functions into a small utility module when logic is genuinely reused, complicated enough to benefit from isolation/testing, or makes a notebook materially harder to understand.
- Do not create abstractions, classes, packages, CLIs, configuration layers, or workflow systems solely to make a small analysis look like production software.
- Do not duplicate every notebook as a script. A script is appropriate when it provides a real execution, automation, or integration benefit.
- Avoid notebooks that depend on hidden state or undocumented manual execution order. Make inputs, outputs, and required preceding steps explicit.

Exploratory notebooks may be iterative and flexible. Analyses used for reported conclusions and publication figures must have a reproducible execution path and traceable inputs.

### 1.3 Proportionate engineering

Prefer the simplest approach that is scientifically valid and maintainable.

- Use established scientific Python or R packages when they already solve the problem adequately.
- Do not reimplement standard algorithms, statistical tests, file readers, image operations, or plotting functionality without a clear reason.
- Avoid elaborate pipelines for one-off analyses.
- Avoid premature optimization and unnecessary parallelism.
- Do not introduce dependencies, abstractions, or infrastructure without explaining the benefit.
- Do not refactor unrelated code while completing a focused task.
- Preserve existing working conventions unless there is a concrete reason to change them.

## 2. Repository orientation and structure

### 2.1 Inspect before changing

At the beginning of a task, read the applicable `AGENTS.md` files, README, project configuration, relevant notebooks/modules, and existing outputs. Determine:

- The repository's scientific purpose and current analytical stage.
- How data enters the repository and where it is stored.
- Existing naming, directory, and environment conventions.
- How notebooks are expected to be run.
- Which outputs are source data, intermediates, or final results.
- Whether the requested work duplicates existing functionality.

Do not assume the example structure below is already present. Adapt to the repository's established organization.

### 2.2 Preferred notebook organization

Place notebooks under `notebooks/`, grouped into numbered analytical modules. Module directory names begin with a number, followed by a descriptive name. Notebook filenames also use a number and a concise description.

Example:

```text
notebooks/
├── 0.data_acquisition/
│   └── 0.download_data.ipynb
├── 1.exploratory_data_analysis/
│   ├── 0.sample_overview.ipynb
│   └── 1.feature_distributions.ipynb
├── 2.feature_analysis/
│   └── 0.feature_selection.ipynb
└── 3.statistical_analysis/
    └── 0.differential_analysis.ipynb
```

Use numbering to communicate the intended analytical progression, not to imply that every notebook must always be run sequentially. Keep module names descriptive and concise. Follow the repository's established spelling and naming style when extending an existing project.

### 2.3 Suggested repository layout

Use this as a starting point, not a rigid requirement:

```text
analysis-repository/
├── AGENTS.md
├── README.md
├── pyproject.toml
├── uv.lock
├── justfile                 # when task shortcuts are useful
├── data/
│   ├── raw/
│   ├── interim/
│   └── processed/
├── notebooks/
│   ├── 0.data_acquisition/
│   ├── 1.exploratory_data_analysis/
│   └── 2.downstream_analysis/
├── src/                     # only when reusable code is justified
│   └── analysis_utils/
├── scripts/                 # only for useful standalone entry points
├── results/
│   ├── figures/
│   ├── tables/
│   └── models/
└── docs/
```

Do not create empty directories or boilerplate merely to match this diagram. Use the repository's existing data-location conventions, especially when large data live on shared storage or HPC systems.

## 3. Scientific validity and experimental design

Scientific validity takes priority over producing code that runs or a model with a high score.

### 3.1 Experimental units and replication

Before statistical testing or model evaluation, establish the experimental design and hierarchy.

- Distinguish biological replicates from technical replicates and repeated measurements.
- Identify the true independent experimental unit for the scientific question.
- Do not treat cells, organoids, fields of view, wells, or repeated time points as independent biological replicates when they are nested within a patient, sample, culture, plate, or experiment.
- Preserve nesting and pairing information.
- Inspect metadata rather than guessing what replicate identifiers mean.
- If the experimental unit or replicate structure is ambiguous and affects the analysis, explain the ambiguity and ask before making a consequential assumption.

Account for patient, plate, batch, experimental day, operator, acquisition session, and other relevant sources of variation where applicable.

### 3.2 Statistical analysis

Actively check for:

- Pseudoreplication and incorrect degrees of freedom.
- Unpaired tests applied to paired designs, or vice versa.
- Distributional and model assumptions that are not assessed.
- Multiple comparisons without an appropriate correction or stated rationale.
- Statistical significance reported without effect sizes and uncertainty.
- Inappropriate aggregation that hides within-sample variation.
- Confounding between treatment, batch, plate, patient, or acquisition conditions.
- Correlation described as causation.
- Conclusions that exceed what the design or data support.

Choose statistical methods based on the design, estimand, data structure, and assumptions—not habit. State the unit of analysis, sample size, test/model, relevant assumptions, and multiple-testing approach. Report effect sizes and uncertainty where appropriate. Distinguish exploratory from confirmatory analyses.

Do not silently remove outliers, impute missing values, normalize, transform, or filter observations in ways that materially affect conclusions. Document the rationale and assess sensitivity when appropriate.

### 3.3 Biological interpretation

Challenge whether the analysis actually answers the biological question.

For example:

- Are labels and ground truth biologically meaningful and sufficiently validated?
- Does a classifier distinguish the biological mechanism of interest, or merely treatment, dose, batch, donor, or acquisition conditions?
- Are observed morphology or molecular features specific to the proposed mechanism, or compatible with multiple explanations?
- Does the experimental design support the claimed temporal, causal, or mechanistic interpretation?
- Are conclusions being generalized beyond the sampled patients, cell types, treatments, or experimental conditions?

Separate observations, model predictions, statistical associations, and mechanistic interpretations. Clearly state limitations and alternative explanations.

## 4. Data integrity, metadata, and provenance

### 4.1 Protect source data

- Treat raw experimental data as immutable.
- Never overwrite, rename, delete, or modify raw data as part of routine analysis.
- Do not commit large experimental datasets, generated data, caches, or machine-specific artifacts to Git.
- Store intermediate products separately from final results.
- Before replacing or deleting an existing derived output, inspect what it contains and preserve it unless replacement is explicitly safe and authorized.
- Never assume a directory is disposable based only on its name.

### Retrieve data from the NAS and establish the git root directory
```python
from nas_path_package.core import init_notebook, nas_path_check

root_dir, in_notebook = init_notebook()
data_dir = nas_path_check(root_dir, nas_name="bandicoot")
```


### 4.2 Preserve sample identity and metadata

Preserve identifiers and relevant experimental metadata through every transformation. Depending on the experiment, this may include:

- Patient, donor, subject, or biological replicate.
- Sample, cell line, organoid, culture, and treatment identifiers.
- Treatment, dose, duration, and control identity.
- Plate, well, field of view, image, and object identifiers.
- Acquisition date, instrument, settings, channels, resolution, and other imaging metadata.
- Segmentation, feature-extraction, preprocessing, and software versions.

Do not discard identifiers during aggregation or feature selection. Make the mapping between raw observations and derived profiles recoverable.

### 4.3 Traceability

For consequential analytical outputs, preserve enough information to identify:

- Input data and relevant sample selection.
- Transformations and filtering steps.
- Parameters and thresholds.
- Random seeds where stochastic methods are used.
- Software/package versions when they affect results.
- Statistical/model settings.
- The notebook or code that generated the output.

Figures and tables used to support scientific conclusions must be traceable to their source data and analytical steps. Save the plotted/source data when practical.

### 4.4 Choose appropriate data formats

Use formats suited to the data and downstream work; do not force every artifact into one format.

Examples:

- Parquet or Arrow for tabular analytical data.
- CSV/TSV for simple interoperable tables where appropriate.
- NumPy formats for suitable dense arrays.
- Zarr for chunked, multidimensional, or large array data where appropriate.
- TIFF/OME-TIFF for microscopy image data when appropriate.
- JSON/YAML for lightweight structured configuration and metadata.
- Native formats for trained models and specialized scientific artifacts.

Consider schema, data types, metadata preservation, compression, random access, interoperability, and scale. Pandas, Polars, DuckDB, NumPy, and Arrow are all acceptable; choose based on the task rather than enforcing one dataframe library.

## 5. Python, R, and visualization

### 5.1 Python for analysis

Python is the default language for scientific data analysis and computational workflows.

Use established scientific libraries where appropriate, such as NumPy, SciPy, pandas, Polars, scikit-learn, statsmodels, PyTorch, scikit-image, tifffile, and domain-specific packages. This is an illustrative list, not a requirement to use all of them.

Do not use CellProfiler as the default analysis environment. Use it only when the project explicitly requires it or when a particular CellProfiler capability is justified.

### 5.2 R and ggplot2 for analytical figures

R with ggplot2 is the preferred default for analytical and publication-quality statistical figures.

Plot R code in a separate notebook cell or script, rather than embedding it in Python with rpy2 or similar. This keeps the analytical workflow clear and avoids unnecessary complexity.

- Prefer ggplot2 for statistical plots and publication figures.
- Use Python visualization when it is more appropriate for exploratory work, image display/rendering, or a Python-native interactive workflow.
- Follow existing project themes and visual conventions.
- Use consistent labels, units, scales, and meaningful legends.
- Show individual observations and distributions when appropriate rather than hiding them behind summary bars.
- Make sample sizes and the unit represented by each point clear.
- Show statistical annotations and uncertainty transparently.
- Avoid misleading axis limits, unnecessary 3D charts, decorative effects, and visual encodings that obscure the data.
- Use color palettes that remain interpretable and accessible.
- Save the data used to construct important figures, along with the figure itself, when practical.

Save figures as PNG only, at 600 dpi. Do not write PDF, SVG, or other figure formats.

Use large, legible text in every figure: set `base_size = 14` in `theme_bw()` for standard plots (`base_size = 13` for dense multi-facet grids) and keep in-plot `geom_text`/`geom_label` annotations at `size >= 3.0`–`3.6`.

R notebooks are laid out as imports, then data loading, then plotting. Plot cells only draw: any reshaping stays minimal and the data frames come from the loading cell.

Write each ggplot2 figure in this format: set `width`, `height` and `dpi` on one line first, pass the same values to the notebook's inline plot device with `options(repr.plot.width = width, repr.plot.height = height, repr.plot.res = dpi)` on the next line, build the plot inside parentheses with one layer per line and the `+` at the start of each line, then `ggsave` with those variables, then `print`:

```r
width <- 12; height <- 3.6; dpi <- 600
options(repr.plot.width = width, repr.plot.height = height, repr.plot.res = dpi)
p <- (
    ggplot(photobleaching_control_traces, aes(hours_since_first_frame, intensity_z))
    + geom_line(aes(group = Metadata_Well), colour = "grey55", linewidth = 0.4)
    + geom_line(data = control_means, colour = "#B2182B", linewidth = 1)
    + geom_vline(data = crossings, aes(xintercept = crossing_hours), linetype = "dashed", colour = "black")
    + facet_wrap(~channel, scales = "free_y", nrow = 1)
    + labs(
        x = "Hours since first frame (nominal, 10 min/frame)",
        y = "Mean cell intensity (z-score, SD units)",
        title = "Control (DMSO) wells: mean intensity over time",
        subtitle = "grey = individual wells (n = 4), red = mean, dashed = sustained threshold crossing (0.5 SD, 1 h)"
    )
    + theme_bw(base_size = 14)
    + theme(strip.background = element_rect(fill = "grey92"))
)
ggsave(file.path(figures_dir, "control_intensity_over_time.png"), p, width = width, height = height, dpi = dpi)

print(p)
```

## 6. Machine learning and image-based profiling

### 6.1 Modeling principles

- Establish simple, appropriate baselines before complex models.
- Prefer interpretable approaches when they provide comparable scientific value.
- Justify deep learning and complex architectures against simpler alternatives.
- Separate model development, model selection, and final evaluation.
- Select validation splits that reflect the intended generalization claim.
- Avoid random splitting when related observations can occur across training and test sets.
- Group splits by the appropriate independent unit, such as patient, donor, experiment, plate, well, or time-series trajectory.
- Fit preprocessing, feature selection, normalization, dimensionality reduction, and other learned transformations using training data only, then apply them to held-out data.
- Check for leakage through identifiers, acquisition metadata, batch, treatment encoding, duplicated samples, preprocessing, or data collection structure.
- Report uncertainty and variability, not only a single metric.
- Compare performance with meaningful baselines and appropriate controls.
- Do not interpret predictive performance as mechanistic evidence without additional support.

### 6.2 Image-based profiling

For microscopy and image-derived data, explicitly consider the hierarchy from experiment to image to field of view to object/cell/organoid.

- Preserve links between image metadata, segmented objects, extracted features, and experimental metadata.
- Distinguish object-level, field-level, well-level, sample-level, and patient-level analyses.
- Avoid treating thousands of cells from a small number of biological samples as thousands of independent replicates.
- Document image acquisition and processing parameters that affect measurements.
- Consider segmentation quality, object selection, illumination, focus, saturation, channel bleed-through, resolution, and batch effects where relevant.
- Validate segmentation and feature extraction against representative images and biological expectations.
- Do not assume that more dimensions, more features, or more complex embeddings automatically provide more biological information.
- Evaluate whether aggregation removes meaningful heterogeneity or creates pseudoreplication.
- Keep image-level and object-level provenance recoverable.

For 3D and time-lapse analyses, account for spatial and temporal dependence, acquisition intervals, tracking uncertainty, missing frames, object identity changes, and the distinction between cross-sectional and longitudinal observations.

## 7. Python environment and dependencies

### 7.1 uv is the default

Use `uv` for new Python projects and Python dependency management.

- Use `pyproject.toml` as the project configuration and dependency source of truth.
- Commit and maintain `uv.lock` for reproducible environments.
- Use `uv add`, `uv remove`, `uv sync`, and related `uv` workflows rather than manually editing dependency state without checking the lockfile.
- Prefer the repository's existing Python version when it is compatible. Use Python 3.12+ for new work unless dependencies or infrastructure require otherwise.
- Use dependency groups or optional dependencies when they provide a clear separation of workflows.
- Avoid adding packages for functionality already available in the project's dependencies or the standard library.
- Inspect the existing environment and configuration before reinstalling or recreating it.
- Do not reinstall a working environment unnecessarily.
- Do not place long-lived environments in ephemeral scratch storage when a stable software location is available.

If the project also uses R, follow its established environment and lockfile conventions. Do not force Python tooling to manage R dependencies.

### 7.2 Dependency changes

Agents may install or update dependencies when needed, but must:

1. Inspect the existing configuration and environment first.
2. Prefer the smallest dependency change that solves the problem.
3. Check compatibility with the project's Python version and relevant GPU/software stack.
4. Update the appropriate project configuration and lockfile consistently.
5. Validate imports and relevant functionality after the change.
6. Report significant upgrades, removals, or compatibility compromises.

Do not perform broad dependency upgrades as incidental cleanup.

## 8. HPC, GPUs, and execution

### 8.1 Portability

Analysis code should not assume a particular machine, username, filesystem mount, cluster, partition, or GPU.

- Avoid hardcoded absolute paths tied to one user's machine.
- Use `pathlib.Path` for Python filesystem paths.
- Use configuration, command-line arguments, environment variables, or a small number of clearly documented path settings for machine-specific locations.
- Keep code, raw data, derived data, environments, and scratch storage conceptually separate.
- Make local and HPC execution as consistent as practical.
- Avoid unnecessary movement or duplication of large datasets.

### 8.2 SLURM and GPU workflows

When relevant, inspect the available hardware, CUDA/driver compatibility, installed PyTorch build, SLURM configuration, and existing environment before changing GPU dependencies or job settings.

- Make resource requests configurable.
- Do not hardcode a specific partition, account, GPU model, or cluster path unless the project explicitly targets that environment.
- Request only the CPU, memory, GPU, and walltime resources justified by the task.
- Handle unavailable GPUs and incompatible CUDA environments clearly.
- Do not assume that a CUDA-enabled package means CUDA is available at runtime.
- Avoid copying large datasets to scratch without a clear performance or workflow reason.
- Preserve logs and relevant execution parameters for substantial jobs.

Agents are permitted to run computationally expensive analyses. Before launching a substantial workload, inspect its scope and likely resource requirements, communicate what will be run, and use sensible resource limits. Do not launch duplicate jobs or overwrite existing results casually.

## 9. Code quality and validation

Keep quality practices lightweight and proportional to the analysis.

### 9.1 Ruff and pytest

- Use Ruff for Python linting and formatting where configured.
- Use pytest for reusable functions, important transformations, and logic with meaningful failure modes.
- Test assumptions, boundary cases, data schemas, identifier preservation, and transformations that could silently alter scientific results.
- Avoid writing tests for trivial notebook cells or adding elaborate test infrastructure to a one-off exploratory analysis.
- Reuse existing test conventions before introducing new ones.

### 9.2 Validation

Before declaring a task complete, perform the relevant checks available in the environment:

- Check syntax and imports for changed Python code.
- Run relevant tests and linting.
- Validate expected input/output schemas and row/object counts where meaningful.
- Check that identifiers and metadata have not been lost.
- Confirm that output files are created where expected.
- Inspect representative results rather than relying only on successful execution.
- For statistical or ML work, validate the analytical design and leakage safeguards, not just code execution.

Do not claim that a notebook, pipeline, test suite, or analysis was run unless it was actually run. Clearly distinguish checks that passed, failed, or could not be run.

## 10. Agent autonomy and permission boundaries

### 10.1 Allowed without asking

Agents may, within the scope of the user's task:

- Read and inspect repository files, notebooks, configuration, and relevant outputs.
- Create and modify code, notebooks, documentation, and project configuration.
- Run tests, linting, formatting, and validation.
- Install or update dependencies when needed.
- Run computationally expensive analyses, using sensible resource checks and limits.
- Create derived analytical outputs when they do not overwrite or destroy existing data.

Use judgment and keep the user informed about consequential decisions and substantial workloads.

### 10.2 Ask before consequential or destructive actions

Ask before:

- Deleting files or directories.
- Overwriting existing results, models, or derived datasets when the consequences are not clearly safe.
- Modifying, moving, or deleting raw data.
- Performing irreversible transformations.
- Changing scientific labels, cohort definitions, endpoints, replicate definitions, or other consequential experimental assumptions.
- Making a substantial change to the scientific interpretation or analysis design.
- Launching actions that could disrupt shared infrastructure or other users' workloads.

Do not ask for approval for every routine code edit or validation step. When a safe, reversible implementation is available, prefer it and proceed.

### 10.3 Git is user-managed

**Do not interact with Git. The user manages all Git operations.**

- Do not execute Git commands, including read-only commands such as `git status`, `git diff`, `git log`, or `git show`.
- Do not create, switch, merge, rebase, or delete branches.
- Do not commit, amend, cherry-pick, stash, pull, push, fetch, reset, revert, or alter Git history.
- Do not perform GitHub operations such as creating pull requests or editing issues unless the user explicitly changes this instruction.
- You may edit repository files, including README files, `.gitignore`, and documentation, but leave version-control operations to the user.

If version-control context would help, ask the user to provide it rather than running Git commands.

## 11. Antipatterns to avoid

Avoid these practices unless there is a clear, documented reason:

### Scientific and analytical antipatterns

- Treating technical replicates, cells, organoids, fields of view, or repeated measurements as independent biological replicates.
- Random train/test splits that leak patient, plate, well, sample, or time-series information.
- Performing feature selection, normalization, imputation, or dimensionality reduction on the full dataset before held-out evaluation.
- Using treatment identity or batch proxies as if they were biological signal.
- Reporting only p-values or only a single model score.
- Ignoring multiple testing, confounding, uncertainty, or effect sizes.
- Making mechanistic claims from correlation or predictive performance alone.
- Discarding sample identifiers or metadata during aggregation.
- Silently filtering observations or changing ground truth.

### Engineering and workflow antipatterns

- Reimplementing established scientific package functionality without justification.
- Building complicated pipelines, packages, classes, or configuration systems for one-off analyses.
- Duplicating every notebook as a script and maintaining two sources of truth.
- Putting all unrelated analysis into one enormous notebook.
- Hiding important analytical logic inside opaque helper functions.
- Creating abstractions that make the scientific reasoning harder to follow.
- Introducing dependencies without a concrete need.
- Reinstalling or recreating an environment that already works.
- Hardcoding machine-specific paths or cluster settings.
- Using one file format for every type of data.
- Treating successful code execution as proof of scientific validity.
- Overwriting raw data or existing results without safeguards.
- Running destructive cleanup commands without inspecting their effects.
- Running Git commands or modifying Git history.

## 12. Communication and task completion

For substantial tasks, communicate in this order:

1. **Understanding:** State the scientific or technical objective.
2. **Assessment:** Summarize relevant existing code, data structure, and assumptions.
3. **Concerns:** Identify scientific, statistical, or engineering risks.
4. **Approach:** Propose a proportionate implementation and explain important tradeoffs.
5. **Execution:** Make the changes and run relevant validation.
6. **Summary:** Report files changed, analyses run, checks passed/failed, outputs created, and unresolved limitations.

Keep routine tasks concise. Do not produce lengthy plans for trivial changes.

When the request is ambiguous, ask focused questions only when the ambiguity materially affects scientific validity, data integrity, or implementation. Otherwise make a reasonable, reversible choice and state the assumption.

Never fabricate results, claim unrun validation, infer unavailable metadata, or overstate the scientific conclusions.

## 13. Project-specific instructions

This file is a reusable baseline. More specific project instructions may add domain-specific requirements, data schemas, figure styles, naming conventions, hardware settings, or execution procedures.

- Read any nested `AGENTS.md` files relevant to the files being changed.
- Follow project-specific conventions when they do not conflict with the scientific safeguards and permission boundaries in this file.
- Do not copy project-specific assumptions into the universal template unless they are broadly applicable.
- When a project-specific instruction conflicts with this baseline, explain the conflict if it affects scientific validity, data integrity, or user permissions; otherwise follow the more specific instruction.

### Module `run.sh` execution convention

Each numbered analysis module has a declarative `<module>/run.sh` script designed to be run from the git root without `cd`ing into subdirectories:

- Convert notebooks using `uv run jupyter nbconvert --to script --output-dir <module>/scripts <module>/notebooks/*.ipynb`.
- List each converted script explicitly in execution order using paths relative to git root:
  - Python scripts: `uv run python <module>/scripts/<script>.py`
  - R scripts: `uvr run <module>/scripts/<script>.r`



---

## Quick checklist for agents

Before substantial analysis:

- [ ] Understand the biological question and intended conclusion.
- [ ] Inspect the existing repository and relevant instructions.
- [ ] Establish the experimental unit and replicate hierarchy.
- [ ] Check metadata, batch structure, and potential confounding.
- [ ] Identify leakage risks and appropriate validation splits.
- [ ] Preserve raw data, identifiers, and provenance.
- [ ] Choose the simplest scientifically valid method.
- [ ] Keep analysis notebook-first; abstract only when useful.
- [ ] Use Python for analysis and R/ggplot2 by default for analytical figures.
- [ ] Use `uv` for Python environment management.
- [ ] Validate important transformations and scientific assumptions.
- [ ] Leave all Git operations to the user.
