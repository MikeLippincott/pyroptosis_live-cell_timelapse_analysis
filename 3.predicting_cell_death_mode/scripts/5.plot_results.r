suppressPackageStartupMessages({ library(ggplot2); library(dplyr); library(tidyr); library(patchwork) })
find_root <- function(d = getwd()) {
  while (!file.exists(file.path(d, "pyproject.toml"))) { p <- dirname(d); if (p == d) stop("repo root not found"); d <- p }
  d
}
root_dir <- find_root()
module_dir <- file.path(root_dir, "3.predicting_cell_death_mode")
results_dir <- file.path(module_dir, "results")
figures_dir <- file.path(module_dir, "figures")
dir.create(figures_dir, showWarnings = FALSE)

balanced_accuracy_over_time <- read.csv(file.path(results_dir, "balanced_accuracy_over_time.csv"))
reference_position_models <- read.csv(file.path(results_dir, "reference_position_models.csv"))
ode_fit_observed <- read.csv(file.path(results_dir, "ode_fit_observed.csv"))
ode_fit_summary <- read.csv(file.path(results_dir, "ode_fit_summary.csv"))
ode_timing_differences <- read.csv(file.path(results_dir, "ode_timing_differences.csv"))
paired_tests <- read.csv(file.path(results_dir, "paired_tests.csv"))
permutation_null <- read.csv(file.path(results_dir, "permutation_null.csv"))
per_class_recall_over_time <- read.csv(file.path(results_dir, "per_class_recall_over_time.csv"))
per_class_probabilities_over_time <- read.csv(file.path(results_dir, "per_class_probabilities_over_time.csv"))
confusion_mean_probability <- read.csv(file.path(results_dir, "confusion_mean_probability.csv"))
coefficient_share_by_channel <- read.csv(file.path(results_dir, "coefficient_share_by_channel.csv"))
dose_generalization <- read.csv(file.path(results_dir, "dose_generalization.csv"))
dynestyx_group_timing <- read.csv(file.path(results_dir, "dynestyx_group_timing.csv"))
dynestyx_paired_timing <- read.csv(file.path(results_dir, "dynestyx_paired_timing.csv"))
dynestyx_curves <- read.csv(file.path(results_dir, "dynestyx_curves.csv"))
dynestyx_process_noise <- read.csv(file.path(results_dir, "dynestyx_process_noise.csv"))
dynestyx_well_posteriors <- read.csv(file.path(results_dir, "dynestyx_well_posteriors.csv"))
set_levels <- c("hci_nuclei", "sytox_nuclei", "hci_cells", "sytox_cells", "nucleolive_nuclei", "hci_intensity", "sytox_intensity", "nucleolive_intensity")
set_labels <- c("HCI (3 stains), nuclei profile", "SYTOX, nuclei profile", "HCI (3 stains), cells profile", "SYTOX, cells profile", "NucleoLive, nuclei profile", "HCI (3 stains), intensity only", "SYTOX, intensity only", "NucleoLive, intensity only")
method_of <- function(s) ifelse(grepl("^sytox", s), "SYTOX Green", ifelse(grepl("^nucleolive", s), "NucleoLive", "HCI (3 stains)"))
method_colours <- c("HCI (3 stains)" = "#B2182B", "NucleoLive" = "#E08214", "SYTOX Green" = "#2166AC")
comparisons <- data.frame(
  comparison = rep(c("1a nuclei profile: HCI vs SYTOX", "1b intensity only: HCI vs SYTOX", "1c nuclei profile: NucleoLive vs SYTOX", "1d intensity only: NucleoLive vs SYTOX"), each = 2),
  feature_set = c("hci_nuclei", "sytox_nuclei", "hci_intensity", "sytox_intensity", "nucleolive_nuclei", "sytox_nuclei", "nucleolive_intensity", "sytox_intensity")
)
well_design <- read.csv(file.path(results_dir, "well_design.csv"))

d <- balanced_accuracy_over_time %>% inner_join(comparisons, by = "feature_set", relationship = "many-to-many")
d$hours <- (d$time - 1) / 6
d$method <- method_of(d$feature_set)
fit <- ode_fit_observed %>% filter(target == "balanced accuracy") %>% inner_join(comparisons, by = "feature_set", relationship = "many-to-many")
grid <- data.frame(hours = seq(0, max(d$hours), length.out = 300))
fitted <- merge(fit, grid)
fitted$ba <- fitted$b + (fitted$K - fitted$b) / (1 + exp(-fitted$r * (fitted$hours - fitted$t_mid)))
fitted$method <- method_of(fitted$feature_set)
knee <- fit; knee$method <- method_of(knee$feature_set)
col_only <- reference_position_models$balanced_accuracy[reference_position_models$model == "plate column only"]
perm <- permutation_null %>% inner_join(comparisons, by = "feature_set", relationship = "many-to-many")
width <- 12; height <- 7; dpi <- 600
options(repr.plot.width = width, repr.plot.height = height, repr.plot.res = dpi)
p <- (
    ggplot(d, aes(hours, balanced_accuracy, colour = method))
    + geom_hline(yintercept = 1 / 3, linetype = 3)
    + geom_hline(yintercept = col_only, linetype = 4, colour = "grey50")
    + geom_ribbon(data = perm, aes(x = hours, ymin = null_mean, ymax = null_q95, group = feature_set), fill = "grey65", alpha = 0.25, inherit.aes = FALSE)
    + geom_line(data = perm, aes(x = hours, y = null_mean, group = feature_set), colour = "grey35", linetype = "dotted", linewidth = 0.6, inherit.aes = FALSE)
    + geom_line(linewidth = 0.35, alpha = 0.7)
    + geom_line(data = fitted, aes(y = ba), linewidth = 0.9, linetype = 2)
    + geom_vline(data = knee, aes(xintercept = t_knee, colour = method), linewidth = 0.5)
    + facet_wrap(~comparison, nrow = 2)
    + scale_colour_manual(values = method_colours)
    + coord_cartesian(ylim = c(0, 1))
    + labs(
        x = "Hours since first frame (nominal)", y = "Balanced accuracy (3 classes, whole wells held out)", colour = NULL,
        title = "Death-mode classification over time: HCI vs SYTOX",
        subtitle = "thin = observed, dashed = logistic ODE fit, vertical = t_knee; grey band/dotted = shuffled-label baseline (mean to 95th pct), dash-dot = plate column alone"
    )
    + theme_bw(base_size = 14)
    + theme(strip.background = element_rect(fill = "grey92"), legend.position = "bottom")
)
ggsave(file.path(figures_dir, "balanced_accuracy_over_time.png"), p, width = width, height = height, dpi = dpi)

print(p)

d <- paired_tests
d$window <- factor(d$window, c("0-6 h", "6-16 h", "16-32 h", "32-48 h"))
d$label <- ifelse(d$q_sign_flip < 0.05, sprintf("q=%.3f", d$q_sign_flip), "")
width <- 11; height <- 4.5; dpi <- 600
options(repr.plot.width = width, repr.plot.height = height, repr.plot.res = dpi)
p <- (
    ggplot(d, aes(window, diff_ba))
    + geom_hline(yintercept = 0, linetype = 2)
    + geom_errorbar(aes(ymin = ci_low, ymax = ci_high), width = 0.2)
    + geom_point(size = 2)
    + geom_text(aes(y = ci_high, label = label), vjust = -0.6, size = 3.6)
    + facet_wrap(~comparison, nrow = 1)
    + labs(
        x = "Window of the run", y = "Balanced accuracy: first method minus SYTOX",
        title = "Difference in death-mode accuracy, paired by well",
        subtitle = "bars = 95% well-level bootstrap; text = BH q-value of the exact sign-flip test where q < 0.05; 28 wells, one plate"
    )
    + theme_bw(base_size = 14)
    + theme(strip.background = element_rect(fill = "grey92"), axis.text.x = element_text(angle = 25, hjust = 1))
)
ggsave(file.path(figures_dir, "paired_accuracy_difference.png"), p, width = width, height = height, dpi = dpi)

print(p)

roll_mean <- function(x, half_w = 4) sapply(seq_along(x), function(i) mean(x[max(1, i - half_w):min(length(x), i + half_w)]))
d <- per_class_probabilities_over_time %>%
  arrange(feature_set, true, predicted, time) %>%
  group_by(feature_set, true, predicted) %>%
  mutate(p_smooth = roll_mean(mean_probability, half_w = 4)) %>%
  ungroup()
d$hours <- (d$time - 1) / 6
d$feature_set <- factor(d$feature_set, set_levels, set_labels)
d$true <- factor(d$true, c("pyroptosis", "apoptosis", "control"), c("True: Pyroptosis (n=12)", "True: Apoptosis (n=12)", "True: DMSO (n=4)"))
d$predicted <- factor(d$predicted, c("pyroptosis", "apoptosis", "control"), c("P(pyroptosis)", "P(apoptosis)", "P(control)"))
pred_colours <- c("P(pyroptosis)" = "#B2182B", "P(apoptosis)" = "#2166AC", "P(control)" = "grey45")
width <- 18; height <- 7; dpi <- 600
options(repr.plot.width = width, repr.plot.height = height, repr.plot.res = dpi)
p <- (
    ggplot(d, aes(hours, mean_probability, colour = predicted, group = predicted))
    + geom_hline(yintercept = 1 / 3, linetype = 3)
    + geom_line(linewidth = 0.25, alpha = 0.25)
    + geom_line(aes(y = p_smooth), linewidth = 0.85)
    + facet_grid(true ~ feature_set)
    + scale_colour_manual(values = pred_colours)
    + coord_cartesian(ylim = c(0, 1))
    + labs(
        x = "Hours since first frame (nominal)", y = "Mean predicted class probability", colour = "Predicted class",
        title = "Predicted probability of each class over time, by true class and feature set",
        subtitle = "thin = per-frame probability, thick = 9-frame (1.5 h) centered sliding mean; dotted = chance (1/3)"
    )
    + theme_bw(base_size = 13)
    + theme(strip.background = element_rect(fill = "grey92"), legend.position = "bottom")
)
ggsave(file.path(figures_dir, "per_class_recall_over_time.png"), p, width = width, height = height, dpi = dpi)

print(p)

d <- dynestyx_group_timing %>% filter(metric == "t_knee")
d$feature_set <- factor(d$feature_set, rev(set_levels), rev(set_labels))
d$model <- factor(d$model, c("ode", "sde"), c("deterministic ODE", "ODE + process noise"))
d$treatment_class <- factor(d$treatment_class, c("pyroptosis", "apoptosis"), c("Pyroptosis (Nigericin+LPS, Flagellin)", "Apoptosis (Staurosporine, Thapsigargin)"))
width <- 11; height <- 4.5; dpi <- 600
options(repr.plot.width = width, repr.plot.height = height, repr.plot.res = dpi)
p <- (
    ggplot(d, aes(median, feature_set, colour = model))
    + geom_errorbarh(aes(xmin = ci_low, xmax = ci_high), height = 0.3, position = position_dodge(width = 0.6))
    + geom_point(position = position_dodge(width = 0.6), size = 2)
    + facet_wrap(~treatment_class, nrow = 1)
    + scale_colour_manual(values = c("deterministic ODE" = "#2166AC", "ODE + process noise" = "#B2182B"))
    + labs(
        x = "Onset of the response (slope shift, hours since first frame)", y = NULL, colour = NULL,
        title = "Bayesian onset of death-mode confidence (dynestyx), mean over the 12 wells of each class",
        subtitle = "point = posterior median, bar = 95% credible interval; each well fitted separately, well-level uncertainty propagated"
    )
    + theme_bw(base_size = 14)
    + theme(strip.background = element_rect(fill = "grey92"), legend.position = "bottom")
)
ggsave(file.path(figures_dir, "dynestyx_timing.png"), p, width = width, height = height, dpi = dpi)

print(p)

d <- dynestyx_paired_timing %>% filter(group == "all treated", metric %in% c("t_knee", "t_90"))
d$metric <- factor(d$metric, c("t_knee", "t_90"), c("onset (slope shift)", "90% of the rise"))
d$model <- factor(d$model, c("ode", "sde"), c("deterministic ODE", "ODE + process noise"))
d$comparison <- factor(d$comparison, rev(unique(d$comparison)))
width <- 10; height <- 4.5; dpi <- 600
options(repr.plot.width = width, repr.plot.height = height, repr.plot.res = dpi)
p <- (
    ggplot(d, aes(median_diff, comparison, colour = model))
    + geom_vline(xintercept = 0, linetype = 2)
    + geom_errorbarh(aes(xmin = ci_low, xmax = ci_high), height = 0.3, position = position_dodge(width = 0.6))
    + geom_point(position = position_dodge(width = 0.6), size = 2)
    + facet_wrap(~metric, nrow = 1, scales = "free_x")
    + scale_colour_manual(values = c("deterministic ODE" = "#2166AC", "ODE + process noise" = "#B2182B"))
    + labs(
        x = "Hours: first method minus SYTOX (negative = first method earlier)", y = NULL, colour = NULL,
        title = "Paired timing difference, 24 treated wells (dynestyx posteriors)",
        subtitle = "median and 95% credible interval of the well-averaged difference"
    )
    + theme_bw(base_size = 14)
    + theme(strip.background = element_rect(fill = "grey92"), legend.position = "bottom")
)
ggsave(file.path(figures_dir, "dynestyx_paired_timing.png"), p, width = width, height = height, dpi = dpi)

print(p)

d <- dynestyx_curves %>% filter(model == "ode", feature_set %in% c("hci_nuclei", "sytox_nuclei")) %>%
  left_join(well_design %>% select(well = Metadata_Well, treatment_class, condition), by = "well") %>%
  arrange(treatment_class, condition, well)
d$well <- factor(d$well, levels = unique(d$well))
well_labels <- setNames(well_design$condition, well_design$Metadata_Well)
d$method <- ifelse(grepl("^sytox", d$feature_set), "SYTOX Green", "HCI (3 stains)")
width <- 12; height <- 8; dpi <- 600
options(repr.plot.width = width, repr.plot.height = height, repr.plot.res = dpi)
p <- (
    ggplot(d, aes(hours, colour = method, fill = method))
    + geom_ribbon(aes(ymin = fit_lo, ymax = fit_hi), alpha = 0.2, colour = NA)
    + geom_line(aes(y = observed), linewidth = 0.3, alpha = 0.6)
    + geom_line(aes(y = fit_median), linewidth = 0.8)
    + facet_wrap(~well, ncol = 4, labeller = labeller(well = well_labels))
    + scale_colour_manual(values = method_colours)
    + scale_fill_manual(values = method_colours)
    + coord_cartesian(ylim = c(0, 1))
    + labs(
        x = "Hours since first frame (nominal)", y = "Probability assigned to the well's true class", colour = NULL, fill = NULL,
        title = "Per-well logistic ODE fits (nuclei profile)",
        subtitle = "thin = out-of-fold probability, thick = posterior median curve, band = 95% credible interval of the curve (deterministic ODE)"
    )
    + theme_bw(base_size = 13)
    + theme(strip.background = element_rect(fill = "grey92"), legend.position = "bottom")
)
ggsave(file.path(figures_dir, "dynestyx_well_fits.png"), p, width = width, height = height, dpi = dpi)

print(p)

d <- dynestyx_well_posteriors %>%
  filter(model == "ode", feature_set %in% c("hci_nuclei", "sytox_nuclei", "hci_cells", "sytox_cells")) %>%
  left_join(well_design %>% select(well = Metadata_Well, treatment_class, condition), by = "well")
d$method <- method_of(d$feature_set)
d$compartment <- factor(ifelse(grepl("cells$", d$feature_set), "Cells profile", "Nuclei profile"), c("Nuclei profile", "Cells profile"))
d <- d %>% arrange(treatment_class, condition)
d$condition <- factor(d$condition, levels = rev(unique(d$condition)))
width <- 11; height <- 5.5; dpi <- 600
options(repr.plot.width = width, repr.plot.height = height, repr.plot.res = dpi)
p <- (
    ggplot(d, aes(t_mid_median, condition, colour = method, fill = method))
    + geom_boxplot(outlier.shape = NA, alpha = 0.2, width = 0.6, position = position_dodge(width = 0.72))
    + geom_point(size = 2, alpha = 0.85, position = position_jitterdodge(jitter.width = 0.12, dodge.width = 0.72))
    + facet_wrap(~compartment, nrow = 1)
    + scale_colour_manual(values = method_colours, name = NULL)
    + scale_fill_manual(values = method_colours, name = NULL)
    + labs(
        x = "Response midpoint t_mid (hours since first frame, posterior median per well)",
        y = NULL,
        title = "Per-treatment response midpoint: HCI vs SYTOX in nuclei and cells",
        subtitle = "each point = one well's hierarchical dynestyx ODE posterior median (t_mid)"
    )
    + theme_bw(base_size = 14)
    + theme(strip.background = element_rect(fill = "grey92"), legend.position = "bottom")
)
ggsave(file.path(figures_dir, "dynestyx_midpoint_by_treatment.png"), p, width = width, height = height, dpi = dpi)

print(p)
