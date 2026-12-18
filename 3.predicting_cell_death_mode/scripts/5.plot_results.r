# # 4. Plot module 4 results (R / ggplot2)
# Figures drawn from the tables written by notebooks 0-3. Run those first.

# ## Imports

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

# ## Load data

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
set_levels <- c("hci_nuclei", "sytox_nuclei", "nucleolive_nuclei", "hci_intensity", "sytox_intensity", "nucleolive_intensity")
set_labels <- c("HCI (3 stains), nuclei profile", "SYTOX, nuclei profile", "NucleoLive, nuclei profile", "HCI (3 stains), intensity only", "SYTOX, intensity only", "NucleoLive, intensity only")
method_of <- function(s) ifelse(grepl("^sytox", s), "SYTOX Green", ifelse(grepl("^nucleolive", s), "NucleoLive", "HCI (3 stains)"))
method_colours <- c("HCI (3 stains)" = "#B2182B", "NucleoLive" = "#E08214", "SYTOX Green" = "#2166AC")
comparisons <- data.frame(
  comparison = rep(c("1a nuclei profile: HCI vs SYTOX", "1b intensity only: HCI vs SYTOX", "1c nuclei profile: NucleoLive vs SYTOX", "1d intensity only: NucleoLive vs SYTOX"), each = 2),
  feature_set = c("hci_nuclei", "sytox_nuclei", "hci_intensity", "sytox_intensity", "nucleolive_nuclei", "sytox_nuclei", "nucleolive_intensity", "sytox_intensity")
)
well_design <- read.csv(file.path(results_dir, "well_design.csv"))

# ## Plots

# ## balanced_accuracy_over_time

d <- balanced_accuracy_over_time %>% inner_join(comparisons, by = "feature_set", relationship = "many-to-many")
d$hours <- (d$time - 1) / 6
d$method <- method_of(d$feature_set)
fit <- ode_fit_observed %>% filter(target == "balanced accuracy") %>% inner_join(comparisons, by = "feature_set", relationship = "many-to-many")
grid <- data.frame(hours = seq(0, 47.83, length.out = 300))
fitted <- merge(fit, grid)
fitted$ba <- fitted$b + (fitted$K - fitted$b) / (1 + exp(-fitted$r * (fitted$hours - fitted$t_mid)))
fitted$method <- method_of(fitted$feature_set)
knee <- fit; knee$method <- method_of(knee$feature_set)
col_only <- reference_position_models$balanced_accuracy[reference_position_models$model == "plate column only"]
width <- 12; height <- 7; dpi <- 600
options(repr.plot.width = width, repr.plot.height = height, repr.plot.res = dpi)
p <- (
    ggplot(d, aes(hours, balanced_accuracy, colour = method))
    + geom_hline(yintercept = 1 / 3, linetype = 3)
    + geom_hline(yintercept = col_only, linetype = 4, colour = "grey50")
    + geom_line(linewidth = 0.35, alpha = 0.7)
    + geom_line(data = fitted, aes(y = ba), linewidth = 0.9, linetype = 2)
    + geom_vline(data = knee, aes(xintercept = t_knee, colour = method), linewidth = 0.5)
    + facet_wrap(~comparison, nrow = 2)
    + scale_colour_manual(values = method_colours)
    + coord_cartesian(ylim = c(0, 1))
    + labs(
        x = "Hours since first frame (nominal)", y = "Balanced accuracy (3 classes, whole wells held out)", colour = NULL,
        title = "Death-mode classification over time: HCI vs SYTOX",
        subtitle = "thin = observed, dashed = logistic ODE fit, vertical line = slope shift (t_knee); dotted = chance (1/3), grey dash-dot = plate column alone"
    )
    + theme_bw(base_size = 10)
    + theme(strip.background = element_rect(fill = "grey92"), legend.position = "bottom")
)
ggsave(file.path(figures_dir, "balanced_accuracy_over_time.png"), p, width = width, height = height, dpi = dpi)

print(p)

# ## ode_timing

d <- ode_fit_summary %>% filter(target == "balanced accuracy", metric %in% c("t_knee", "t_mid", "t_90"))
d$metric <- factor(d$metric, c("t_knee", "t_mid", "t_90"), c("slope shift (onset)", "steepest rise", "90% of the rise"))
d$feature_set <- factor(d$feature_set, rev(set_levels), rev(set_labels))
d$method <- method_of(as.character(d$feature_set)); d$method <- ifelse(grepl("SYTOX", d$feature_set), "SYTOX Green", ifelse(grepl("NucleoLive", d$feature_set), "NucleoLive", "HCI (3 stains)"))
width <- 11; height <- 4.5; dpi <- 600
options(repr.plot.width = width, repr.plot.height = height, repr.plot.res = dpi)
p <- (
    ggplot(d, aes(observed, feature_set, colour = method))
    + geom_errorbarh(aes(xmin = ci_low, xmax = ci_high), height = 0.25)
    + geom_point(size = 2)
    + facet_wrap(~metric, nrow = 1)
    + scale_colour_manual(values = method_colours)
    + labs(
        x = "Hours since first frame (nominal)", y = NULL, colour = NULL,
        title = "When does each feature set start to call the death mode?",
        subtitle = "points = fit to the observed curve; bars = 95% well-level bootstrap interval of the fitted parameter"
    )
    + theme_bw(base_size = 10)
    + theme(strip.background = element_rect(fill = "grey92"), legend.position = "none")
)
ggsave(file.path(figures_dir, "ode_timing.png"), p, width = width, height = height, dpi = dpi)

print(p)

# ## ode_timing_differences

d <- ode_timing_differences %>% filter(target == "balanced accuracy")
d$metric <- factor(d$metric, c("t_knee", "t_mid", "t_90"), c("slope shift (onset)", "steepest rise", "90% of the rise"))
d$comparison <- factor(d$comparison, rev(unique(d$comparison)))
width <- 10; height <- 4; dpi <- 600
options(repr.plot.width = width, repr.plot.height = height, repr.plot.res = dpi)
p <- (
    ggplot(d, aes(observed_diff_hours, comparison))
    + geom_vline(xintercept = 0, linetype = 2)
    + geom_errorbarh(aes(xmin = ci_low, xmax = ci_high), height = 0.25)
    + geom_point(size = 2)
    + facet_wrap(~metric, nrow = 1, scales = "free_x")
    + labs(
        x = "Hours: first method minus SYTOX (negative = first method earlier)", y = NULL,
        title = "Timing difference of the response curve",
        subtitle = "paired well-level bootstrap, 95% interval"
    )
    + theme_bw(base_size = 10)
    + theme(strip.background = element_rect(fill = "grey92"))
)
ggsave(file.path(figures_dir, "ode_timing_differences.png"), p, width = width, height = height, dpi = dpi)

print(p)

# ## paired_accuracy_difference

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
    + geom_text(aes(y = ci_high, label = label), vjust = -0.6, size = 2.6)
    + facet_wrap(~comparison, nrow = 1)
    + labs(
        x = "Window of the run", y = "Balanced accuracy: first method minus SYTOX",
        title = "Difference in death-mode accuracy, paired by well",
        subtitle = "bars = 95% well-level bootstrap; text = BH q-value of the exact sign-flip test where q < 0.05; 28 wells, one plate"
    )
    + theme_bw(base_size = 10)
    + theme(strip.background = element_rect(fill = "grey92"), axis.text.x = element_text(angle = 25, hjust = 1))
)
ggsave(file.path(figures_dir, "paired_accuracy_difference.png"), p, width = width, height = height, dpi = dpi)

print(p)

# ## chance_check

d <- permutation_null
d$feature_set <- factor(d$feature_set, set_levels, set_labels)
width <- 11; height <- 5; dpi <- 600
options(repr.plot.width = width, repr.plot.height = height, repr.plot.res = dpi)
p <- (
    ggplot(d, aes(hours))
    + geom_ribbon(aes(ymin = null_mean, ymax = null_q95), fill = "grey80")
    + geom_line(aes(y = observed_ba), colour = "#B2182B")
    + geom_point(aes(y = observed_ba), colour = "#B2182B", size = 1.6)
    + facet_wrap(~feature_set, nrow = 2)
    + labs(
        x = "Hours since first frame (nominal)", y = "Balanced accuracy",
        title = "Each feature set against a label-permutation null",
        subtitle = "red = observed; grey band = permutation mean to 95th percentile (100 permutations, whole cross-validation re-run)"
    )
    + theme_bw(base_size = 10)
    + theme(strip.background = element_rect(fill = "grey92"))
)
ggsave(file.path(figures_dir, "chance_check.png"), p, width = width, height = height, dpi = dpi)

print(p)

# ## per_class_recall_over_time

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
width <- 15; height <- 7; dpi <- 600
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
    + theme_bw(base_size = 9)
    + theme(strip.background = element_rect(fill = "grey92"), legend.position = "bottom")
)
ggsave(file.path(figures_dir, "per_class_recall_over_time.png"), p, width = width, height = height, dpi = dpi)

print(p)

# ## confusion

w_show <- intersect(c("6-16 h", "16-32 h", "32-48 h"), unique(confusion_mean_probability$window))
if (length(w_show) > 2) w_show <- w_show[c(1, length(w_show))]
d <- confusion_mean_probability %>% filter(window %in% w_show)
d$feature_set <- factor(d$feature_set, set_levels, set_labels)
lv <- c("pyroptosis", "apoptosis", "control")
d$true <- factor(d$true, rev(lv)); d$predicted <- factor(d$predicted, lv)
d$window <- factor(d$window, w_show)
width <- 9; height <- 12; dpi <- 600
options(repr.plot.width = width, repr.plot.height = height, repr.plot.res = dpi)
p <- (
    ggplot(d, aes(predicted, true, fill = mean_probability))
    + geom_tile(colour = "white")
    + geom_text(aes(label = sprintf("%.2f", mean_probability)), size = 2.8)
    + facet_grid(feature_set ~ window)
    + scale_fill_gradient(low = "white", high = "#2166AC", limits = c(0, 1), name = "mean\nprobability")
    + labs(
        x = "Predicted class", y = "True class",
        title = "Where each feature set puts each death mode",
        subtitle = "mean out-of-fold predicted probability over the window"
    )
    + theme_bw(base_size = 9)
    + theme(strip.background = element_rect(fill = "grey92"), axis.text.x = element_text(angle = 30, hjust = 1))
)
ggsave(file.path(figures_dir, "confusion.png"), p, width = width, height = height, dpi = dpi)

print(p)

# ## coefficient_share_by_channel

d <- coefficient_share_by_channel %>% filter(time == 73)
d$feature_set <- factor(d$feature_set, set_levels, set_labels)
d$class <- factor(d$class, lv)
width <- 11; height <- 6; dpi <- 600
options(repr.plot.width = width, repr.plot.height = height, repr.plot.res = dpi)
p <- (
    ggplot(d, aes(class, share, fill = channel))
    + geom_col()
    + facet_wrap(~feature_set, nrow = 2)
    + scale_fill_brewer(palette = "Set2")
    + labs(
        x = NULL, y = "Share of total |coefficient|", fill = "Stain",
        title = "Which stain carries the call for each class (12 h)",
        subtitle = "elastic-net fit on all 28 wells; descriptive, not a test"
    )
    + theme_bw(base_size = 10)
    + theme(strip.background = element_rect(fill = "grey92"), axis.text.x = element_text(angle = 25, hjust = 1))
)
ggsave(file.path(figures_dir, "coefficient_share_by_channel.png"), p, width = width, height = height, dpi = dpi)

print(p)

# ## dose_generalization

d <- dose_generalization %>% group_by(feature_set, time) %>% summarise(ba = mean(balanced_accuracy), .groups = "drop")
d$hours <- (d$time - 1) / 6
d$method <- ifelse(grepl("^sytox", d$feature_set), "SYTOX Green", ifelse(grepl("^nucleolive", d$feature_set), "NucleoLive", "HCI (3 stains)"))
d$profile <- ifelse(grepl("nuclei", d$feature_set), "nuclei profile", "intensity only")
width <- 10; height <- 4.5; dpi <- 600
options(repr.plot.width = width, repr.plot.height = height, repr.plot.res = dpi)
p <- (
    ggplot(d, aes(hours, ba, colour = method, group = feature_set))
    + geom_hline(yintercept = 1 / 3, linetype = 3)
    + geom_line(linewidth = 0.5)
    + facet_wrap(~profile)
    + scale_colour_manual(values = method_colours)
    + coord_cartesian(ylim = c(0, 1))
    + labs(
        x = "Hours since first frame (nominal)", y = "Balanced accuracy on the unseen dose", colour = NULL,
        title = "Does the call carry over to a dose not seen in training?",
        subtitle = "train on one dose of each class, test on the other (both directions averaged); dotted = chance"
    )
    + theme_bw(base_size = 10)
    + theme(strip.background = element_rect(fill = "grey92"), legend.position = "bottom")
)
ggsave(file.path(figures_dir, "dose_generalization.png"), p, width = width, height = height, dpi = dpi)

print(p)

# ## dynestyx_timing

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
    + theme_bw(base_size = 10)
    + theme(strip.background = element_rect(fill = "grey92"), legend.position = "bottom")
)
ggsave(file.path(figures_dir, "dynestyx_timing.png"), p, width = width, height = height, dpi = dpi)

print(p)

# ## dynestyx_paired_timing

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
    + theme_bw(base_size = 10)
    + theme(strip.background = element_rect(fill = "grey92"), legend.position = "bottom")
)
ggsave(file.path(figures_dir, "dynestyx_paired_timing.png"), p, width = width, height = height, dpi = dpi)

print(p)

# ## dynestyx_well_fits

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
    + theme_bw(base_size = 9)
    + theme(strip.background = element_rect(fill = "grey92"), legend.position = "bottom")
)
ggsave(file.path(figures_dir, "dynestyx_well_fits.png"), p, width = width, height = height, dpi = dpi)

print(p)
