# # Plot notebook 7: hierarchical response curves
# ggplot2 figures from the tables saved by `7.hierarchical_response_curves`. Nothing is computed here. The onset-difference plot marks comparisons that passed the gate in `hierarchical_fit_gate.csv`.

# ## Imports

suppressPackageStartupMessages({ library(ggplot2); library(dplyr) })
find_root <- function(d = getwd()) {
  while (!file.exists(file.path(d, "pyproject.toml"))) { p <- dirname(d); if (p == d) stop("repo root not found"); d <- p }
  d
}
root_dir <- find_root()
results_dir <- file.path(root_dir, "3.predicting_cell_death_mode", "results")
figures_dir <- file.path(root_dir, "3.predicting_cell_death_mode", "figures")
dir.create(figures_dir, showWarnings = FALSE)

# ## Load data

hierarchical_ppc_curves <- read.csv(file.path(results_dir, "hierarchical_ppc_curves.csv"))
hierarchical_hci_minus_sytox <- read.csv(file.path(results_dir, "hierarchical_hci_minus_sytox.csv"))
hierarchical_fit_gate <- read.csv(file.path(results_dir, "hierarchical_fit_gate.csv"))

# ## Posterior predictive check
# Points are the scaled observed feature, lines the posterior-median curve of each well, for the white-noise model. The gate result per panel is in `hierarchical_fit_gate.csv`; panels that failed it (for example NucleoLive and the SYTOX LowerQuartile fit) should not be read for timing.

width <- 14; height <- 9; dpi <- 600
options(repr.plot.width = width, repr.plot.height = height, repr.plot.res = dpi)
ppc_white <- hierarchical_ppc_curves |> filter(noise == "white")
cols <- c(apoptosis = "#2166AC", pyroptosis = "#B2182B")
p <- (
    ggplot(ppc_white, aes(hours, observed, colour = treatment_class))
    + geom_point(size = 0.15, alpha = 0.3)
    + geom_line(aes(y = fit, group = well), linewidth = 0.5)
    + facet_grid(measure ~ channel, scales = "free_y")
    + scale_colour_manual(values = cols, name = "Treatment class")
    + labs(
        x = "Hours since first frame (nominal, 10 min/frame)",
        y = "Baseline-subtracted feature (SD units of the feature)",
        title = "Hierarchical logistic fits to raw well features",
        subtitle = "points = observed, lines = posterior-median curve per well; 12 wells per class"
    )
    + theme_bw(base_size = 11)
    + theme(strip.background = element_rect(fill = "grey92"), legend.position = "bottom")
)
ggsave(file.path(figures_dir, "hierarchical_fits.png"), p, width = width, height = height, dpi = dpi)

print(p)

# ## HCI minus SYTOX onset
# Median and 95% credible interval of the class-mean onset difference (hours). Negative means the HCI stain moves earlier. Hollow points did not pass the gate on both stains.

width <- 12; height <- 6; dpi <- 600
options(repr.plot.width = width, repr.plot.height = height, repr.plot.res = dpi)
d <- hierarchical_hci_minus_sytox |> mutate(usable = as.logical(usable))
p <- (
    ggplot(d, aes(median_diff_h, interaction(hci_channel, noise, sep = " / "), colour = treatment_class, shape = usable))
    + geom_vline(xintercept = 0, linetype = "dashed")
    + geom_pointrange(aes(xmin = lo, xmax = hi), position = position_dodge(width = 0.5), size = 0.25)
    + facet_wrap(~measure, ncol = 1, scales = "free")
    + scale_colour_manual(values = cols, name = "Treatment class")
    + scale_shape_manual(values = c(`TRUE` = 16, `FALSE` = 1), name = "Passed gate")
    + labs(
        x = "Onset difference, HCI minus SYTOX (hours; negative = HCI earlier)",
        y = "HCI stain / noise model",
        title = "Hierarchical onset difference, HCI vs SYTOX",
        subtitle = "intervals describe the fitted curves of 12 wells on one plate, not a population"
    )
    + theme_bw(base_size = 11)
    + theme(strip.background = element_rect(fill = "grey92"), legend.position = "bottom")
)
ggsave(file.path(figures_dir, "hierarchical_onset_difference.png"), p, width = width, height = height, dpi = dpi)

print(p)
