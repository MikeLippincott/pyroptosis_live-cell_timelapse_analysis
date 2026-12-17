# # Plot module 3: feature curves over time
# ggplot2 figures drawn from the tables saved by `0.feature_over_time`. Run that notebook first. Nothing is computed here beyond plotting-level summaries.

# ## Imports

suppressPackageStartupMessages({ library(ggplot2); library(dplyr) })
find_root <- function(d = getwd()) {
  while (!file.exists(file.path(d, "pyproject.toml"))) { p <- dirname(d); if (p == d) stop("repo root not found"); d <- p }
  d
}
root_dir <- find_root()
module_dir <- file.path(root_dir, "3.compare_sytox_to_CL")
results_dir <- file.path(module_dir, "results")
figures_dir <- file.path(module_dir, "figures")
dir.create(figures_dir, showWarnings = FALSE, recursive = TRUE)

# ## Load data

feature_over_time_wells <- read.csv(file.path(results_dir, "feature_over_time_wells.csv"))
feature_over_time_classes <- read.csv(file.path(results_dir, "feature_over_time_classes.csv"))
feature_leaves_control_range <- read.csv(file.path(results_dir, "feature_leaves_control_range.csv"))

# ## Plots
# One panel per stain (columns) and measure (rows). Thin lines are wells, thick lines the class mean of $\Delta x_{w,t}$. The y-axis is free per panel because the stains are on different intensity scales.

width <- 14; height <- 9; dpi <- 600
options(repr.plot.width = width, repr.plot.height = height, repr.plot.res = dpi)
cols <- c(apoptosis = "#2166AC", pyroptosis = "#B2182B", control = "grey40")
p <- (
    ggplot(feature_over_time_wells, aes(hours, delta, colour = treatment_class))
    + geom_line(aes(group = Metadata_Well), linewidth = 0.2, alpha = 0.35)
    + geom_line(data = feature_over_time_classes, aes(y = mean, group = treatment_class), linewidth = 1)
    + facet_grid(measure ~ channel, scales = "free_y")
    + scale_colour_manual(values = cols, name = "Treatment class")
    + labs(
        x = "Hours since first frame (nominal, 10 min/frame)",
        y = "Change from the well's first three frames (feature units)",
        title = "Nuclei intensity features over time, HCI stains vs SYTOX Green",
        subtitle = "thin = wells (apoptosis 6, pyroptosis 6, control 4), thick = class mean"
    )
    + theme_bw(base_size = 11)
    + theme(strip.background = element_rect(fill = "grey92"), legend.position = "bottom")
)
ggsave(file.path(figures_dir, "feature_over_time.png"), p, width = width, height = height, dpi = dpi)

print(p)

# ## feature_leaves_control_range

d <- feature_leaves_control_range %>% filter(!is.na(hours))
width <- 8; height <- 5; dpi <- 600
options(repr.plot.width = width, repr.plot.height = height, repr.plot.res = dpi)
p <- (
    ggplot(d, aes(hours, measure, colour = channel, shape = treatment_class))
    + geom_point(size = 2.8, position = position_dodge(width = 0.45))
    + scale_colour_brewer(palette = "Dark2", name = "Channel")
    + scale_shape_manual(values = c(apoptosis = 16, pyroptosis = 17), name = "Treatment class")
    + labs(
        x = "Hours since first frame (nominal, 10 min/frame)",
        y = NULL,
        title = "First sustained departure from control well range",
        subtitle = "6 consecutive frames (1 h) outside the DMSO well min-max band"
    )
    + theme_bw(base_size = 11)
)
ggsave(file.path(figures_dir, "feature_leaves_control_range.png"), p, width = width, height = height, dpi = dpi)

print(p)
