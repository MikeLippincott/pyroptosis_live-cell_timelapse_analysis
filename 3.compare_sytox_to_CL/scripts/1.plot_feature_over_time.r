suppressPackageStartupMessages({ library(ggplot2); library(dplyr) })
find_root <- function(d = getwd()) {
  while (!file.exists(file.path(d, "pyproject.toml"))) { p <- dirname(d); if (p == d) stop("repo root not found"); d <- p }
  d
}
root_dir <- find_root()
module_dir <- file.path(root_dir, "3.compare_sytox_to_CL")
results_dir <- file.path(module_dir, "results")
figures_dir <- file.path(module_dir, "figures")

feature_over_time_wells <- read.csv(file.path(results_dir, "feature_over_time_wells.csv"))
feature_over_time_classes <- read.csv(file.path(results_dir, "feature_over_time_classes.csv"))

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
