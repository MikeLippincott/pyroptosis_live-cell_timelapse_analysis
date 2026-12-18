suppressPackageStartupMessages({ library(ggplot2); library(dplyr); library(patchwork) })
find_root <- function(d = getwd()) {
  while (!file.exists(file.path(d, "pyproject.toml"))) { p <- dirname(d); if (p == d) stop("repo root not found"); d <- p }
  d
}
root_dir <- find_root()
module_dir <- file.path(root_dir, "1.assess_photobleaching_and_clean")
results_dir <- file.path(module_dir, "results")
figures_dir <- file.path(module_dir, "figures")
dir.create(figures_dir, showWarnings = FALSE, recursive = TRUE)

photobleaching_control_traces <- read.csv(file.path(results_dir, "photobleaching_control_traces.csv"))
photobleaching_crossings <- read.csv(file.path(results_dir, "photobleaching_crossings.csv"))
phototoxicity_control_cell_counts <- read.csv(file.path(results_dir, "phototoxicity_control_cell_counts.csv"))
cytotoxicity_control_sytox <- read.csv(file.path(results_dir, "cytotoxicity_control_sytox.csv"))
sytox_cutoff <- photobleaching_crossings %>% filter(channel == "SYTOXGreen", threshold_sd == 0.1, !is.na(crossing_hours)) %>% pull(crossing_hours)
stopifnot(length(sytox_cutoff) == 1)

d <- photobleaching_control_traces
o <- photobleaching_crossings %>% filter(threshold_sd == 0.5, !is.na(crossing_hours))
m <- d %>% group_by(channel, hours_since_first_frame) %>% summarise(intensity_z = mean(intensity_z), .groups = "drop")
lv <- c("CL488", "CL640", "NucleoLive", "SYTOXGreen")
d$channel <- factor(d$channel, lv); m$channel <- factor(m$channel, lv); o$channel <- factor(o$channel, lv)
width <- 16; height <- 3.6; dpi <- 600
options(repr.plot.width = width, repr.plot.height = height, repr.plot.res = dpi)
p <- (
    ggplot(d, aes(hours_since_first_frame, intensity_z))
    + geom_line(aes(group = Metadata_Well), colour = "grey55", linewidth = 0.4)
    + geom_line(data = m, colour = "#B2182B", linewidth = 1)
    + geom_vline(data = o, aes(xintercept = crossing_hours), linetype = "dashed", colour = "black")
    + geom_vline(xintercept = sytox_cutoff, linetype = "dotted", colour = "#2166AC")
    + facet_wrap(~channel, scales = "free_y", nrow = 1)
    + labs(
        x = "Hours since first frame (nominal, 10 min/frame)",
        y = "Mean cell intensity (z-score, SD units)",
        title = "Control (DMSO) wells: mean intensity over time",
        subtitle = sprintf("grey = wells (n = 4), red = mean, dashed = 0.5 SD crossing, blue dotted = SYTOX 0.1 SD cutoff (%.1f h)", sytox_cutoff)
    )
    + theme_bw(base_size = 14)
    + theme(strip.background = element_rect(fill = "grey92"))
)
ggsave(file.path(figures_dir, "control_intensity_over_time.png"), p, width = width, height = height, dpi = dpi)

print(p)

d <- phototoxicity_control_cell_counts
base <- theme_bw(base_size = 14)
a <- (
    ggplot(d, aes(hours_since_first_frame, n_cells, colour = Metadata_Well))
    + geom_vline(xintercept = sytox_cutoff, linetype = "dashed", colour = "grey40")
    + geom_line(linewidth = 0.6)
    + scale_colour_brewer(palette = "Dark2", name = "Control well")
    + labs(
        x = "Hours since first frame (nominal)",
        y = "Segmented cells per well (sum of 4 FOVs)",
        title = "Cell number"
    )
    + base
)
b <- (
    ggplot(d, aes(hours_since_first_frame, log2_fold_change, colour = Metadata_Well))
    + geom_hline(yintercept = 0, colour = "grey60")
    + geom_vline(xintercept = sytox_cutoff, linetype = "dashed", colour = "grey40")
    + geom_line(linewidth = 0.6)
    + scale_colour_brewer(palette = "Dark2", name = "Control well")
    + labs(
        x = "Hours since first frame (nominal)",
        y = "log2 fold change vs own baseline",
        title = "Growth relative to start"
    )
    + base
)
width <- 11; height <- 4; dpi <- 600
options(repr.plot.width = width, repr.plot.height = height, repr.plot.res = dpi)
p <- (a | b) + plot_layout(guides = "collect") + plot_annotation(
    title = "Phototoxicity check: DMSO control wells (n = 4)",
    subtitle = sprintf("dashed = SYTOX 0.1 SD cutoff (%.1f h)", sytox_cutoff)
)
ggsave(file.path(figures_dir, "control_cell_number_over_time.png"), p, width = width, height = height, dpi = dpi)

print(p)

d <- cytotoxicity_control_sytox
m <- d %>% group_by(compartment, hours_since_first_frame) %>% summarise(sytox_z = mean(sytox_z), .groups = "drop")
base <- theme_bw(base_size = 14)
width <- 9; height <- 3.8; dpi <- 600
options(repr.plot.width = width, repr.plot.height = height, repr.plot.res = dpi)
a <- (
    ggplot(d, aes(hours_since_first_frame, sytox_z))
    + geom_line(aes(group = Metadata_Well, colour = Metadata_Well), linewidth = 0.4)
    + geom_line(data = m, colour = "black", linewidth = 1)
    + geom_vline(xintercept = sytox_cutoff, linetype = "dashed", colour = "black")
    + facet_wrap(~compartment, nrow = 1)
    + scale_colour_brewer(palette = "Dark2", name = "Control well")
    + labs(
        x = "Hours since first frame (nominal)",
        y = "SYTOX Green mean intensity (z-score)",
        title = "SYTOX Green in untreated (DMSO) wells",
        subtitle = sprintf("thin = wells (n = 4), black = mean, dashed = SYTOX 0.1 SD cutoff (%.1f h)", sytox_cutoff)
    )
    + base
    + theme(strip.background = element_rect(fill = "grey92"))
)
ggsave(file.path(figures_dir, "control_sytox_over_time.png"), a, width = width, height = height, dpi = dpi)

print(a)
