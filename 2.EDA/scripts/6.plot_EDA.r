suppressPackageStartupMessages({ library(ggplot2); library(dplyr); library(patchwork) })
find_root <- function(d = getwd()) {
  while (!file.exists(file.path(d, "pyproject.toml"))) { p <- dirname(d); if (p == d) stop("repo root not found"); d <- p }
  d
}
root_dir <- find_root()
module_dir <- file.path(root_dir, "2.EDA")
results_dir <- file.path(module_dir, "results")
figures_dir <- file.path(module_dir, "figures")
dir.create(figures_dir, showWarnings = FALSE, recursive = TRUE)

pca_scree <- read.csv(file.path(results_dir, "pca_scree.csv"))
embedding_plot_data <- read.csv(file.path(results_dir, "embedding_plot_data.csv"))
map_plot_data <- read.csv(file.path(results_dir, "map_plot_data.csv"))
map_hci_minus_sytox <- read.csv(file.path(results_dir, "map_hci_minus_sytox.csv"))
plate_layout <- read.csv(file.path(results_dir, "plate_layout.csv"))
positional_effects_by_pc <- read.csv(file.path(results_dir, "positional_effects_by_pc.csv"))
plate_pc_map <- read.csv(file.path(results_dir, "plate_pc_map.csv"))
plate_pc_gradients <- read.csv(file.path(results_dir, "plate_pc_gradients.csv"))
pc_lab <- function(i) sprintf("PC%d (%.1f%% of variance)", i, 100 * pca_scree$explained_variance_ratio[i])

d <- pca_scree %>% filter(pc <= 50)
k <- max(d$explained_variance_ratio)
width <- 6.5; height <- 3.8; dpi <- 600
options(repr.plot.width = width, repr.plot.height = height, repr.plot.res = dpi)
p <- (
    ggplot(d, aes(pc))
    + geom_col(aes(y = explained_variance_ratio), fill = "grey55")
    + geom_line(aes(y = cumulative * k), colour = "#B2182B")
    + geom_point(aes(y = cumulative * k), colour = "#B2182B", size = 0.9)
    + scale_y_continuous(name = "Variance explained per PC", labels = scales::percent, sec.axis = sec_axis(~ . / k, name = "Cumulative variance", labels = scales::percent))
    + labs(
        x = "Principal component",
        title = "Scree: first 50 of 100 PCs saved",
        subtitle = "bars = per PC, red line = cumulative"
    )
    + theme_bw(base_size = 11)
)
ggsave(file.path(figures_dir, "pca_scree.png"), p, width = width, height = height, dpi = dpi)

print(p)

d <- embedding_plot_data
d$hours <- d$hours_since_first_frame
d$treatment <- factor(d$treatment, c("DMSO", "Nigericin+LPS", "Staurosporine", "Flagellin", "Thapsigargin", "UM5856", "UM5856+MCC950"))
d <- d %>% arrange(hours)
th <- theme_bw(base_size = 10) + theme(strip.background = element_rect(fill = "grey92"))
tcol <- scale_colour_viridis_c(name = "Hours since\nfirst frame", option = "plasma", end = 0.92)
width <- 11; height <- 6; dpi <- 600
options(repr.plot.width = width, repr.plot.height = height, repr.plot.res = dpi)
p <- (
    ggplot(d, aes(PC1, PC2, colour = hours))
    + geom_point(size = 0.35, alpha = 0.6)
    + facet_wrap(~treatment, nrow = 2)
    + tcol
    + labs(
        x = pc_lab(1), y = pc_lab(2),
        title = "PCA (PC1 vs PC2) coloured by time, one panel per treatment",
        subtitle = "one point per well x timepoint; each panel shows only that treatment's wells"
    )
    + th
)
ggsave(file.path(figures_dir, "pca_by_time_and_treatment.png"), p, width = width, height = height, dpi = dpi)

print(p)

width <- 11; height <- 6; dpi <- 600
options(repr.plot.width = width, repr.plot.height = height, repr.plot.res = dpi)
p <- (
    ggplot(d, aes(UMAP1, UMAP2, colour = hours))
    + geom_point(size = 0.35, alpha = 0.6)
    + facet_wrap(~treatment, nrow = 2)
    + tcol
    + labs(
        title = "UMAP fitted on all standardized features, coloured by time, one panel per treatment",
        subtitle = "one point per well x timepoint; each panel shows only that treatment's wells"
    )
    + th
)
ggsave(file.path(figures_dir, "umap_by_time_and_treatment.png"), p, width = width, height = height, dpi = dpi)

print(p)

d <- embedding_plot_data
d$hours <- d$hours_since_first_frame
trt_pal <- c("DMSO"="grey55","Nigericin+LPS"="#D6604D","Staurosporine"="#2166AC","Flagellin"="#F4A582",
             "Thapsigargin"="#762A83","UM5856"="#1B7837","UM5856+MCC950"="#A6DBA0")
cls_pal <- c("control"="grey55","apoptosis"="#2166AC","pyroptosis"="#B2182B","unassigned"="#762A83")
d$treatment <- factor(d$treatment, names(trt_pal))
d$treatment_class <- factor(d$treatment_class, names(cls_pal))
th <- theme_bw(base_size = 10) + theme(legend.position = "bottom")
width <- 15; height <- 5.2; dpi <- 600
options(repr.plot.width = width, repr.plot.height = height, repr.plot.res = dpi)
p_trt <- (
    ggplot(d %>% arrange(treatment != "DMSO"), aes(UMAP1, UMAP2, colour = treatment))
    + geom_point(size = 0.4, alpha = 0.55)
    + scale_colour_manual(values = trt_pal, name = "Treatment", drop = FALSE)
    + guides(colour = guide_legend(override.aes = list(size = 2.2, alpha = 1), nrow = 3))
    + labs(title = "By treatment")
    + th
)
p_cls <- (
    ggplot(d %>% arrange(treatment_class != "control"), aes(UMAP1, UMAP2, colour = treatment_class))
    + geom_point(size = 0.4, alpha = 0.55)
    + scale_colour_manual(values = cls_pal, name = "Class", drop = FALSE)
    + guides(colour = guide_legend(override.aes = list(size = 2.2, alpha = 1), nrow = 2))
    + labs(title = "By cell death mode")
    + th
)
p_time <- (
    ggplot(d %>% arrange(hours), aes(UMAP1, UMAP2, colour = hours))
    + geom_point(size = 0.4, alpha = 0.55)
    + scale_colour_viridis_c(name = "Hours", option = "plasma", end = 0.92)
    + labs(title = "By time")
    + th
)
p <- (p_trt | p_cls | p_time) + plot_annotation(
    title = "UMAP of all well x timepoint profiles (all normalized features)",
    subtitle = "all points shown together, coloured by treatment, assigned class, and elapsed hours"
)
ggsave(file.path(figures_dir, "umap_overview.png"), p, width = width, height = height, dpi = dpi)

print(p)

m <- map_plot_data
lv <- c(all = "All features", hci_all = "HCI (no SYTOX)", sytox = "SYTOX Green", hci_shape = "Shape only")
m$set <- factor(lv[m$feature_set], lv)
trt <- m %>% filter(treatment != "DMSO") %>% group_by(set, hours_since_first_frame) %>% summarise(v = mean(mean_average_precision), .groups = "drop")
ctl <- m %>% filter(treatment == "DMSO") %>% select(set, hours_since_first_frame, v = mean_average_precision)
cols <- c("All features" = "black", "HCI (no SYTOX)" = "#2166AC", "SYTOX Green" = "#B2182B", "Shape only" = "grey60")
th <- theme_bw(base_size = 11)
a <- (
    ggplot(trt, aes(hours_since_first_frame, v, colour = set))
    + geom_line(linewidth = 0.8)
    + geom_line(data = ctl, linetype = "dotted", linewidth = 0.6)
    + scale_colour_manual(values = cols, name = NULL)
    + labs(
        x = NULL,
        y = "mAP",
        title = "Treatment reproducibility over time",
        subtitle = "solid = mean of 12 treated conditions, dotted = DMSO (4 wells)"
    )
    + th
)
w <- map_hci_minus_sytox
s <- w %>% group_by(hours_since_first_frame) %>% summarise(mu = mean(hci_minus_sytox), se = sd(hci_minus_sytox) / sqrt(n()), .groups = "drop")
b <- (
    ggplot()
    + geom_hline(yintercept = 0)
    + geom_line(data = w, aes(hours_since_first_frame, hci_minus_sytox, group = condition), colour = "grey75", linewidth = 0.25)
    + geom_ribbon(data = s, aes(hours_since_first_frame, ymin = mu - se, ymax = mu + se), fill = "#2166AC", alpha = 0.3)
    + geom_line(data = s, aes(hours_since_first_frame, mu), colour = "#2166AC", linewidth = 0.9)
    + labs(
        x = "Hours since first frame (nominal)",
        y = "mAP(HCI) - mAP(SYTOX)",
        title = "HCI advantage (above 0 = HCI more reproducible)"
    )
    + th
)
width <- 9; height <- 7.5; dpi <- 600
options(repr.plot.width = width, repr.plot.height = height, repr.plot.res = dpi)
p <- a / b + plot_layout(heights = c(1.1, 1))
ggsave(file.path(figures_dir, "map_over_time.png"), p, width = width, height = height, dpi = dpi)

print(p)

d <- plate_layout
pal <- c("DMSO"="grey50","Nigericin+LPS"="#D6604D","Staurosporine"="#2166AC","Flagellin"="#F4A582","Thapsigargin"="#762A83","UM5856"="#1B7837","UM5856+MCC950"="#A6DBA0")
d$treatment <- factor(d$treatment, names(pal))
width <- 6.2; height <- 6.2; dpi <- 600
options(repr.plot.width = width, repr.plot.height = height, repr.plot.res = dpi)
p <- (
    ggplot(d, aes(factor(plate_col), factor(row_letter, rev(sort(unique(row_letter)))), fill = treatment))
    + geom_tile(colour = "white", linewidth = 1)
    + geom_text(aes(label = Metadata_Well), size = 2.6)
    + scale_fill_manual(values = pal, name = "Treatment")
    + coord_equal()
    + labs(
        x = "Plate column",
        y = "Plate row",
        title = "Plate layout of the 40 wells",
        subtitle = "All Nigericin+LPS wells are in column 3 and all Staurosporine wells in column 2"
    )
    + theme_bw(base_size = 11)
    + theme(panel.grid = element_blank())
)
ggsave(file.path(figures_dir, "plate_layout.png"), p, width = width, height = height, dpi = dpi)

print(p)

pal <- c("DMSO"="grey50","Nigericin+LPS"="#D6604D","Staurosporine"="#2166AC","Flagellin"="#F4A582",
         "Thapsigargin"="#762A83","UM5856"="#1B7837","UM5856+MCC950"="#A6DBA0")
dl <- plate_layout
dl$treatment <- factor(dl$treatment, names(pal))
dl$row_letter <- factor(dl$row_letter, rev(sort(unique(dl$row_letter))))
p_layout <- (
    ggplot(dl, aes(factor(plate_col), row_letter, fill = treatment))
    + geom_tile(colour = "white", linewidth = 0.6)
    + geom_text(aes(label = Metadata_Well), size = 2.2)
    + scale_fill_manual(values = pal, name = "Treatment")
    + coord_equal()
    + labs(x = "Plate column", y = "Plate row", title = "Physical plate treatment layout")
    + theme_bw(base_size = 9)
    + theme(panel.grid = element_blank())
)
width <- 8; height <- 13; dpi <- 600
options(repr.plot.width = width, repr.plot.height = height, repr.plot.res = dpi)
plate_tile <- function(s, col, name, ttl) {
    lim <- max(abs(s[[col]]))
    (
        ggplot(s, aes(factor(plate_col), row_letter, fill = .data[[col]]))
        + geom_tile(colour = "white", linewidth = 0.6)
        + facet_wrap(~block, nrow = 1)
        + scale_fill_gradient2(low = "#2166AC", mid = "white", high = "#B2182B", limits = c(-lim, lim), name = name)
        + coord_equal()
        + labs(x = "Plate column", y = "Plate row", title = ttl)
        + theme_bw(base_size = 9)
        + theme(panel.grid = element_blank(), strip.background = element_rect(fill = "grey92"))
    )
}
for (k in c("PC1", "PC2")) {
    s <- plate_pc_map %>% filter(pc == k) %>%
        mutate(block = factor(block, c("early", "middle", "late")), row_letter = factor(row_letter, rev(sort(unique(row_letter)))))
    p <- (
        p_layout
        / plate_tile(s, "value", k, paste(k, sprintf("(%.1f%% of variance)", 100 * pca_scree$explained_variance_ratio[as.integer(sub("PC", "", k))]), "- raw well score"))
        / plate_tile(s, "residual", paste(k, "resid."), paste(k, "- residual after removing the condition mean"))
        + plot_layout(heights = c(0.9, 1, 1))
        + plot_annotation(title = paste(k, "on the physical plate"), subtitle = "top = plate layout; middle/bottom = well mean over 10 timepoints (each panel has its own colour scale)")
    )
    ggsave(file.path(figures_dir, paste0("plate_map_", tolower(k), ".png")), p, width = width, height = height, dpi = dpi)
    print(p)
}

g <- plate_pc_gradients
g$block <- factor(g$block, c("early", "middle", "late"))
width <- 9; height <- 3.8; dpi <- 600
options(repr.plot.width = width, repr.plot.height = height, repr.plot.res = dpi)
p <- (
    ggplot(g, aes(pc, rho_residual, colour = axis, shape = q_residual < 0.05))
    + geom_hline(yintercept = 0, linetype = 3)
    + geom_point(size = 2.5, position = position_dodge(width = 0.4))
    + facet_wrap(~block)
    + scale_shape_manual(values = c(`FALSE` = 1, `TRUE` = 16), name = "BH q < 0.05")
    + scale_colour_manual(values = c(plate_row = "#1B7837", plate_col = "#762A83"), labels = c(plate_row = "row", plate_col = "column"), name = "gradient along")
    + labs(
        x = NULL,
        y = "Spearman rho of residual vs plate position",
        title = "Gradients across the plate after removing treatment",
        subtitle = "n = 40 wells; column gradient is estimable only from conditions split across columns"
    )
    + theme_bw(base_size = 10)
)
ggsave(file.path(figures_dir, "plate_pc_gradients.png"), p, width = width, height = height, dpi = dpi)

print(p)
