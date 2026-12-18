suppressPackageStartupMessages({ library(ggplot2); library(dplyr); library(tidyr); library(patchwork); library(arrow); library(ComplexHeatmap); library(circlize); library(grid) })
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
plate_layout <- read.csv(file.path(results_dir, "plate_layout.csv"))
positional_effects_by_pc <- read.csv(file.path(results_dir, "positional_effects_by_pc.csv"))
plate_pc_map <- read.csv(file.path(results_dir, "plate_pc_map.csv"))
plate_pc_gradients <- read.csv(file.path(results_dir, "plate_pc_gradients.csv"))
pc_lab <- function(i) sprintf("PC%d (%.1f%% of variance)", i, 100 * pca_scree$explained_variance_ratio[i])

fs_consensus <- read_parquet(file.path(results_dir, "fs_consensus_profiles.parquet"))
fs_clusters <- read.csv(file.path(results_dir, "fs_feature_clusters.csv"))
fs_feats <- fs_clusters$feature
fs_mat <- t(as.matrix(fs_consensus[, fs_feats]))
rownames(fs_mat) <- fs_feats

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
    + theme_bw(base_size = 14)
)
ggsave(file.path(figures_dir, "pca_scree.png"), p, width = width, height = height, dpi = dpi)

print(p)

d <- embedding_plot_data
d$hours <- d$hours_since_first_frame
d$treatment <- factor(d$treatment, c("DMSO", "Nigericin+LPS", "Staurosporine", "Flagellin", "Thapsigargin"))
d <- d %>% arrange(hours)
th <- theme_bw(base_size = 14) + theme(strip.background = element_rect(fill = "grey92"))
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
    + theme_bw(base_size = 14)
    + theme(strip.background = element_rect(fill = "grey92"))
)
ggsave(file.path(figures_dir, "pca_by_time_and_treatment.png"), p, width = width, height = height, dpi = dpi)

print(p)

d <- embedding_plot_data
d$hours <- d$hours_since_first_frame
grad_nig <- colorRampPalette(c("pink", "darkred"))(11)
grad_stauro <- colorRampPalette(c("lightblue", "darkblue"))(6)
grad_flag <- colorRampPalette(c("lightgreen", "darkgreen"))(2)
grad_thap <- colorRampPalette(c("#ebb676", "darkorange"))(2)
cond_pal <- c(
    "DMSO" = "grey",
    "Nigericin+LPS 3 uM" = grad_nig[7], "Nigericin+LPS 5 uM" = grad_nig[10],
    "Staurosporine 0.1 uM" = grad_stauro[3], "Staurosporine 1 uM" = grad_stauro[5],
    "Flagellin 0.1 uM" = grad_flag[1], "Flagellin 1 uM" = grad_flag[2],
    "Thapsigargin 0.1 uM" = grad_thap[1], "Thapsigargin 1 uM" = grad_thap[2]
)
cond_labels <- c(
    "DMSO" = "DMSO",
    "Nigericin+LPS 3 uM" = "Nigericin 3 uM + LPS 1 uM",
    "Nigericin+LPS 5 uM" = "Nigericin 5 uM + LPS 1 uM",
    "Staurosporine 0.1 uM" = "Staurosporine 0.1 uM",
    "Staurosporine 1 uM" = "Staurosporine 1 uM",
    "Flagellin 0.1 uM" = "Flagellin 0.1 uM",
    "Flagellin 1 uM" = "Flagellin 1 uM",
    "Thapsigargin 0.1 uM" = "Thapsigargin 0.1 uM",
    "Thapsigargin 1 uM" = "Thapsigargin 1 uM"
)
cls_pal <- c("control"="grey55","apoptosis"="#2166AC","pyroptosis"="#B2182B")
d$condition <- factor(d$condition, names(cond_pal))
d$treatment_class <- factor(d$treatment_class, names(cls_pal))
th <- theme_bw(base_size = 14) + theme(legend.position = "bottom", legend.title.position = "top")
width <- 18; height <- 7.2; dpi <- 600
options(repr.plot.width = width, repr.plot.height = height, repr.plot.res = dpi)
p_trt <- (
    ggplot(d %>% arrange(condition != "DMSO"), aes(PC1, PC2, colour = condition))
    + geom_point(size = 0.4, alpha = 0.55)
    + scale_colour_manual(values = cond_pal, labels = cond_labels, name = "Treatment & dose", drop = FALSE)
    + guides(colour = guide_legend(override.aes = list(size = 2.5, alpha = 1), ncol = 2))
    + labs(x = pc_lab(1), y = pc_lab(2), title = "By treatment & dose")
    + th
)
p_cls <- (
    ggplot(d %>% arrange(treatment_class != "control"), aes(PC1, PC2, colour = treatment_class))
    + geom_point(size = 0.4, alpha = 0.55)
    + scale_colour_manual(values = cls_pal, name = "Class", drop = FALSE)
    + guides(colour = guide_legend(override.aes = list(size = 2.5, alpha = 1), nrow = 1))
    + labs(x = pc_lab(1), y = pc_lab(2), title = "By cell death mode")
    + th
)
p_time <- (
    ggplot(d %>% arrange(hours), aes(PC1, PC2, colour = hours))
    + geom_point(size = 0.4, alpha = 0.55)
    + scale_colour_viridis_c(name = "Hours", option = "plasma", end = 0.92, guide = guide_colourbar(barwidth = unit(3, "in")))
    + labs(x = pc_lab(1), y = pc_lab(2), title = "By time")
    + th
)
p <- (p_trt | p_cls | p_time)
ggsave(file.path(figures_dir, "pca_overview.png"), p, width = width, height = height, dpi = dpi)

print(p)

width <- 11; height <- 6; dpi <- 600
options(repr.plot.width = width, repr.plot.height = height, repr.plot.res = dpi)
d$treatment <- factor(d$treatment, c("DMSO", "Nigericin+LPS", "Staurosporine", "Flagellin", "Thapsigargin"))
p <- (
    ggplot(d %>% arrange(hours), aes(UMAP1, UMAP2, colour = hours))
    + geom_point(data = d %>% select(-treatment), aes(UMAP1, UMAP2), inherit.aes = FALSE, colour = "grey82", size = 0.25, alpha = 0.35)
    + geom_point(size = 0.35, alpha = 0.65)
    + facet_wrap(~treatment, nrow = 2)
    + tcol
    + labs(
        title = "UMAP on feature-selected profiles, coloured by time",
        subtitle = "grey = all points across plate; coloured = that treatment's wells"
    )
    + theme_bw(base_size = 14)
    + theme(strip.background = element_rect(fill = "grey92"))
)
ggsave(file.path(figures_dir, "umap_by_time_and_treatment.png"), p, width = width, height = height, dpi = dpi)

print(p)

dmso_early <- d %>% filter(treatment == "DMSO", Metadata_Time <= 6)
dmso_t1 <- d %>% filter(treatment == "DMSO", Metadata_Time == 1)
well_pal <- c("#E41A1C", "#377EB8", "#4DAF4A", "#984EA3")
names(well_pal) <- sort(unique(dmso_early$Metadata_Well))
width <- 12; height <- 5.5; dpi <- 600
options(repr.plot.width = width, repr.plot.height = height, repr.plot.res = dpi)
th_dmso <- theme_bw(base_size = 14) + theme(legend.position = "bottom")
p_pca_dmso <- (
    ggplot(d, aes(PC1, PC2))
    + geom_point(colour = "grey82", size = 0.3, alpha = 0.35)
    + geom_point(data = dmso_early, aes(colour = Metadata_Well), size = 2.2, alpha = 0.85)
    + geom_point(data = dmso_t1, aes(colour = Metadata_Well), shape = 17, size = 3.8)
    + scale_colour_manual(values = well_pal, name = "DMSO well")
    + labs(x = pc_lab(1), y = pc_lab(2), title = "PCA: DMSO first 6 frames (0-0.8 h)")
    + th_dmso
)
p_umap_dmso <- (
    ggplot(d, aes(UMAP1, UMAP2))
    + geom_point(colour = "grey82", size = 0.3, alpha = 0.35)
    + geom_point(data = dmso_early, aes(colour = Metadata_Well), size = 2.2, alpha = 0.85)
    + geom_point(data = dmso_t1, aes(colour = Metadata_Well), shape = 17, size = 3.8)
    + scale_colour_manual(values = well_pal, name = "DMSO well")
    + labs(title = "UMAP: DMSO first 6 frames (0-0.8 h)")
    + th_dmso
)
p <- (p_pca_dmso | p_umap_dmso) + plot_layout(guides = "collect") & theme(legend.position = "bottom")
ggsave(file.path(figures_dir, "dmso_first_timepoints_wells.png"), p, width = width, height = height, dpi = dpi)

print(p)

d <- embedding_plot_data
d$hours <- d$hours_since_first_frame
grad_nig <- colorRampPalette(c("pink", "darkred"))(11)
grad_stauro <- colorRampPalette(c("lightblue", "darkblue"))(6)
grad_flag <- colorRampPalette(c("lightgreen", "darkgreen"))(2)
grad_thap <- colorRampPalette(c("#ebb676", "darkorange"))(2)
cond_pal <- c(
    "DMSO" = "grey",
    "Nigericin+LPS 3 uM" = grad_nig[7], "Nigericin+LPS 5 uM" = grad_nig[10],
    "Staurosporine 0.1 uM" = grad_stauro[3], "Staurosporine 1 uM" = grad_stauro[5],
    "Flagellin 0.1 uM" = grad_flag[1], "Flagellin 1 uM" = grad_flag[2],
    "Thapsigargin 0.1 uM" = grad_thap[1], "Thapsigargin 1 uM" = grad_thap[2]
)
cond_labels <- c(
    "DMSO" = "DMSO",
    "Nigericin+LPS 3 uM" = "Nigericin 3 uM + LPS 1 uM",
    "Nigericin+LPS 5 uM" = "Nigericin 5 uM + LPS 1 uM",
    "Staurosporine 0.1 uM" = "Staurosporine 0.1 uM",
    "Staurosporine 1 uM" = "Staurosporine 1 uM",
    "Flagellin 0.1 uM" = "Flagellin 0.1 uM",
    "Flagellin 1 uM" = "Flagellin 1 uM",
    "Thapsigargin 0.1 uM" = "Thapsigargin 0.1 uM",
    "Thapsigargin 1 uM" = "Thapsigargin 1 uM"
)
cls_pal <- c("control"="grey55","apoptosis"="#2166AC","pyroptosis"="#B2182B")
d$condition <- factor(d$condition, names(cond_pal))
d$treatment_class <- factor(d$treatment_class, names(cls_pal))
th <- theme_bw(base_size = 14) + theme(legend.position = "bottom", legend.title.position = "top")
width <- 18; height <- 7.2; dpi <- 600
options(repr.plot.width = width, repr.plot.height = height, repr.plot.res = dpi)
p_trt <- (
    ggplot(d %>% arrange(condition != "DMSO"), aes(UMAP1, UMAP2, colour = condition))
    + geom_point(size = 0.4, alpha = 0.55)
    + scale_colour_manual(values = cond_pal, labels = cond_labels, name = "Treatment & dose", drop = FALSE)
    + guides(colour = guide_legend(override.aes = list(size = 2.5, alpha = 1), ncol = 2))
    + labs(title = "By treatment & dose")
    + th
)
p_cls <- (
    ggplot(d %>% arrange(treatment_class != "control"), aes(UMAP1, UMAP2, colour = treatment_class))
    + geom_point(size = 0.4, alpha = 0.55)
    + scale_colour_manual(values = cls_pal, name = "Class", drop = FALSE)
    + guides(colour = guide_legend(override.aes = list(size = 2.5, alpha = 1), nrow = 1))
    + labs(title = "By cell death mode")
    + th
)
p_time <- (
    ggplot(d %>% arrange(hours), aes(UMAP1, UMAP2, colour = hours))
    + geom_point(size = 0.4, alpha = 0.55)
    + scale_colour_viridis_c(name = "Hours", option = "plasma", end = 0.92, guide = guide_colourbar(barwidth = unit(3, "in")))
    + labs(title = "By time")
    + th
)
p <- (p_trt | p_cls | p_time)
ggsave(file.path(figures_dir, "umap_overview.png"), p, width = width, height = height, dpi = dpi)

print(p)

d <- embedding_plot_data
split_pal <- c("Train (Folds 2-3)" = "#2166AC", "Test (Fold 1)" = "#D6604D")
fold_pal <- c("Fold 1" = "#D6604D", "Fold 2" = "#2166AC", "Fold 3" = "#1B7837")
d$train_test_split <- factor(d$train_test_split, names(split_pal))
d$cv_fold <- factor(d$cv_fold, names(fold_pal))
th <- theme_bw(base_size = 14) + theme(legend.position = "bottom")
width <- 11; height <- 9; dpi <- 600
options(repr.plot.width = width, repr.plot.height = height, repr.plot.res = dpi)
p1 <- (
    ggplot(d, aes(PC1, PC2, colour = train_test_split))
    + geom_point(size = 0.4, alpha = 0.55)
    + scale_colour_manual(values = split_pal, name = "Split")
    + guides(colour = guide_legend(override.aes = list(size = 2.2, alpha = 1)))
    + labs(x = pc_lab(1), y = pc_lab(2), title = "PCA by train/test split")
    + th
)
p2 <- (
    ggplot(d, aes(UMAP1, UMAP2, colour = train_test_split))
    + geom_point(size = 0.4, alpha = 0.55)
    + scale_colour_manual(values = split_pal, name = "Split")
    + guides(colour = guide_legend(override.aes = list(size = 2.2, alpha = 1)))
    + labs(title = "UMAP by train/test split")
    + th
)
p3 <- (
    ggplot(d, aes(PC1, PC2, colour = cv_fold))
    + geom_point(size = 0.4, alpha = 0.55)
    + scale_colour_manual(values = fold_pal, name = "CV fold")
    + guides(colour = guide_legend(override.aes = list(size = 2.2, alpha = 1)))
    + labs(x = pc_lab(1), y = pc_lab(2), title = "PCA by 3-fold CV assignment")
    + th
)
p4 <- (
    ggplot(d, aes(UMAP1, UMAP2, colour = cv_fold))
    + geom_point(size = 0.4, alpha = 0.55)
    + scale_colour_manual(values = fold_pal, name = "CV fold")
    + guides(colour = guide_legend(override.aes = list(size = 2.2, alpha = 1)))
    + labs(title = "UMAP by 3-fold CV assignment")
    + th
)
p <- ((p1 | p2) / (p3 | p4))
ggsave(file.path(figures_dir, "pca_umap_by_split.png"), p, width = width, height = height, dpi = dpi)

print(p)

d <- plate_layout
grad_nig <- colorRampPalette(c("pink", "darkred"))(11)
grad_stauro <- colorRampPalette(c("lightblue", "darkblue"))(6)
grad_flag <- colorRampPalette(c("lightgreen", "darkgreen"))(2)
grad_thap <- colorRampPalette(c("#ebb676", "darkorange"))(2)
cond_pal <- c(
    "DMSO" = "grey",
    "Nigericin+LPS 3 uM" = grad_nig[7], "Nigericin+LPS 5 uM" = grad_nig[10],
    "Staurosporine 0.1 uM" = grad_stauro[3], "Staurosporine 1 uM" = grad_stauro[5],
    "Flagellin 0.1 uM" = grad_flag[1], "Flagellin 1 uM" = grad_flag[2],
    "Thapsigargin 0.1 uM" = grad_thap[1], "Thapsigargin 1 uM" = grad_thap[2]
)
cond_labels <- c(
    "DMSO" = "DMSO",
    "Nigericin+LPS 3 uM" = "Nigericin 3 uM + LPS 1 uM",
    "Nigericin+LPS 5 uM" = "Nigericin 5 uM + LPS 1 uM",
    "Staurosporine 0.1 uM" = "Staurosporine 0.1 uM",
    "Staurosporine 1 uM" = "Staurosporine 1 uM",
    "Flagellin 0.1 uM" = "Flagellin 0.1 uM",
    "Flagellin 1 uM" = "Flagellin 1 uM",
    "Thapsigargin 0.1 uM" = "Thapsigargin 0.1 uM",
    "Thapsigargin 1 uM" = "Thapsigargin 1 uM"
)
d$condition <- factor(d$condition, names(cond_pal))
width <- 6.2; height <- 6.2; dpi <- 600
options(repr.plot.width = width, repr.plot.height = height, repr.plot.res = dpi)
p <- (
    ggplot(d, aes(factor(plate_col), factor(row_letter, rev(sort(unique(row_letter)))), fill = condition))
    + geom_tile(colour = "white", linewidth = 1)
    + geom_text(aes(label = Metadata_Well), size = 3.6)
    + scale_fill_manual(values = cond_pal, labels = cond_labels, name = "Treatment & dose")
    + coord_equal()
    + labs(
        x = "Plate column",
        y = "Plate row",
        title = "Plate layout of the 28 wells",
        subtitle = "All Nigericin+LPS wells are in column 3 and all Staurosporine wells in column 2"
    )
    + theme_bw(base_size = 14)
    + theme(panel.grid = element_blank())
)
ggsave(file.path(figures_dir, "plate_layout.png"), p, width = width, height = height, dpi = dpi)

print(p)

grad_nig <- colorRampPalette(c("pink", "darkred"))(11)
grad_stauro <- colorRampPalette(c("lightblue", "darkblue"))(6)
grad_flag <- colorRampPalette(c("lightgreen", "darkgreen"))(2)
grad_thap <- colorRampPalette(c("#ebb676", "darkorange"))(2)
cond_pal <- c(
    "DMSO" = "grey",
    "Nigericin+LPS 3 uM" = grad_nig[7], "Nigericin+LPS 5 uM" = grad_nig[10],
    "Staurosporine 0.1 uM" = grad_stauro[3], "Staurosporine 1 uM" = grad_stauro[5],
    "Flagellin 0.1 uM" = grad_flag[1], "Flagellin 1 uM" = grad_flag[2],
    "Thapsigargin 0.1 uM" = grad_thap[1], "Thapsigargin 1 uM" = grad_thap[2]
)
cond_labels <- c(
    "DMSO" = "DMSO",
    "Nigericin+LPS 3 uM" = "Nigericin 3 uM + LPS 1 uM",
    "Nigericin+LPS 5 uM" = "Nigericin 5 uM + LPS 1 uM",
    "Staurosporine 0.1 uM" = "Staurosporine 0.1 uM",
    "Staurosporine 1 uM" = "Staurosporine 1 uM",
    "Flagellin 0.1 uM" = "Flagellin 0.1 uM",
    "Flagellin 1 uM" = "Flagellin 1 uM",
    "Thapsigargin 0.1 uM" = "Thapsigargin 0.1 uM",
    "Thapsigargin 1 uM" = "Thapsigargin 1 uM"
)
dl <- plate_layout %>%
    mutate(
        block = "compound",
        condition = factor(condition, names(cond_pal)),
        row_letter = factor(row_letter, rev(sort(unique(row_letter)))),
        fill_hex = unname(cond_pal[as.character(condition)]),
        label_txt = Metadata_Well
    )
width <- 11; height <- 7.5; dpi <- 600
options(repr.plot.width = width, repr.plot.height = height, repr.plot.res = dpi)
plate_row_plot <- function(s, col, ttl) {
    lim <- max(abs(s[[col]]))
    col_fn <- scales::col_numeric(c("#2166AC", "white", "#B2182B"), domain = c(-lim, lim))
    s_num <- s %>%
        mutate(fill_hex = col_fn(.data[[col]]), label_txt = "") %>%
        select(plate_col, row_letter, block, fill_hex, label_txt)
    comb <- bind_rows(dl %>% select(plate_col, row_letter, block, fill_hex, label_txt), s_num) %>%
        mutate(block = factor(block, c("compound", "early", "middle", "late")))
    (
        ggplot(comb, aes(factor(plate_col), row_letter, fill = fill_hex))
        + geom_tile(colour = "white", linewidth = 0.6)
        + geom_text(aes(label = label_txt), size = 3.0)
        + geom_point(data = dl, aes(factor(plate_col), row_letter, colour = condition), inherit.aes = FALSE, alpha = 0)
        + facet_wrap(~block, nrow = 1)
        + scale_fill_identity()
        + scale_colour_manual(values = cond_pal, labels = cond_labels, name = "Treatment & dose", drop = FALSE)
        + guides(colour = guide_legend(override.aes = list(alpha = 1, shape = 15, size = 4)))
        + coord_equal()
        + labs(x = "Plate column", y = "Plate row", title = sprintf("%s (blue = %.1f, white = 0, red = +%.1f)", ttl, -lim, lim))
        + theme_bw(base_size = 13)
        + theme(panel.grid = element_blank(), strip.background = element_rect(fill = "grey92"))
    )
}
for (k in c("PC1", "PC2")) {
    s <- plate_pc_map %>% filter(pc == k) %>%
        mutate(row_letter = factor(row_letter, rev(sort(unique(row_letter)))))
    p_raw <- plate_row_plot(s, "value", paste(k, sprintf("(%.1f%% of variance) - raw well score", 100 * pca_scree$explained_variance_ratio[as.integer(sub("PC", "", k))])))
    p_res <- plate_row_plot(s, "residual", paste(k, "- residual after removing the condition mean")) + theme(legend.position = "none")
    p <- (p_raw / p_res) + plot_annotation(
        title = paste(k, "on the physical plate"),
        subtitle = "facets: compound = plate layout; early/middle/late = well mean over 10 timepoints"
    )
    ggsave(file.path(figures_dir, paste0("plate_map_", tolower(k), ".png")), p, width = width, height = height, dpi = dpi)
    print(p)
}

width <- 16; height <- 9.5; dpi <- 600
options(repr.plot.width = width, repr.plot.height = height, repr.plot.res = dpi)

trt_cols <- c(
    "DMSO" = "#7F7F7F", "Nigericin+LPS" = "#B2182B", "Flagellin" = "#1B7837",
    "Staurosporine" = "#2166AC", "Thapsigargin" = "#D95F02"
)
comp_cols <- c("Cells" = "#377EB8", "Cytoplasm" = "#4DAF4A", "Nuclei" = "#984EA3")
cat_levels <- sort(unique(fs_clusters$category))
cat_cols <- setNames(RColorBrewer::brewer.pal(max(3, length(cat_levels)), "Set2")[seq_along(cat_levels)], cat_levels)
chan_cols <- c(
    "CL488" = "#4DAF4A", "CL640" = "#E41A1C", "NucleoLive" = "#377EB8",
    "SYTOXGreen" = "#FF7F00", "none" = "grey80"
)

top_ha <- HeatmapAnnotation(
    Treatment = fs_consensus$treatment,
    Hours = fs_consensus$hours,
    col = list(
        Treatment = trt_cols,
        Hours = colorRamp2(c(0, 12.5, 25), c("#0D0887", "#CC4778", "#F0F921"))
    ),
    annotation_name_side = "left",
    annotation_name_gp = gpar(fontsize = 13, fontface = "bold"),
    annotation_legend_param = list(
        Treatment = list(title_gp = gpar(fontsize = 13, fontface = "bold"), labels_gp = gpar(fontsize = 12)),
        Hours = list(title_gp = gpar(fontsize = 13, fontface = "bold"), labels_gp = gpar(fontsize = 12))
    )
)

row_ha <- rowAnnotation(
    Compartment = fs_clusters$compartment,
    Category = fs_clusters$category,
    Channel = fs_clusters$channel,
    col = list(Compartment = comp_cols, Category = cat_cols, Channel = chan_cols),
    annotation_name_gp = gpar(fontsize = 13, fontface = "bold"),
    annotation_name_rot = 90,
    annotation_legend_param = list(
        Compartment = list(title_gp = gpar(fontsize = 13, fontface = "bold"), labels_gp = gpar(fontsize = 12)),
        Category = list(title_gp = gpar(fontsize = 13, fontface = "bold"), labels_gp = gpar(fontsize = 12)),
        Channel = list(title_gp = gpar(fontsize = 13, fontface = "bold"), labels_gp = gpar(fontsize = 12))
    )
)

cluster_levels <- fs_clusters %>% count(leiden_cluster, sort = TRUE) %>% pull(leiden_cluster)
col_fun <- colorRamp2(c(-3, 0, 3), c("#2166AC", "white", "#B2182B"))

ht <- Heatmap(
    fs_mat,
    name = "Consensus\nvalue",
    col = col_fun,
    top_annotation = top_ha,
    left_annotation = row_ha,
    column_split = factor(fs_consensus$treatment, names(trt_cols)),
    row_split = factor(fs_clusters$leiden_cluster, cluster_levels),
    cluster_columns = FALSE,
    cluster_rows = TRUE,
    cluster_row_slices = FALSE,
    show_row_dend = FALSE,
    show_row_names = FALSE,
    show_column_names = FALSE,
    use_raster = TRUE,
    raster_quality = 5,
    column_title_gp = gpar(fontsize = 14, fontface = "bold"),
    row_title_gp = gpar(fontsize = 13, fontface = "bold"),
    row_title_rot = 0,
    heatmap_legend_param = list(
        title_gp = gpar(fontsize = 13, fontface = "bold"),
        labels_gp = gpar(fontsize = 12)
    )
)

png(file.path(figures_dir, "fs_profile_heatmap.png"), width = width, height = height, units = "in", res = dpi)
draw(ht, merge_legend = TRUE, padding = unit(c(4, 8, 12, 4), "mm"), column_title = "Consensus feature-selected profiles over time (Leiden clustered)", column_title_gp = gpar(fontsize = 16, fontface = "bold"))
dev.off()
draw(ht, merge_legend = TRUE, padding = unit(c(4, 8, 12, 4), "mm"), column_title = "Consensus feature-selected profiles over time (Leiden clustered)", column_title_gp = gpar(fontsize = 16, fontface = "bold"))
