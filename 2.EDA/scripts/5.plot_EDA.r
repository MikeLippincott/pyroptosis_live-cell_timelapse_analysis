suppressPackageStartupMessages({ library(ggplot2); library(dplyr); library(patchwork) })
find_root <- function(d = getwd()) {
  while (!file.exists(file.path(d, "pyproject.toml"))) { p <- dirname(d); if (p == d) stop("repo root not found"); d <- p }
  d
}
root_dir <- find_root()
module_dir <- file.path(root_dir, "2.EDA")
results_dir <- file.path(module_dir, "results")
figures_dir <- file.path(module_dir, "figures")

pca_scree <- read.csv(file.path(results_dir, "pca_scree.csv"))
embedding_plot_data <- read.csv(file.path(results_dir, "embedding_plot_data.csv"))
map_plot_data <- read.csv(file.path(results_dir, "map_plot_data.csv"))
map_hci_minus_sytox <- read.csv(file.path(results_dir, "map_hci_minus_sytox.csv"))
plate_layout <- read.csv(file.path(results_dir, "plate_layout.csv"))
positional_effects_by_pc <- read.csv(file.path(results_dir, "positional_effects_by_pc.csv"))
plate_pc_map <- read.csv(file.path(results_dir, "plate_pc_map.csv"))
plate_pc_gradients <- read.csv(file.path(results_dir, "plate_pc_gradients.csv"))

d <- pca_scree %>% filter(pc <= 50)
k <- max(d$explained_variance_ratio)
p <- ggplot(d, aes(pc)) +
  geom_col(aes(y = explained_variance_ratio), fill = "grey55") +
  geom_line(aes(y = cumulative * k), colour = "#B2182B") + geom_point(aes(y = cumulative * k), colour = "#B2182B", size = 0.9) +
  scale_y_continuous(name = "Variance explained per PC", labels = scales::percent,
                     sec.axis = sec_axis(~ . / k, name = "Cumulative variance", labels = scales::percent)) +
  labs(x = "Principal component", title = "Scree: first 50 of 100 PCs saved", subtitle = "bars = per PC, red line = cumulative") +
  theme_bw(base_size = 11)
ggsave(file.path(figures_dir, "pca_scree.png"), p, width = 6.5, height = 3.8, dpi = 200)
print(p)

d <- embedding_plot_data
d$treatment <- factor(d$treatment, names(c("DMSO"="grey50","Nigericin+LPS"="#D6604D","Staurosporin"="#2166AC","Flagellin"="#F4A582",
  "Thapsigargin"="#762A83","UM5856"="#1B7837","UM5856+MCC950"="#A6DBA0")))
d <- d %>% arrange(treatment != "DMSO")
lab <- scale_colour_manual(values = c("DMSO"="grey50","Nigericin+LPS"="#D6604D","Staurosporin"="#2166AC","Flagellin"="#F4A582",
  "Thapsigargin"="#762A83","UM5856"="#1B7837","UM5856+MCC950"="#A6DBA0"), name = "Treatment", drop = FALSE)
th <- theme_bw(base_size = 10) + theme(strip.background = element_rect(fill = "grey92"))
a <- ggplot(d, aes(PC1, PC2, colour = treatment)) + geom_point(size = 0.35, alpha = 0.5) + facet_wrap(~time_third, nrow = 1) + lab +
  guides(colour = guide_legend(override.aes = list(size = 2, alpha = 1))) + labs(title = "PCA (PC1 vs PC2)") + th
b <- ggplot(d, aes(UMAP1, UMAP2, colour = treatment)) + geom_point(size = 0.35, alpha = 0.5) + facet_wrap(~time_third, nrow = 1) + lab +
  labs(title = "UMAP (50 PCs)") + th
p <- (a / b) + plot_layout(guides = "collect") +
  plot_annotation(title = "Well-level profiles, one point per well x timepoint", subtitle = "columns = thirds of the acquisition (nominal hours since first frame)")
ggsave(file.path(figures_dir, "pca_umap_by_treatment.png"), p, width = 11, height = 7, dpi = 200)
print(p)

m <- map_plot_data
lv <- c(all = "All features", hci_all = "HCI (no SYTOX)", sytox = "SYTOX Green", hci_shape = "Shape only")
m$set <- factor(lv[m$feature_set], lv)
trt <- m %>% filter(treatment != "DMSO") %>% group_by(set, hours_since_first_frame) %>% summarise(v = mean(mean_average_precision), .groups = "drop")
ctl <- m %>% filter(treatment == "DMSO") %>% select(set, hours_since_first_frame, v = mean_average_precision)
cols <- c("All features" = "black", "HCI (no SYTOX)" = "#2166AC", "SYTOX Green" = "#B2182B", "Shape only" = "grey60")
th <- theme_bw(base_size = 11)
a <- ggplot(trt, aes(hours_since_first_frame, v, colour = set)) + geom_line(linewidth = 0.8) +
  geom_line(data = ctl, linetype = "dotted", linewidth = 0.6) + scale_colour_manual(values = cols, name = NULL) +
  labs(x = NULL, y = "mAP", title = "Treatment reproducibility over time", subtitle = "solid = mean of 12 treated conditions, dotted = DMSO (4 wells)") + th
w <- map_hci_minus_sytox
s <- w %>% group_by(hours_since_first_frame) %>% summarise(mu = mean(hci_minus_sytox), se = sd(hci_minus_sytox) / sqrt(n()), .groups = "drop")
b <- ggplot() + geom_hline(yintercept = 0) +
  geom_line(data = w, aes(hours_since_first_frame, hci_minus_sytox, group = condition), colour = "grey75", linewidth = 0.25) +
  geom_ribbon(data = s, aes(hours_since_first_frame, ymin = mu - se, ymax = mu + se), fill = "#2166AC", alpha = 0.3) +
  geom_line(data = s, aes(hours_since_first_frame, mu), colour = "#2166AC", linewidth = 0.9) +
  labs(x = "Hours since first frame (nominal)", y = "mAP(HCI) - mAP(SYTOX)", title = "HCI advantage (above 0 = HCI more reproducible)") + th
p <- a / b + plot_layout(heights = c(1.1, 1))
ggsave(file.path(figures_dir, "map_over_time.png"), p, width = 9, height = 7.5, dpi = 200)
print(p)

d <- plate_layout
pal <- c("DMSO"="grey50","Nigericin+LPS"="#D6604D","Staurosporin"="#2166AC","Flagellin"="#F4A582","Thapsigargin"="#762A83","UM5856"="#1B7837","UM5856+MCC950"="#A6DBA0")
d$treatment <- factor(d$treatment, names(pal))
p <- ggplot(d, aes(factor(plate_col), factor(row_letter, rev(sort(unique(row_letter)))), fill = treatment)) +
  geom_tile(colour = "white", linewidth = 1) + geom_text(aes(label = Metadata_Well), size = 2.6) +
  scale_fill_manual(values = pal, name = "Treatment") + coord_equal() +
  labs(x = "Plate column", y = "Plate row", title = "Plate layout of the 40 wells",
       subtitle = "All Nigericin+LPS wells are in column 3 and all Staurosporin wells in column 2") +
  theme_bw(base_size = 11) + theme(panel.grid = element_blank())
ggsave(file.path(figures_dir, "plate_layout.png"), p, width = 6.2, height = 6.2, dpi = 200)
print(p)

d <- positional_effects_by_pc
d$pc <- factor(d$pc, paste0("PC", 1:10)); d$block <- factor(d$block, c("early", "middle", "late"))
d$sig <- ifelse(d$q_position_given_condition < 0.05, "*", "")
a <- ggplot(d, aes(pc, block, fill = delta_r2_position)) + geom_tile(colour = "white") + geom_text(aes(label = sig), size = 5) +
  scale_fill_gradient(low = "white", high = "#B2182B", name = expression(Delta*R^2)) +
  labs(x = NULL, y = "Time block", title = "Variance explained by plate row + column, beyond treatment", subtitle = "* = BH q < 0.05 across all tests") +
  theme_bw(base_size = 11) + theme(panel.grid = element_blank())
ggsave(file.path(figures_dir, "positional_effects_by_pc.png"), a, width = 8, height = 3, dpi = 200)
print(a)

for (k in c("PC1", "PC2", "PC3", "PC4")) {
  s <- plate_pc_map %>% filter(pc == k) %>%
    mutate(block = factor(block, c("early", "middle", "late")), row_letter = factor(row_letter, rev(sort(unique(row_letter)))))
  tile <- function(col, name, ttl) {
    lim <- max(abs(s[[col]]))
    ggplot(s, aes(factor(plate_col), row_letter, fill = .data[[col]])) + geom_tile(colour = "white", linewidth = 0.6) + facet_wrap(~block, nrow = 1) +
      scale_fill_gradient2(low = "#2166AC", mid = "white", high = "#B2182B", limits = c(-lim, lim), name = name) + coord_equal() +
      labs(x = "Plate column", y = "Plate row", title = ttl) + theme_bw(base_size = 9) +
      theme(panel.grid = element_blank(), strip.background = element_rect(fill = "grey92"))
  }
  p <- tile("value", k, paste(k, "- raw well score")) / tile("residual", paste(k, "resid."), paste(k, "- residual after removing the condition mean")) +
    plot_annotation(title = paste(k, "on the physical plate"), subtitle = "well mean over 10 timepoints; each panel has its own colour scale")
  ggsave(file.path(figures_dir, paste0("plate_map_", tolower(k), ".png")), p, width = 8, height = 11, dpi = 200)
  print(p)
}

g <- plate_pc_gradients
g$block <- factor(g$block, c("early", "middle", "late"))
p <- ggplot(g, aes(pc, rho_residual, colour = axis, shape = q_residual < 0.05)) + geom_hline(yintercept = 0, linetype = 3) +
  geom_point(size = 2.5, position = position_dodge(width = 0.4)) + facet_wrap(~block) +
  scale_shape_manual(values = c(`FALSE` = 1, `TRUE` = 16), name = "BH q < 0.05") +
  scale_colour_manual(values = c(plate_row = "#1B7837", plate_col = "#762A83"), labels = c("column", "row"), name = "gradient along") +
  labs(x = NULL, y = "Spearman rho of residual vs plate position", title = "Gradients across the plate after removing treatment",
       subtitle = "n = 40 wells; column gradient is estimable only from conditions split across columns") + theme_bw(base_size = 10)
ggsave(file.path(figures_dir, "plate_pc_gradients.png"), p, width = 9, height = 3.8, dpi = 200)
print(p)
