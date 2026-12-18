suppressPackageStartupMessages({ library(arrow); library(dplyr); library(tidyr); library(ggplot2); library(jsonlite) })
find_root <- function(d = getwd()) {
  while (!file.exists(file.path(d, "pyproject.toml"))) { p <- dirname(d); if (p == d) stop("repo root not found"); d <- p }
  d
}
root_dir <- find_root()
module_dir <- file.path(root_dir, "2.EDA")
figures_dir <- file.path(module_dir, "figures")
dir.create(figures_dir, showWarnings = FALSE, recursive = TRUE)

win_path <- file.path(root_dir, "config/analysis_window.json")
if (!file.exists(win_path)) stop("config/analysis_window.json not found")
win <- fromJSON(win_path)
channels <- c("CL488", "CL640", "NucleoLive", "SYTOXGreen")
compartments <- c("Cells", "Nuclei")
cols <- as.vector(outer(compartments, channels, function(comp, ch) paste0(comp, "_Intensity_MeanIntensity_", ch)))

subpath <- "live_cell_timelapse_pyroptosis_project_data/processed_data/12.aggregate_profiles/plate_2/aggregate_profiles_from_normalized.parquet"
prov_path <- file.path(root_dir, "data/interim/provenance.json")
prov <- if (file.exists(prov_path)) fromJSON(prov_path) else NULL
candidates <- c(
  if (!is.null(prov$source_file)) file.path(dirname(prov$source_file), "aggregate_profiles_from_normalized.parquet"),
  file.path(root_dir, "data/12.aggregate_profiles/plate_2/aggregate_profiles_from_normalized.parquet"),
  file.path(path.expand("~"), "mnt/bandicoot", subpath),
  file.path(path.expand("~"), "bandicoot", subpath),
  file.path("/mnt/bandicoot", subpath),
  Sys.glob(file.path("/media/*/bandicoot", subpath))
)
norm_path <- candidates[file.exists(candidates)][1]
if (is.na(norm_path)) stop("aggregate_profiles_from_normalized.parquet not found")

well_meta <- read_parquet(file.path(root_dir, "data/interim/well_metadata.parquet")) %>%
  select(Metadata_Well, treatment_class, condition) %>%
  distinct() %>%
  filter(treatment_class %in% c("apoptosis", "pyroptosis", "control"))

fov <- read_parquet(
  norm_path,
  col_select = all_of(c("Metadata_Well", "Metadata_Time", cols))
) %>%
  mutate(Metadata_Time = as.integer(Metadata_Time)) %>%
  filter(Metadata_Time >= win$start_timepoint, Metadata_Time <= win$end_timepoint) %>%
  inner_join(well_meta, by = "Metadata_Well")

feature_over_time_wells <- fov %>%
  group_by(Metadata_Well, Metadata_Time, treatment_class, condition) %>%
  summarise(across(all_of(cols), mean), .groups = "drop") %>%
  pivot_longer(cols = all_of(cols), names_to = "feature", values_to = "raw") %>%
  mutate(
    compartment = factor(sub("_Intensity_MeanIntensity_.*", "", feature), levels = compartments),
    channel = factor(sub(".*_Intensity_MeanIntensity_", "", feature), levels = channels)
  ) %>%
  group_by(Metadata_Well, feature) %>%
  mutate(delta = raw - mean(raw[Metadata_Time <= 3])) %>%
  ungroup() %>%
  mutate(hours = (Metadata_Time - 1) * win$minutes_per_timepoint / 60)

feature_over_time_classes <- feature_over_time_wells %>%
  group_by(compartment, channel, treatment_class, Metadata_Time, hours) %>%
  summarise(mean = mean(delta), .groups = "drop")

width <- 14; height <- 6.5; dpi <- 600
options(repr.plot.width = width, repr.plot.height = height, repr.plot.res = dpi)
cols <- c(apoptosis = "#2166AC", pyroptosis = "#B2182B", control = "grey40")
p <- (
    ggplot(feature_over_time_wells, aes(hours, delta, colour = treatment_class))
    + geom_line(aes(group = Metadata_Well), linewidth = 0.2, alpha = 0.35)
    + geom_line(data = feature_over_time_classes, aes(y = mean, group = treatment_class), linewidth = 1)
    + facet_grid(compartment ~ channel, scales = "free_y")
    + scale_colour_manual(values = cols, name = "Cell death mode")
    + labs(
        x = "Hours since first frame (nominal, 10 min/frame)",
        y = "Change from the well's first three frames (normalized units)",
        title = "Cell and nuclei mean intensity over time, by cell death mode",
        subtitle = "thin = wells (apoptosis 12, pyroptosis 12, control 4), thick = class mean"
    )
    + theme_bw(base_size = 14)
    + theme(strip.background = element_rect(fill = "grey92"), legend.position = "bottom")
)
ggsave(file.path(figures_dir, "feature_over_time.png"), p, width = width, height = height, dpi = dpi)

print(p)
