########################################################################
# FULL PIPELINE: heatmap, morphotype, PCA, injury score
# Run on the re-measured sheet from tools/batch_from_masks.py
#
# PART 1  Sham-referenced morphology heatmap
# PART 2  Rule-based morphotype classifier + stacked bars
# PART 3  PCA: scree, loadings, score plots. Features with
#         |Spearman r| > 0.98 are dropped, the rest are
#         Yeo-Johnson transformed, then z-scored
# PART 4  Morphological injury score, Vehicle vs NL-1
# PART 5  Cell-level score distributions
# PART 6  Sensitivity grid
# PART 7  Permutation null
# PART 8  Consolidated evidence table
#
# Figures carry no titles or subtitles. The only in-panel text is
# significance asterisks. Injury score figures are boxplots with a
# bracket over each significant Vehicle vs NL-1 comparison.
#
# Inference is ANOVA only. Hedges' g is descriptive, no resampling.
#
# WHAT DIFFERS FROM THE ORIGINAL, AND WHY
#
#   * Reads one CSV, written by tools/batch_from_masks.py. Nothing is
#     saved; the normalising happens in memory.
#   * That script writes BARE column names, the way MMPS names them.
#     The drop list and the metric grouping below key off sholl_ and
#     skel_ prefixes, so those go back on at load.
#   * The Sholl pass reports soma_area_um2 as well, which is the same
#     measurement as soma_area. Two copies of one feature carry twice
#     the weight in a PCA, so one goes.
#   * regions and injury_days are taken from the data. The original
#     hard-codes two regions and INTERSECTS their metric lists, so with
#     one region present the heatmap empties rather than failing.
#   * The spread block is dropped if present. None of it measures a
#     cell's SHAPE, and spread_group_id is a label: a PCA loading on it
#     would mean nothing.
#   * readxl is gone. The input is a CSV.
#
# Everything from PART 1 down is the analysis as written.
########################################################################

library(dplyr)
library(tidyr)
library(stringr)
library(ggplot2)
if (!require("ggh4x", quietly = TRUE)) install.packages("ggh4x")
library(ggh4x)
if (!require("emmeans", quietly = TRUE)) install.packages("emmeans")
library(emmeans)

# =====================================================================
# CONFIG
# =====================================================================

csv_path <- "~/Desktop/AllCells.csv"

soma_group_keep <- NULL        # the re-measured sheet has no soma_group
fill_limits <- c(-1.5, 1.5)

phenotype_colors <- c("Ramified" = "#64B5F6", "Reactive" = "#FFB74D",
                      "Amoeboid" = "#AB47BC", "Rod" = "#81C784")
group_colors <- c("Sham" = "#A6A6A6", "Vehicle" = "#C4714A", "NL-1" = "#3D7FA6")
two_group_colors <- c("Vehicle" = "#C4714A", "NL-1" = "#3D7FA6")

recode_group <- function(x) {
  x <- trimws(as.character(x))
  dplyr::case_when(
    grepl("^(v|veh|vehicle)$", x, ignore.case = TRUE) ~ "Vehicle",
    grepl("^(s|sh|sham)$", x, ignore.case = TRUE) ~ "Sham",
    grepl("^nl.?1$", x, ignore.case = TRUE) ~ "NL-1",
    TRUE ~ x)
}

# Kept in case a sheet ever arrives with the Fiji headers on it. The
# re-measured one does not, so these simply match nothing.
sholl_rename_map <- c(
  "sholl_Critical Value" = "sholl_critical_value",
  "sholl_Enclosing Radius" = "sholl_enclosing_radius",
  "sholl_Maximum Number of Intersections" = "sholl_max_intersections",
  "sholl_Skewness (sampled)" = "sholl_skewness_sampled",
  "sholl_Regression Intercept (Semi-log)[P10-P90]" = "sholl_regression_intercept_semi_log_p10_p90",
  "sholl_Regression Coefficient (semi-log)" = "sholl_regression_coeff_semi_log",
  "sholl_Regression Intercept (semi-log)" = "sholl_regression_intercept_semi_log",
  "sholl_Intersecting Radii" = "sholl_intersecting_radii",
  "sholl_Centroid Radius" = "sholl_centroid_radius",
  "sholl_Regression Coefficient (Log-log)[P10-P90]" = "sholl_regression_coeff_log_log_p10_p90",
  "sholl_Max Intersection Radius" = "sholl_max_intersection_radius",
  "sholl_Primary Branches" = "sholl_primary_branches",
  "sholl_Median of Intersections" = "sholl_median_of_intersections",
  "sholl_Regression Coefficient (semi-log)[P10-P90]" = "sholl_regression_coeff_semi_log_p10_p90",
  "sholl_Regression Intercept (Log-log)" = "sholl_regression_intercept_log_log",
  "sholl_Ramification Index (sampled)" = "sholl_ramification_index_sampled",
  "sholl_Regression Intercept (Log-log)[P10-P90]" = "sholl_regression_intercept_log_log_p10_p90",
  "sholl_Regression Coefficient (Log-log)" = "sholl_regression_coeff_log_log",
  "sholl_Sum of Intersections" = "sholl_sum_of_intersections",
  "sholl_Centroid Value" = "sholl_centroid_value",
  "sholl_Critical Radius" = "sholl_critical_radius",
  "sholl_Mean of Intersections" = "sholl_mean_of_intersections",
  "sholl_Kurtosis (sampled)" = "sholl_kurtosis_sampled")

rename_map <- sholl_rename_map

drop_cols <- c("hull_perimeter_px", "hull_area_px", "fractal_foreground_pixels",
               "skel_mask_aspect_ratio", "skel_mask_circularity", "skel_mask_perimeter_um",
               "skel_mask_roundness", "polarity_index", "principal_angle", "hull_max_span_px",
               "skel_mask_solidity", "sholl_Centroid Y (px)", "sholl_Centroid X (px)",
               "sholl_Start Radius (um)", "sholl_mean_value", "sholl_polynomial_degree",
               "sholl_kurtosis_fit", "sholl_ramification_index_fit", "sholl_Mean Value",
               "sholl_Polynomial Degree", "sholl_Kurtosis (fit)", "sholl_Ramification Index (fit)")

coloc_drop_cols <- c("ch1_coloc_percent", "ch1_mean_intensity", "ch2_coloc_percent",
                     "ch2_mean_intensity", "n_ch1_signal", "n_ch2_signal", "n_coloc_pixels",
                     "n_mask_pixels", "nearest_neighbor_um", "pearson_r")

# Identifiers that happen to be numeric, so a "numeric and not metadata"
# rule would treat them as morphology; and the spread block, which is
# about the field a cell was imaged in rather than the cell's shape.
extra_drop_cols <- c("centroid_x_px", "centroid_y_px",
                     "sholl_centroid_x_px", "sholl_centroid_y_px",
                     "spread_touching_cells", "spread_shared_area_um2",
                     "spread_shared_fraction", "spread_reach_um",
                     "spread_group_id", "spread_group_cells",
                     "spread_group_span_um")

drop_cols <- c(drop_cols, coloc_drop_cols, extra_drop_cols)

meta_cols <- c("animal_id", "treatment", "group", "day", "Day", "image_name", "soma_id",
               "soma_idx", "area_um2", "target_area_um2", "mask_name", "soma_group", "anatomy")

# =====================================================================
# LOAD
# =====================================================================

cat("\n============================================================\n")
cat("LOADING RE-MEASURED SHEET\n")
cat("============================================================\n")

csv_path <- path.expand(csv_path)
if (!file.exists(csv_path)) {
  stop("Not found: ", csv_path, "\nRun tools/batch_from_masks.py first.")
}

master <- read.csv(csv_path, check.names = FALSE, stringsAsFactors = FALSE)
cat(sprintf("read %d rows, %d columns from %s\n",
            nrow(master), ncol(master), basename(csv_path)))

# --- the prefixes this script keys off -------------------------------

sholl_cols <- c(
  "start_radius_um", "primary_branches", "intersecting_radii",
  "sum_of_intersections", "mean_of_intersections",
  "median_of_intersections", "skewness_sampled", "kurtosis_sampled",
  "max_intersections", "max_intersection_radius",
  "ramification_index_sampled", "centroid_radius", "centroid_value",
  "enclosing_radius", "regression_coeff_semi_log",
  "regression_coeff_log_log", "regression_intercept_semi_log",
  "regression_intercept_log_log", "regression_coeff_semi_log_p10_p90",
  "regression_coeff_log_log_p10_p90",
  "regression_intercept_semi_log_p10_p90",
  "regression_intercept_log_log_p10_p90", "polynomial_degree",
  "kurtosis_fit", "ramification_index_fit", "mean_value",
  "critical_value", "critical_radius")

# NOT mask_area: the classifier and the simple-metric block both want a
# bare mask_area, and that is the shape block's own column.
skel_cols <- c("mask_area_um2", "mask_perimeter_um", "mask_circularity",
               "mask_aspect_ratio", "mask_roundness", "mask_solidity")

add_prefix <- function(df, cols, pre) {
  hit <- intersect(cols, names(df))
  if (length(hit)) {
    names(df)[match(hit, names(df))] <- paste0(pre, hit)
    cat(sprintf("  %-7s %d column(s)\n", pre, length(hit)))
  }
  df
}
cat("prefixes restored\n")
master <- add_prefix(master, sholl_cols, "sholl_")
master <- add_prefix(master, skel_cols, "skel_")

for (old_name in names(rename_map)) {
  new_name <- rename_map[[old_name]]
  if (old_name %in% names(master)) names(master)[names(master) == old_name] <- new_name
}

# The Sholl pass reports the soma it used; soma_area is the same thing.
for (cc in c("sholl_soma_area_um2", "soma_area_um2", "mask_file",
             "cell_name", "skeleton_file", "mask_name", "error")) {
  if (cc %in% names(master)) master[[cc]] <- NULL
}

for (col in drop_cols) if (col %in% names(master)) master[[col]] <- NULL

if ("area_um2" %in% names(master) && !"target_area_um2" %in% names(master)) {
  names(master)[names(master) == "area_um2"] <- "target_area_um2"
}

master$animal_id <- gsub("^[Yy]r", "YR", trimws(as.character(master$animal_id)))
master$animal_id <- ifelse(!grepl("^YR", master$animal_id),
                           paste0("YR ", master$animal_id), master$animal_id)
master$animal_id <- gsub("\\s+", " ", master$animal_id)

master$group <- recode_group(if ("group" %in% names(master)) master$group else master$treatment)
master$treatment <- master$group

if ("Day" %in% names(master) && !"day" %in% names(master)) master$day <- master$Day
master$day <- as.character(master$day)
master$day[master$group == "Sham"] <- "Sham"

if (!"anatomy" %in% names(master)) stop("Master sheet has no 'anatomy' column.")
master$anatomy <- as.character(master$anatomy)

# One row per cell. batch_from_masks.py already keeps only the largest
# mask per cell, so this is a guard rather than a filter.
if (all(c("image_name", "soma_id") %in% names(master))) {
  .before <- nrow(master)
  master <- master %>% distinct(image_name, soma_id, .keep_all = TRUE)
  if (nrow(master) < .before) {
    cat(sprintf("%d duplicate cell row(s) dropped\n", .before - nrow(master)))
  }
}

.blank <- sum(is.na(master$group) | trimws(master$group) == "")
if (.blank > 0) {
  cat(sprintf("\nWARNING: %d cell(s) have no group and cannot enter any\n", .blank))
  cat("comparison. Fix parse_group() in batch_from_masks.py and re-run it\n")
  cat("rather than guessing here. Images affected:\n")
  for (b in head(unique(master$image_name[is.na(master$group) |
                                            trimws(master$group) == ""]), 10)) {
    cat("   ", b, "\n")
  }
}

# --- taken from the data, not assumed --------------------------------

regions <- sort(unique(master$anatomy))
injury_days <- setdiff(sort(unique(master$day)), "Sham")
.ord <- c("1", "3", "7", "28")
injury_days <- c(intersect(.ord, injury_days), setdiff(injury_days, .ord))

cat(sprintf("\nMaster sheet: %d rows, %d cols\n", nrow(master), ncol(master)))
cat(sprintf("regions     : %s\n", paste(regions, collapse = ", ")))
cat(sprintf("injury_days : %s\n", paste(injury_days, collapse = ", ")))

cat("\nCells per region / day / group:\n")
print(as.data.frame(master %>% count(anatomy, day, group, name = "n_cells") %>%
                      arrange(anatomy, day, group)))

cat("\nAnimals per day / group:\n")
print(as.data.frame(master %>% distinct(animal_id, day, group) %>%
                      count(day, group, name = "n_animals") %>%
                      arrange(day, group)))

# --- can anything downstream actually run? ---------------------------
# Two separate parts need at least two animals in a group, and both of
# them fail several hundred lines later with an error that says nothing
# about the cause. Check it here, where the counts are in front of you.
#
# The usual reason for a group collapsing to one animal is the animal id
# not parsing out of the file name, which leaves every cell in a folder
# sharing one id. That looks like "1 animal, 300 cells" below.

.per_group <- master %>% distinct(animal_id, group) %>%
  count(group, name = "n_animals")
.cells_per <- master %>% count(group, name = "n_cells")
.anchor_tbl <- .per_group %>% left_join(.cells_per, by = "group") %>%
  mutate(cells_per_animal = round(n_cells / n_animals, 1))
cat("\nAnimals and cells per group, pooled over days:\n")
print(as.data.frame(.anchor_tbl))

.n_sham <- sum(.per_group$n_animals[.per_group$group == "Sham"])
.n_veh  <- sum(.per_group$n_animals[.per_group$group == "Vehicle"])
.n_nl1  <- sum(.per_group$n_animals[.per_group$group == "NL-1"])

if (.n_sham < 3 || .n_veh < 3) {
  cat("\n------------------------------------------------------------\n")
  cat("STOP: the injury score cannot run.\n\n")
  cat(sprintf("Sham animals: %d.  Vehicle animals: %d.  NL-1: %d.\n",
              .n_sham, .n_veh, .n_nl1))
  cat("\nPART 4 holds one animal out at a time and needs at least 2\n")
  cat("Sham and 2 Vehicle animals REMAINING, so it needs 3 of each to\n")
  cat("start. PART 1's tests need 2 per group and will also be empty.\n")
  cat("\nIf a group above shows 1 animal and hundreds of cells, the\n")
  cat("animal id did not parse out of the file names and every cell in\n")
  cat("that folder is sharing one id. Check with:\n\n")
  cat("  ls <that folder>/masks | head -5\n\n")
  cat("then fix parse_animal() in tools/batch_from_masks.py and re-run\n")
  cat("it. Guessing the ids here would invent animals that do not\n")
  cat("exist and every p-value after it would be fiction.\n")
  cat("\nThe ids that did parse, per group:\n")
  print(as.data.frame(master %>% distinct(group, animal_id) %>%
                        arrange(group, animal_id)))
  cat("------------------------------------------------------------\n")
  stop("Not enough animals per group. See the table above.")
}

coverage <- master %>%
  dplyr::count(animal_id, anatomy) %>%
  tidyr::pivot_wider(names_from = anatomy, values_from = n, values_fill = 0)

incomplete <- coverage %>%
  dplyr::filter(dplyr::if_any(dplyr::any_of(regions), ~ .x == 0))

if (nrow(incomplete) > 0) {
  cat("\nWARNING: animals missing at least one region:\n")
  print(as.data.frame(incomplete))
}

if (length(regions) == 1) {
  cat(sprintf("\nOne region only (%s), so the heatmap's region facet is a\n",
              regions))
  cat("single column. That is the data, not a fault.\n")
}

# =====================================================================
# PART 1: HEATMAP
# =====================================================================

load_region <- function(master_df, region_label) {
  raw <- master_df %>% dplyr::filter(anatomy == region_label)
  raw$group <- factor(raw$group, levels = c("Sham", "Vehicle", "NL-1"))
  raw$day <- factor(as.character(raw$day), levels = c("Sham", injury_days))

  if (all(c("image_name", "soma_id", "target_area_um2") %in% names(raw))) {
    raw <- raw %>% group_by(image_name, soma_id) %>%
      slice_max(target_area_um2, n = 1, with_ties = FALSE) %>% ungroup()
  }
  if (!is.null(soma_group_keep) && "soma_group" %in% names(raw)) {
    raw <- raw %>% dplyr::filter(soma_group == soma_group_keep)
  }

  metric_cols <- raw %>% dplyr::select(where(is.numeric)) %>%
    dplyr::select(-dplyr::any_of(meta_cols)) %>% names()
  keep <- vapply(metric_cols, function(m) any(!is.na(raw[[m]])), logical(1))
  metric_cols <- metric_cols[keep]

  animal <- raw %>% group_by(animal_id, group, day) %>%
    summarise(across(all_of(metric_cols), ~mean(.x, na.rm = TRUE)), .groups = "drop") %>%
    mutate(anatomy = region_label)

  list(animal = animal, metrics = metric_cols)
}

region_fits <- lapply(regions, function(r) load_region(master, r))
names(region_fits) <- regions

shared_metrics <- Reduce(intersect, lapply(region_fits, function(f) f$metrics))
cat(sprintf("\nmetrics shared across region(s): %d\n", length(shared_metrics)))

df_hm <- bind_rows(lapply(regions, function(r)
  region_fits[[r]]$animal %>%
    dplyr::select(animal_id, group, day, anatomy, all_of(shared_metrics)))) %>%
  pivot_longer(all_of(shared_metrics), names_to = "metric", values_to = "value") %>%
  mutate(group = factor(group, levels = c("Sham", "Vehicle", "NL-1")),
         day = factor(day, levels = c("Sham", injury_days)),
         anatomy = factor(anatomy, levels = regions))

sham_pool <- df_hm %>% dplyr::filter(group == "Sham") %>% dplyr::select(-day)
sham_bc <- tidyr::crossing(day = factor(injury_days, levels = c("Sham", injury_days)),
                           sham_pool)

df_hm <- bind_rows(
  df_hm %>% dplyr::filter(group != "Sham", day %in% injury_days) %>% mutate(day = droplevels(day)),
  sham_bc) %>%
  mutate(day = factor(as.character(day), levels = injury_days))

df_hm <- df_hm %>% group_by(metric, anatomy, day, group) %>%
  mutate(.Q1 = quantile(value, 0.25, na.rm = TRUE),
         .Q3 = quantile(value, 0.75, na.rm = TRUE),
         .IQR = .Q3 - .Q1, .n = sum(!is.na(value)),
         value = ifelse(.n >= 4 & !is.na(value) &
                          (value < (.Q1 - 1.5 * .IQR) | value > (.Q3 + 1.5 * .IQR)),
                        NA_real_, value)) %>%
  ungroup() %>% dplyr::select(-.Q1, -.Q3, -.IQR, -.n)

comp_levels <- c("Vehicle vs Sham", "NL-1 vs Sham", "NL-1 vs Vehicle")

hg <- function(x, ref) {
  x <- x[!is.na(x)]; ref <- ref[!is.na(ref)]; nx <- length(x); nr <- length(ref)
  if (nx < 2 || nr < 2) return(NA_real_)
  sp <- sqrt(((nx - 1) * var(x) + (nr - 1) * var(ref)) / (nx + nr - 2))
  if (is.na(sp) || sp == 0) return(NA_real_)
  d <- (mean(x) - mean(ref)) / sp
  d * (1 - 3 / (4 * (nx + nr) - 9))
}

fill_df <- df_hm %>% group_by(metric, anatomy, day) %>% group_modify(~{
  s <- .x$value[.x$group == "Sham"]
  v <- .x$value[.x$group == "Vehicle"]
  n <- .x$value[.x$group == "NL-1"]
  tibble(comparison = comp_levels, fill = c(hg(v, s), hg(n, s), hg(n, v)))
}) %>% ungroup()

classify_contrast <- function(con) {
  dplyr::case_when(
    str_detect(con, "Vehicle") & str_detect(con, "Sham") ~ "Vehicle vs Sham",
    str_detect(con, "NL-1") & str_detect(con, "Sham") ~ "NL-1 vs Sham",
    str_detect(con, "NL-1") & str_detect(con, "Vehicle") ~ "NL-1 vs Vehicle",
    TRUE ~ NA_character_)
}

# Why a comparison cannot be tested, so an empty result says so rather
# than disappearing. A group needs at least two animals with a finite
# value: with one animal there is no within-group variance to test
# against, and Tukey has nothing to work with.
testable <- df_hm %>%
  group_by(metric, anatomy, day, group) %>%
  summarise(n_animals = sum(!is.na(value)), .groups = "drop") %>%
  group_by(anatomy, day, group) %>%
  summarise(min_animals = min(n_animals),
            median_animals = median(n_animals), .groups = "drop")

cat("\nAnimals per group available to the heatmap tests\n")
cat("(a group needs at least 2 to be testable):\n")
print(as.data.frame(testable))

stat_raw <- df_hm %>% group_by(metric, anatomy, day) %>% group_modify(~{
  .x <- droplevels(.x)
  if (dplyr::n_distinct(.x$group) < 2) return(tibble())
  ok <- .x %>% group_by(group) %>% summarise(n = sum(!is.na(value)), .groups = "drop")
  if (any(ok$n < 2)) return(tibble())
  fit <- tryCatch(lm(value ~ group, data = .x), error = function(e) NULL)
  if (is.null(fit)) return(tibble())
  as_tibble(pairs(emmeans(fit, ~group), adjust = "tukey")) %>%
    dplyr::select(contrast, p.value)
}) %>% ungroup()

# An all-empty result is a 0-column frame, and `contrast` then resolves
# to emmeans' function of that name rather than to a missing column --
# which is what the error about a function being passed to str_detect
# was. Build the empty frame explicitly instead.
if (nrow(stat_raw) == 0 || !"contrast" %in% names(stat_raw)) {
  cat("\n------------------------------------------------------------\n")
  cat("NO heatmap comparison could be tested.\n")
  cat("Every metric/region/day had at least one group with fewer than\n")
  cat("two animals carrying a finite value, so there was nothing to run\n")
  cat("an ANOVA on. The heatmap still draws: the colours are Hedges' g,\n")
  cat("which only needs two values per group, but it will carry no\n")
  cat("asterisks. The table just above says which group is short.\n")
  cat("------------------------------------------------------------\n")
  # Zero rows taken from fill_df, so metric/anatomy/day keep their types.
  # A hand-built character frame would fail the join against factors.
  stat_df <- fill_df[0, c("metric", "anatomy", "day", "comparison")]
  stat_df$stars <- character(0)
} else {
  stat_df <- stat_raw %>%
    mutate(comparison = classify_contrast(.data$contrast),
           stars = dplyr::case_when(p.value < .001 ~ "***", p.value < .01 ~ "**",
                                    p.value < .05 ~ "*", TRUE ~ "")) %>%
    dplyr::filter(!is.na(comparison)) %>%
    dplyr::select(metric, anatomy, day, comparison, stars)
  cat(sprintf("\nheatmap comparisons tested: %d\n", nrow(stat_df)))
}

all_na_metrics <- fill_df %>% group_by(metric) %>%
  summarise(all_na = all(is.na(fill)), .groups = "drop") %>%
  dplyr::filter(all_na) %>% pull(metric)

drop_metrics_hm <- union(all_na_metrics, "fractal_num_scales")

plot_df <- fill_df %>%
  left_join(stat_df, by = c("metric", "anatomy", "day", "comparison")) %>%
  dplyr::filter(!metric %in% drop_metrics_hm, day %in% injury_days) %>%
  mutate(day = factor(as.character(day), levels = injury_days),
         comparison = factor(comparison, levels = comp_levels),
         stars = ifelse(is.na(stars), "", stars),
         fill_clamp = pmax(pmin(fill, fill_limits[2]), fill_limits[1])) %>%
  droplevels()

simple_metrics <- c("avg_centroid_distance", "eccentricity", "major_axis_um", "mask_area",
                    "minor_axis_um", "perimeter", "roundness", "soma_area")
sholl_mets <- sort(grep("^sholl_", unique(plot_df$metric), value = TRUE))
skel_mets <- sort(grep("^skel_", unique(plot_df$metric), value = TRUE))
frac_hull_mets <- sort(c(grep("^fractal_", unique(plot_df$metric), value = TRUE),
                         grep("^hull_", unique(plot_df$metric), value = TRUE)))

metric_order <- c(intersect(simple_metrics, unique(plot_df$metric)),
                  intersect(sholl_mets, unique(plot_df$metric)),
                  intersect(skel_mets, unique(plot_df$metric)),
                  intersect(frac_hull_mets, unique(plot_df$metric)))
uncat <- setdiff(unique(plot_df$metric), metric_order)
if (length(uncat) > 0) metric_order <- c(metric_order, sort(uncat))
plot_df$metric <- factor(plot_df$metric, levels = rev(metric_order))

# One dark strip per region, then one lighter strip per day within it.
n_strip_day <- length(regions) * length(injury_days)
strip_style <- ggh4x::strip_nested(
  background_x = ggh4x::elem_list_rect(
    fill = c(rep("#2C3E50", length(regions)), rep("#8DA9C4", n_strip_day))),
  text_x = ggh4x::elem_list_text(
    colour = c(rep("white", length(regions)), rep("grey15", n_strip_day)),
    face = c(rep("bold", length(regions) + n_strip_day))))

p_heatmap <- ggplot(plot_df, aes(x = comparison, y = metric, fill = fill_clamp)) +
  geom_tile(color = "grey85", linewidth = 0.3) +
  geom_text(aes(label = stars), color = "black", fontface = "bold", size = 4) +
  facet_nested(. ~ anatomy + day, strip = strip_style) +
  scale_fill_gradient2(low = "#2166AC", mid = "grey90", high = "#B2182B", midpoint = 0,
                       limits = fill_limits, oob = scales::squish, name = "Hedges' g") +
  labs(x = NULL, y = NULL) +
  theme_classic(base_size = 10) +
  theme(axis.text.x = element_text(angle = 45, hjust = 1, size = 7, color = "black"),
        axis.text.y = element_text(size = 6, color = "black"),
        strip.text = element_text(size = 9),
        panel.spacing = unit(0.4, "lines"), legend.title = element_text(size = 8),
        panel.grid = element_blank())
print(p_heatmap)

# =====================================================================
# PART 2: MORPHOTYPE CLASSIFIER + STACKED BARS
# =====================================================================

thresholds <- list(amoeboid_soma_ratio = 0.50, amoeboid_roundness = 0.45,
                   reactive_soma_ratio = 0.35, rod_roundness = 0.15, rod_eccentricity = 0.85)

phenotype_levels <- c("Ramified", "Reactive", "Amoeboid", "Rod")

classify_phenotype <- function(scr, rnd, ecc) {
  dplyr::case_when(
    scr > thresholds$amoeboid_soma_ratio & rnd > thresholds$amoeboid_roundness ~ "Amoeboid",
    rnd < thresholds$rod_roundness & ecc > thresholds$rod_eccentricity ~ "Rod",
    scr > thresholds$reactive_soma_ratio ~ "Reactive",
    TRUE ~ "Ramified")
}

req_cls <- c("soma_area", "mask_area", "roundness", "eccentricity")
missing_req <- setdiff(req_cls, names(master))
if (length(missing_req) > 0) {
  stop(paste("Classifier needs these columns:", paste(missing_req, collapse = ", ")))
}

load_and_classify <- function(master_df, region_label) {
  raw <- master_df %>% dplyr::filter(anatomy == region_label)
  raw$group <- factor(raw$group, levels = c("Sham", "Vehicle", "NL-1"))
  raw$day <- as.character(raw$day)
  for (col in c("soma_area", "mask_area", "perimeter", "roundness",
                "eccentricity", "target_area_um2")) {
    if (col %in% names(raw) && !is.numeric(raw[[col]])) {
      raw[[col]] <- suppressWarnings(as.numeric(raw[[col]]))
    }
  }
  if (all(c("image_name", "soma_id", "target_area_um2") %in% names(raw))) {
    raw <- raw %>% group_by(image_name, soma_id) %>%
      slice_max(target_area_um2, n = 1, with_ties = FALSE) %>% ungroup()
  }
  if (!is.null(soma_group_keep) && "soma_group" %in% names(raw)) {
    raw <- raw %>% dplyr::filter(soma_group == soma_group_keep)
  }
  raw %>%
    mutate(soma_cell_ratio = ifelse(mask_area > 0, soma_area / mask_area, NA),
           phenotype = classify_phenotype(soma_cell_ratio, roundness, eccentricity),
           phenotype = factor(phenotype, levels = phenotype_levels))
}

all_cells <- bind_rows(lapply(regions, function(r) load_and_classify(master, r))) %>%
  dplyr::filter(!is.na(phenotype))

sham_cells2 <- all_cells %>% dplyr::filter(group == "Sham") %>% dplyr::select(-day)
sham_bc2 <- tidyr::crossing(day = injury_days, sham_cells2)

df2 <- bind_rows(all_cells %>% dplyr::filter(group != "Sham", day %in% injury_days),
                 sham_bc2) %>%
  mutate(day = factor(as.character(day), levels = injury_days),
         anatomy = factor(anatomy, levels = regions),
         group = factor(group, levels = c("Sham", "Vehicle", "NL-1")))

animal_pheno <- df2 %>%
  count(animal_id, group, day, anatomy, phenotype, name = "n_cells") %>%
  group_by(animal_id, group, day, anatomy) %>%
  mutate(total_cells = sum(n_cells), pct = n_cells / total_cells * 100) %>% ungroup() %>%
  complete(nesting(animal_id, group, day, anatomy),
           phenotype = factor(phenotype_levels, levels = phenotype_levels),
           fill = list(n_cells = 0, total_cells = NA, pct = 0)) %>%
  group_by(animal_id, group, day, anatomy) %>%
  mutate(total_cells = max(total_cells, na.rm = TRUE)) %>% ungroup()

animal_pheno <- animal_pheno %>%
  group_by(phenotype, anatomy, day, group) %>%
  mutate(.Q1 = quantile(pct, 0.25, na.rm = TRUE),
         .Q3 = quantile(pct, 0.75, na.rm = TRUE),
         .IQR = .Q3 - .Q1, .n = n_distinct(animal_id),
         .is_outlier = .n >= 4 & (pct < (.Q1 - 1.5 * .IQR) | pct > (.Q3 + 1.5 * .IQR))) %>%
  ungroup()

outliers_found <- animal_pheno %>% dplyr::filter(.is_outlier)
if (nrow(outliers_found) > 0) {
  cat("\n--- ANIMAL-LEVEL OUTLIERS REMOVED ---\n")
  print(as.data.frame(outliers_found %>%
                        dplyr::select(animal_id, anatomy, day, group, phenotype, pct)))
}

animal_pheno$pct[animal_pheno$.is_outlier] <- NA
animal_pheno <- animal_pheno %>% dplyr::select(-.Q1, -.Q3, -.IQR, -.n, -.is_outlier)

cat("\n============================================================\n")
cat("MORPHOTYPE RESULTS, animal level, mean +/- SD\n")
cat("============================================================\n")

for (anat in regions) {
  cat("\n\n=====", anat, "=====\n")
  for (d in injury_days) {
    cat(sprintf("\n  Day %s:\n", d))
    sub <- animal_pheno %>% dplyr::filter(anatomy == anat, day == d)
    if (nrow(sub) == 0) { cat("    No data\n"); next }
    gs <- sub %>% group_by(group, phenotype) %>%
      summarise(n_a = sum(!is.na(pct)), m = mean(pct, na.rm = TRUE),
                s = ifelse(sum(!is.na(pct)) > 1, sd(pct, na.rm = TRUE), 0), .groups = "drop")
    for (ph in phenotype_levels) {
      cat(sprintf("  %-12s", ph))
      for (g in c("Sham", "Vehicle", "NL-1")) {
        row <- gs %>% dplyr::filter(group == g, phenotype == ph)
        if (nrow(row) > 0 && !is.na(row$m[1])) {
          cat(sprintf("  %-8s %5.1f+/-%4.1f%% (n=%d)", g, row$m[1], row$s[1], row$n_a[1]))
        }
      }
      cat("\n")
    }
    cat("\n  Stats:\n")
    for (ph in phenotype_levels) {
      pd <- sub %>% dplyr::filter(phenotype == ph, !is.na(pct)) %>% droplevels()
      if (n_distinct(pd$group) < 2) next
      ok <- pd %>% group_by(group) %>% summarise(n = n(), .groups = "drop")
      if (any(ok$n < 2)) next
      fit <- tryCatch(lm(pct ~ group, data = pd), error = function(e) NULL)
      if (is.null(fit)) next
      at <- anova(fit)
      fv <- at["group", "F value"]; pa <- at["group", "Pr(>F)"]
      if (is.na(pa)) next
      sig <- if (pa < 0.001) "***" else if (pa < 0.01) "**" else if (pa < 0.05) "*" else "ns"
      cat(sprintf("    %-12s F=%.2f p=%.4f %s\n", ph, fv, pa, sig))
    }
  }
}

theme_pub2 <- theme_classic(base_size = 13) + theme(
  axis.title = element_text(face = "bold"),
  strip.text = element_text(face = "bold", size = 11),
  strip.background = element_rect(fill = "grey90"),
  legend.position = "top", legend.title = element_text(face = "bold"),
  panel.spacing = unit(0.8, "lines"),
  axis.text.x = element_text(angle = 45, hjust = 1, size = 10))

for (anat in regions) {
  sd_df <- df2 %>% dplyr::filter(anatomy == anat) %>%
    count(day, group, phenotype) %>%
    group_by(day, group) %>% mutate(pct = n / sum(n) * 100) %>% ungroup() %>%
    mutate(group = factor(group, levels = c("Sham", "Vehicle", "NL-1")),
           phenotype = factor(phenotype, levels = rev(phenotype_levels)))

  p2 <- ggplot(sd_df, aes(x = group, y = pct, fill = phenotype)) +
    geom_col(position = "stack", alpha = 0.85, width = 0.7) +
    facet_wrap(~day, nrow = 1, labeller = labeller(day = function(x) paste("Day", x))) +
    scale_fill_manual(values = phenotype_colors, breaks = phenotype_levels, name = "Phenotype") +
    labs(y = "% of Cells", x = NULL) +
    theme_pub2
  print(p2)
}

# =====================================================================
# PART 3: PCA
# =====================================================================

set.seed(42)
max_na_frac <- 0.30
var_target  <- 90

use_cor_filter  <- TRUE
cor_cutoff      <- 0.98
use_yeo_johnson <- TRUE
dropped_csv     <- NA_character_
n_load      <- 8
plot_color  <- "phenotype"

pca_input <- all_cells %>% dplyr::filter(!is.na(group))

feat_names <- pca_input %>% dplyr::select(where(is.numeric)) %>%
  dplyr::select(-dplyr::any_of(c(meta_cols, "soma_cell_ratio"))) %>% names()

na_by_region <- pca_input %>% group_by(anatomy) %>%
  summarise(across(all_of(feat_names), ~mean(is.na(.x))), .groups = "drop")
keep_feat <- feat_names[vapply(feat_names,
                               function(cn) all(na_by_region[[cn]] <= max_na_frac),
                               logical(1))]

cc <- complete.cases(pca_input[, keep_feat])
feat_cc <- as.data.frame(pca_input[cc, keep_feat])
meta_cc <- pca_input[cc, ]

sdv <- vapply(feat_cc, function(x) sd(x, na.rm = TRUE), numeric(1))
zero_var <- names(sdv)[!is.finite(sdv) | sdv == 0]
if (length(zero_var) > 0) feat_cc <- feat_cc[, setdiff(names(feat_cc), zero_var), drop = FALSE]

cat(sprintf("\nFeatures retained: %d\n", ncol(feat_cc)))
cat(sprintf("Cells: %d -> %d after complete cases\n", nrow(pca_input), nrow(feat_cc)))

feat_cc_raw <- feat_cc
drop_log <- data.frame(dropped = character(0), kept_partner = character(0),
                       spearman_abs = numeric(0))

if (use_cor_filter) {
  rho <- abs(cor(feat_cc, method = "spearman"))
  diag(rho) <- 0
  cor_keep <- colnames(feat_cc)

  repeat {
    sub <- rho[cor_keep, cor_keep, drop = FALSE]
    top <- max(sub)
    if (!is.finite(top) || top <= cor_cutoff) break
    ij <- which(sub == top, arr.ind = TRUE)[1, ]
    f1 <- cor_keep[ij[1]]
    f2 <- cor_keep[ij[2]]
    m1 <- mean(sub[f1, setdiff(cor_keep, f1)])
    m2 <- mean(sub[f2, setdiff(cor_keep, f2)])
    drop_f <- if (m1 >= m2) f1 else f2
    keep_f <- if (drop_f == f1) f2 else f1
    drop_log <- rbind(drop_log, data.frame(dropped = drop_f, kept_partner = keep_f,
                                           spearman_abs = round(top, 4)))
    cor_keep <- setdiff(cor_keep, drop_f)
  }

  drop_log$partner_kept_in_final <- drop_log$kept_partner %in% cor_keep
  feat_cc <- feat_cc[, cor_keep, drop = FALSE]

  cat(sprintf("\nCorrelation filter |r| > %.2f dropped %d of %d features:\n",
              cor_cutoff, nrow(drop_log), ncol(feat_cc_raw)))
  if (nrow(drop_log) > 0) print(drop_log, row.names = FALSE)
  if (!is.na(dropped_csv) && nrow(drop_log) > 0) {
    write.csv(drop_log, path.expand(dropped_csv), row.names = FALSE)
    cat("dropped feature table written to", path.expand(dropped_csv), "\n")
  }
}

yj_transform <- function(x, lambda) {
  out <- numeric(length(x))
  pos <- x >= 0
  if (abs(lambda) > 1e-8) out[pos] <- ((x[pos] + 1)^lambda - 1) / lambda
  else                    out[pos] <- log1p(x[pos])
  if (abs(lambda - 2) > 1e-8) out[!pos] <- -((1 - x[!pos])^(2 - lambda) - 1) / (2 - lambda)
  else                        out[!pos] <- -log1p(-x[!pos])
  out
}

yj_loglik <- function(lambda, x) {
  y  <- yj_transform(x, lambda)
  s2 <- mean((y - mean(y))^2)
  if (!is.finite(s2) || s2 <= 0) return(-Inf)
  -length(x) / 2 * log(s2) + (lambda - 1) * sum(sign(x) * log1p(abs(x)))
}

yj_lambda <- NULL
if (use_yeo_johnson) {
  yj_lambda <- vapply(colnames(feat_cc), function(f)
    optimize(yj_loglik, interval = c(-3, 5), x = feat_cc[[f]], maximum = TRUE)$maximum,
    numeric(1))
  feat_cc_pre_yj <- feat_cc
  feat_cc <- as.data.frame(lapply(colnames(feat_cc), function(f)
    yj_transform(feat_cc[[f]], yj_lambda[[f]])))
  names(feat_cc) <- colnames(feat_cc_pre_yj)

  skew_of <- function(v) { v <- v - mean(v); mean(v^3) / mean(v^2)^1.5 }
  cat("\nYeo-Johnson applied. Largest skew before -> after:\n")
  print(head(data.frame(feature = names(feat_cc),
                        lambda = round(yj_lambda, 3),
                        skew_before = round(vapply(feat_cc_pre_yj, skew_of, numeric(1)), 2),
                        skew_after  = round(vapply(feat_cc, skew_of, numeric(1)), 2)) %>%
               arrange(desc(abs(skew_before))), 10), row.names = FALSE)
}

cat(sprintf("\nFeatures entering PCA: %d (filter %s, Yeo-Johnson %s)\n",
            ncol(feat_cc), ifelse(use_cor_filter, "on", "off"),
            ifelse(use_yeo_johnson, "on", "off")))

feat_z <- scale(feat_cc)
pca <- prcomp(feat_z, center = FALSE, scale. = FALSE)
ve <- (pca$sdev^2 / sum(pca$sdev^2)) * 100
n_pc <- which(cumsum(ve) >= var_target)[1]
if (is.na(n_pc)) n_pc <- length(ve)
pc_cols <- paste0("PC", 1:n_pc)

cat(sprintf("%d PCs retained (%.1f%% of variance)\n", n_pc, cumsum(ve)[n_pc]))

n_show <- min(15, length(ve))
scree_df <- data.frame(
  PC = factor(paste0("PC", 1:n_show), levels = paste0("PC", 1:n_show)),
  variance = round(ve[1:n_show], 1),
  retained = ifelse(1:n_show <= n_pc, "Retained", "Dropped"))

p_scree <- ggplot(scree_df, aes(PC, variance, fill = retained)) +
  geom_col(color = "black", alpha = 0.85) +
  geom_line(aes(group = 1), color = "#E07B54", linewidth = 0.8) +
  geom_point(color = "#E07B54", size = 2.5) +
  scale_fill_manual(values = c("Retained" = "#4E9BB9", "Dropped" = "grey80"), name = NULL) +
  labs(x = "Principal component", y = "Variance explained (%)") +
  theme_classic(base_size = 11) +
  theme(legend.position = "top")
print(p_scree)

load_df <- bind_rows(lapply(1:n_pc, function(i) {
  data.frame(feature = rownames(pca$rotation), loading = pca$rotation[, i],
             PC = sprintf("PC%d (%.1f%%)", i, ve[i]), pc_idx = i)
})) %>%
  group_by(PC) %>% slice_max(abs(loading), n = n_load, with_ties = FALSE) %>% ungroup() %>%
  arrange(pc_idx, loading) %>%
  mutate(direction = ifelse(loading >= 0, "Positive", "Negative"),
         PC = factor(PC, levels = unique(PC[order(pc_idx)])),
         row_key = factor(paste(pc_idx, feature, sep = "___"),
                          levels = unique(paste(pc_idx, feature, sep = "___"))))

p_load <- ggplot(load_df, aes(x = loading, y = row_key, fill = direction)) +
  geom_col(alpha = 0.85, width = 0.7) +
  geom_vline(xintercept = 0, linewidth = 0.4, color = "grey30") +
  facet_wrap(~PC, scales = "free_y", ncol = 5) +
  scale_y_discrete(labels = function(x) sub("^[0-9]+___", "", x)) +
  scale_fill_manual(values = c("Positive" = "#B2182B", "Negative" = "#2166AC"), name = NULL) +
  labs(x = "Loading", y = NULL) +
  theme_classic(base_size = 10) +
  theme(strip.text = element_text(face = "bold", size = 8),
        strip.background = element_rect(fill = "grey90"),
        axis.text.y = element_text(size = 6), legend.position = "top")
print(p_load)

pca_df <- meta_cc %>%
  dplyr::select(animal_id, group, day, anatomy, phenotype) %>%
  mutate(PC1 = pca$x[, 1], PC2 = pca$x[, 2], PC3 = pca$x[, 3],
         anatomy = factor(anatomy, levels = regions),
         group = factor(group, levels = c("Sham", "Vehicle", "NL-1")))

p_pca <- ggplot(pca_df, aes(PC1, PC2, color = phenotype)) +
  geom_point(alpha = 0.55, size = 1.2) +
  stat_ellipse(level = 0.95, linewidth = 0.7) +
  facet_wrap(~anatomy) +
  scale_color_manual(values = phenotype_colors, name = "Phenotype") +
  labs(x = sprintf("PC1 (%.1f%%)", ve[1]), y = sprintf("PC2 (%.1f%%)", ve[2])) +
  theme_classic(base_size = 12) +
  theme(strip.text = element_text(face = "bold"),
        strip.background = element_rect(fill = "grey90"))
print(p_pca)

p_pca_tx <- ggplot(pca_df, aes(PC1, PC2)) +
  geom_point(aes(color = group), alpha = 0.5, size = 1.2) +
  stat_ellipse(aes(group = group, color = group), level = 0.95, linewidth = 0.7) +
  facet_wrap(~anatomy) +
  scale_color_manual(values = group_colors, name = "Treatment") +
  labs(x = sprintf("PC1 (%.1f%%)", ve[1]), y = sprintf("PC2 (%.1f%%)", ve[2])) +
  theme_classic(base_size = 12) +
  theme(strip.text = element_text(face = "bold"),
        strip.background = element_rect(fill = "grey90"))
print(p_pca_tx)

pca_df2 <- pca_df %>%
  mutate(day = factor(as.character(day), levels = c("Sham", injury_days)))

p_pca_day <- ggplot(pca_df2, aes(PC1, PC2, color = group)) +
  geom_point(alpha = 0.5, size = 1.1) +
  stat_ellipse(level = 0.95, linewidth = 0.6) +
  facet_grid(anatomy ~ day, labeller = labeller(
    day = function(x) ifelse(x == "Sham", "Sham", paste("Day", x)))) +
  scale_color_manual(values = group_colors, name = "Treatment") +
  labs(x = sprintf("PC1 (%.1f%%)", ve[1]), y = sprintf("PC2 (%.1f%%)", ve[2])) +
  theme_classic(base_size = 11) +
  theme(strip.text = element_text(face = "bold"),
        strip.background = element_rect(fill = "grey90"),
        legend.position = "top")
print(p_pca_day)

p_pca_day_shape <- ggplot(pca_df2, aes(PC1, PC2, color = group, shape = day)) +
  geom_point(alpha = 0.55, size = 1.6) +
  facet_wrap(~anatomy) +
  scale_color_manual(values = group_colors, name = "Treatment") +
  scale_shape_manual(values = c(16, 17, 15, 3, 8)[seq_len(nlevels(pca_df2$day))],
                     name = "Day") +
  labs(x = sprintf("PC1 (%.1f%%)", ve[1]), y = sprintf("PC2 (%.1f%%)", ve[2])) +
  theme_classic(base_size = 12) +
  theme(strip.text = element_text(face = "bold"),
        strip.background = element_rect(fill = "grey90"),
        legend.position = "right")
print(p_pca_day_shape)

make_3d <- function(df, col_var, pal, legend_title) {
  plotly::plot_ly(
    df, x = ~PC1, y = ~PC2, z = ~PC3,
    color = df[[col_var]], colors = pal,
    type = "scatter3d", mode = "markers",
    marker = list(size = 2.4, opacity = 0.6)) %>%
    plotly::layout(
      margin = list(l = 0, r = 140, b = 0, t = 30),
      legend = list(title = list(text = paste0("<b>", legend_title, "</b>")),
                    itemsizing = "constant", x = 1.02, y = 0.9),
      scene = list(xaxis = list(title = sprintf("PC1 (%.1f%%)", ve[1])),
                   yaxis = list(title = sprintf("PC2 (%.1f%%)", ve[2])),
                   zaxis = list(title = sprintf("PC3 (%.1f%%)", ve[3]))))
}

if (requireNamespace("plotly", quietly = TRUE)) {

  p_3d_tx <- make_3d(pca_df, "group", group_colors, "Treatment")
  p_3d_ph <- make_3d(pca_df, "phenotype", phenotype_colors, "Phenotype")

  # In RStudio only the last printed widget stays in the Viewer, so call
  # p_3d_tx, p_3d_ph or p_3d_both by name to bring any of them back.
  print(p_3d_tx)
  print(p_3d_ph)

  p_3d_both <- plotly::plot_ly(
    pca_df, x = ~PC1, y = ~PC2, z = ~PC3,
    color = ~phenotype, colors = phenotype_colors,
    symbol = ~group, symbols = c("circle", "diamond", "square"),
    type = "scatter3d", mode = "markers",
    marker = list(size = 3, opacity = 0.65)) %>%
    plotly::layout(
      margin = list(l = 0, r = 190, b = 0, t = 30),
      legend = list(title = list(text = "<b>Phenotype / Treatment</b>"),
                    itemsizing = "constant", x = 1.02, y = 0.95,
                    font = list(size = 10)),
      scene = list(xaxis = list(title = sprintf("PC1 (%.1f%%)", ve[1])),
                   yaxis = list(title = sprintf("PC2 (%.1f%%)", ve[2])),
                   zaxis = list(title = sprintf("PC3 (%.1f%%)", ve[3]))))

  print(p_3d_both)

} else if (requireNamespace("scatterplot3d", quietly = TRUE)) {

  for (cv in c("group", "phenotype")) {
    pal3d <- if (cv == "group") group_colors else phenotype_colors
    cvec <- pal3d[as.character(pca_df[[cv]])]
    scatterplot3d::scatterplot3d(
      pca_df$PC1, pca_df$PC2, pca_df$PC3,
      color = scales::alpha(cvec, 0.5), pch = 16, cex.symbols = 0.5,
      xlab = sprintf("PC1 (%.1f%%)", ve[1]),
      ylab = sprintf("PC2 (%.1f%%)", ve[2]),
      zlab = sprintf("PC3 (%.1f%%)", ve[3]),
      angle = 55, box = FALSE)
    legend("topright", legend = names(pal3d), col = pal3d, pch = 16,
           bty = "n", cex = 0.8)
  }
}

# =====================================================================
# PART 4: INJURY SCORE
# =====================================================================

anchor_mode  <- "global"
inj_quantile <- 0.95
var_target_primary <- 90
min_anchor_n <- 2
refit_pca_loao <- FALSE

grid_var    <- c(70, 80, 90)
grid_quant  <- c(0.90, 0.95, 0.99)
grid_anchor <- c("global", "by_day")

run_sensitivity <- TRUE
run_permutation <- TRUE
n_perm <- 500
perm_seed <- 42

dup_ids <- meta_cc %>%
  dplyr::select(animal_id, group) %>% distinct() %>%
  count(animal_id) %>% dplyr::filter(n > 1) %>% pull(animal_id)
if (length(dup_ids) > 0) {
  meta_cc$animal_id <- ifelse(
    meta_cc$animal_id %in% dup_ids,
    paste0(meta_cc$animal_id, " [", as.character(meta_cc$group), "]"),
    meta_cc$animal_id)
}

n_pc_max <- min(ncol(pca$x), which(cumsum(ve) >= max(grid_var, var_target_primary))[1])
if (is.na(n_pc_max)) n_pc_max <- ncol(pca$x)

cell_base <- meta_cc %>%
  dplyr::select(animal_id, day, anatomy) %>%
  mutate(day = as.character(day), anatomy = as.character(anatomy))
cell_coords <- as.matrix(pca$x[, 1:n_pc_max, drop = FALSE])

animal_key <- meta_cc %>%
  dplyr::select(animal_id, group) %>% distinct() %>%
  mutate(group = as.character(group))
if (any(duplicated(animal_key$animal_id))) {
  stop("An animal_id maps to more than one group.")
}

n_pc_for <- function(var_target) {
  k <- which(cumsum(ve) >= var_target)[1]
  if (is.na(k)) k <- length(ve)
  min(k, n_pc_max)
}

animal_centroid <- function(Z, ids) {
  rs <- rowsum(Z, ids)
  cnt <- as.vector(table(ids)[rownames(rs)])
  colMeans(rs / cnt)
}

compute_scores <- function(label_map,
                           n_pc_use = n_pc_for(var_target_primary),
                           anchor = anchor_mode,
                           quant = inj_quantile,
                           refit_pca = refit_pca_loao,
                           feat_source = NULL) {

  out <- vector("list", length(regions))

  for (ri in seq_along(regions)) {
    region_label <- regions[ri]
    keep_r <- which(cell_base$anatomy == region_label)
    if (length(keep_r) == 0) next

    meta_r <- cell_base[keep_r, ]
    meta_r$group <- unname(label_map[meta_r$animal_id])
    M <- cell_coords[keep_r, 1:n_pc_use, drop = FALSE]

    mis <- rep(NA_real_, nrow(meta_r))
    res <- rep(NA_real_, nrow(meta_r))

    for (a in unique(meta_r$animal_id)) {
      idx_a  <- which(meta_r$animal_id == a)
      idx_ho <- which(meta_r$animal_id != a)
      if (length(idx_ho) < 10) next

      if (refit_pca && !is.null(feat_source)) {
        F_r <- feat_source[keep_r, , drop = FALSE]
        ctr_f <- colMeans(F_r[idx_ho, , drop = FALSE])
        sd_f  <- apply(F_r[idx_ho, , drop = FALSE], 2, sd)
        sd_f[!is.finite(sd_f) | sd_f == 0] <- 1
        Zf_ho <- sweep(sweep(F_r[idx_ho, , drop = FALSE], 2, ctr_f, "-"), 2, sd_f, "/")
        Zf_a  <- sweep(sweep(F_r[idx_a,  , drop = FALSE], 2, ctr_f, "-"), 2, sd_f, "/")
        pc_ho <- prcomp(Zf_ho, center = FALSE, scale. = FALSE)
        Mho <- pc_ho$x[, 1:n_pc_use, drop = FALSE]
        Ma  <- Zf_a %*% pc_ho$rotation[, 1:n_pc_use, drop = FALSE]
      } else {
        Mho <- M[idx_ho, , drop = FALSE]
        Ma  <- M[idx_a,  , drop = FALSE]
      }

      sdv <- apply(Mho, 2, sd); sdv[!is.finite(sdv) | sdv == 0] <- 1
      ctr <- colMeans(Mho)
      Z_ho <- sweep(sweep(Mho, 2, ctr, "-"), 2, sdv, "/")
      Z_a  <- sweep(sweep(Ma,  2, ctr, "-"), 2, sdv, "/")

      g_ho  <- meta_r$group[idx_ho]
      d_ho  <- meta_r$day[idx_ho]
      id_ho <- meta_r$animal_id[idx_ho]

      sham_rows <- which(g_ho == "Sham")
      if (anchor == "by_day") {
        day_a <- meta_r$day[idx_a][1]
        veh_rows <- which(g_ho == "Vehicle" & d_ho == day_a)
        # Sham animals carry day "Sham" and match no injury day, so fall
        # back to the pooled Vehicle anchor. Without this they go unscored
        # and the injured-cell threshold cannot be computed.
        if (length(veh_rows) == 0) veh_rows <- which(g_ho == "Vehicle")
      } else {
        veh_rows <- which(g_ho == "Vehicle")
      }
      if (dplyr::n_distinct(id_ho[sham_rows]) < min_anchor_n ||
          dplyr::n_distinct(id_ho[veh_rows]) < min_anchor_n) next

      c_S <- animal_centroid(Z_ho[sham_rows, , drop = FALSE], id_ho[sham_rows])
      c_V <- animal_centroid(Z_ho[veh_rows,  , drop = FALSE], id_ho[veh_rows])

      axis_v <- c_V - c_S
      L2 <- sum(axis_v^2)
      if (!is.finite(L2) || L2 == 0) next
      L <- sqrt(L2)

      D <- sweep(Z_a, 2, c_S, "-")
      p <- as.vector(D %*% axis_v) / L2
      mis[idx_a] <- p
      res[idx_a] <- sqrt(pmax(rowSums(D^2) - (p * L)^2, 0)) / L
    }

    meta_r$mis <- mis
    meta_r$res <- res
    out[[ri]] <- meta_r
  }

  cs <- bind_rows(out) %>% dplyr::filter(!is.na(mis))
  if (nrow(cs) == 0) return(NULL)

  tau <- cs %>% dplyr::filter(group == "Sham") %>%
    group_by(anatomy) %>%
    summarise(tau = quantile(mis, quant, na.rm = TRUE), .groups = "drop")

  cs %>% left_join(tau, by = "anatomy") %>% mutate(injured = mis > tau)
}

aggregate_animals <- function(cell_scored) {
  cell_scored %>%
    group_by(animal_id, group, day, anatomy) %>%
    summarise(n_cells = n(),
              mis_mean = mean(mis, na.rm = TRUE),
              res_mean = mean(res, na.rm = TRUE),
              pct_inj  = mean(injured, na.rm = TRUE) * 100,
              .groups = "drop")
}

hedges_g <- function(x, y) {
  x <- x[!is.na(x)]; y <- y[!is.na(y)]
  nx <- length(x); ny <- length(y)
  if (nx < 2 || ny < 2) return(NA_real_)
  sp <- sqrt(((nx - 1) * var(x) + (ny - 1) * var(y)) / (nx + ny - 2))
  if (!is.finite(sp) || sp == 0) return(NA_real_)
  ((mean(x) - mean(y)) / sp) * (1 - 3 / (4 * (nx + ny) - 9))
}

cat("\n============================================================\n")
cat(sprintf("INJURY SCORE: %d PCs, anchors %s, threshold Sham p%.0f\n",
            n_pc_for(var_target_primary), anchor_mode, inj_quantile * 100))
cat("Sham is an anchor only. All inference is Vehicle vs NL-1.\n")
cat("============================================================\n")

label_map <- setNames(animal_key$group, animal_key$animal_id)
feat_src <- if (refit_pca_loao) scale(as.matrix(feat_cc)) else NULL

cell_scored <- compute_scores(label_map, feat_source = feat_src)
if (is.null(cell_scored)) {
  stop("No cell could be scored. Sham and Vehicle anchors both need at\n",
       "least ", min_anchor_n, " animals outside the one being scored.")
}
animal_mis  <- aggregate_animals(cell_scored)

cat(sprintf("\nCells scored: %d\n", nrow(cell_scored)))
print(as.data.frame(animal_mis %>%
                      dplyr::filter(day %in% injury_days) %>%
                      count(anatomy, day, group) %>%
                      tidyr::pivot_wider(names_from = group, values_from = n,
                                         values_fill = 0)))

sham_band <- animal_mis %>%
  dplyr::filter(group == "Sham") %>%
  group_by(anatomy) %>%
  summarise(across(c(mis_mean, pct_inj, res_mean),
                   list(m = ~mean(.x, na.rm = TRUE), s = ~sd(.x, na.rm = TRUE))),
            N = n_distinct(animal_id), .groups = "drop")

cat("\nSham reference:\n")
print(as.data.frame(sham_band %>% mutate(across(where(is.numeric), ~round(.x, 3)))))

readout_levels <- c("mis_mean", "pct_inj", "res_mean")
readout_labels <- c("Injury score", "% injured cells", "Off-axis component")

inj_long <- animal_mis %>%
  dplyr::filter(group %in% c("Vehicle", "NL-1"), day %in% injury_days) %>%
  mutate(group = factor(group, levels = c("Vehicle", "NL-1")),
         day = factor(day, levels = injury_days),
         anatomy = factor(anatomy, levels = regions)) %>%
  pivot_longer(all_of(readout_levels), names_to = "readout", values_to = "value") %>%
  mutate(readout = factor(readout, levels = readout_levels, labels = readout_labels))

summ <- inj_long %>%
  group_by(anatomy, readout, day, group) %>%
  summarise(m = mean(value, na.rm = TRUE),
            s = ifelse(sum(!is.na(value)) > 1, sd(value, na.rm = TRUE), 0),
            N = n_distinct(animal_id), .groups = "drop")

cat("\n\n------------------------------------------------------------\n")
cat("TWO-WAY ANOVA: value ~ treatment * day\n")
cat("------------------------------------------------------------\n")

for (anat in regions) {
  for (rd in readout_labels) {
    sub <- inj_long %>%
      dplyr::filter(anatomy == anat, readout == rd, !is.na(value)) %>% droplevels()
    if (nrow(sub) < 6 || n_distinct(sub$group) < 2) next
    cat(sprintf("\n===== %s | %s =====\n", anat, rd))
    fit <- tryCatch(lm(value ~ group * day, data = sub), error = function(e) NULL)
    if (is.null(fit)) next
    at <- anova(fit)
    for (trm in rownames(at)) {
      if (trm == "Residuals") next
      pv <- at[trm, "Pr(>F)"]; if (is.na(pv)) next
      sig <- if (pv < 0.001) "***" else if (pv < 0.01) "**" else if (pv < 0.05) "*" else "ns"
      cat(sprintf("  %-12s F=%7.2f p=%.4f %s\n", trm, at[trm, "F value"], pv, sig))
    }
  }
}

day_tbl <- inj_long %>%
  group_by(anatomy, readout, day) %>%
  group_modify(~{
    n1 <- .x$value[.x$group == "NL-1"]; v1 <- .x$value[.x$group == "Vehicle"]
    pd <- droplevels(.x %>% dplyr::filter(!is.na(value)))
    ok <- pd %>% count(group)
    pv <- NA_real_; fv <- NA_real_
    if (nrow(ok) == 2 && all(ok$n >= 2)) {
      fit <- tryCatch(lm(value ~ group, data = pd), error = function(e) NULL)
      if (!is.null(fit)) {
        at <- anova(fit); fv <- at["group", "F value"]; pv <- at["group", "Pr(>F)"]
      }
    }
    tibble(n_veh = sum(!is.na(v1)), n_nl1 = sum(!is.na(n1)),
           mean_veh = mean(v1, na.rm = TRUE), mean_nl1 = mean(n1, na.rm = TRUE),
           g = hedges_g(n1, v1), F_val = fv, p = pv)
  }) %>% ungroup() %>%
  mutate(star = dplyr::case_when(is.na(p) ~ "", p < .001 ~ "***", p < .01 ~ "**",
                                 p < .05 ~ "*", TRUE ~ ""))

cat("\n\n------------------------------------------------------------\n")
cat("WITHIN-DAY NL-1 vs Vehicle\n")
cat("------------------------------------------------------------\n")
print(as.data.frame(day_tbl %>% mutate(across(where(is.numeric), ~round(.x, 3)))))

star_tbl <- day_tbl %>%
  dplyr::filter(star != "") %>%
  left_join(summ %>% group_by(anatomy, readout, day) %>%
              summarise(ytop = max(m + s, na.rm = TRUE), .groups = "drop"),
            by = c("anatomy", "readout", "day"))

band_long <- sham_band %>%
  pivot_longer(-c(anatomy, N), names_to = "k", values_to = "v") %>%
  mutate(readout = sub("_(m|s)$", "", k), stat = sub("^.*_", "", k)) %>%
  dplyr::select(-k) %>%
  pivot_wider(names_from = stat, values_from = v) %>%
  mutate(readout = factor(readout, levels = readout_levels, labels = readout_labels),
         anatomy = factor(anatomy, levels = regions))

veh_ref <- inj_long %>%
  dplyr::filter(group == "Vehicle", !is.na(value)) %>%
  group_by(anatomy, readout) %>%
  summarise(vref = mean(value, na.rm = TRUE), .groups = "drop")

cat("\nVehicle reference line (pooled across days):\n")
print(as.data.frame(veh_ref %>% mutate(vref = round(vref, 2))))

for (rd in readout_labels) {
  dval  <- inj_long %>% dplyr::filter(readout == rd, !is.na(value))
  dband <- band_long %>% dplyr::filter(readout == rd)
  dref  <- veh_ref %>% dplyr::filter(readout == rd)

  rng_tbl <- dval %>% group_by(anatomy) %>%
    summarise(rng = diff(range(value, na.rm = TRUE)), .groups = "drop")

  dstar <- day_tbl %>%
    dplyr::filter(readout == rd, star != "") %>%
    left_join(dval %>% group_by(anatomy, day) %>%
                summarise(ytop = max(value, na.rm = TRUE), .groups = "drop"),
              by = c("anatomy", "day")) %>%
    left_join(rng_tbl, by = "anatomy") %>%
    dplyr::filter(is.finite(ytop), is.finite(rng), rng > 0) %>%
    mutate(bracket_id = dplyr::row_number(),
           xnum  = as.numeric(as.character(factor(day, levels = injury_days,
                                                  labels = seq_along(injury_days)))),
           xmin  = xnum - 0.1875,
           xmax  = xnum + 0.1875,
           ybar  = ytop + rng * 0.06,
           ytick = ybar - rng * 0.025,
           ytxt  = ybar + rng * 0.02)

  bracket_df <- dstar %>%
    dplyr::select(bracket_id, anatomy, xmin, xmax, ybar, ytick) %>%
    tidyr::pivot_longer(c(xmin, xmax), names_to = "side", values_to = "x") %>%
    tidyr::crossing(pos = c("tick", "bar")) %>%
    mutate(y = ifelse(pos == "tick", ytick, ybar),
           ord = dplyr::case_when(
             side == "xmin" & pos == "tick" ~ 1,
             side == "xmin" & pos == "bar"  ~ 2,
             side == "xmax" & pos == "bar"  ~ 3,
             TRUE                            ~ 4)) %>%
    arrange(bracket_id, ord)

  p_fig <- ggplot(dval, aes(x = day, y = value, fill = group)) +
    geom_boxplot(alpha = 0.5, width = 0.62, outlier.size = 1.4,
                 linewidth = 0.5, position = position_dodge(width = 0.75)) +
    geom_path(data = bracket_df, inherit.aes = FALSE, linewidth = 0.4,
              colour = "black", aes(x = x, y = y, group = bracket_id)) +
    geom_text(data = dstar, inherit.aes = FALSE, fontface = "bold",
              size = 5, vjust = 0, colour = "black",
              aes(x = xnum, y = ytxt, label = star)) +
    facet_wrap(~anatomy, scales = "free_y") +
    scale_y_continuous(expand = expansion(mult = c(0.05, 0.14))) +
    scale_fill_manual(values = two_group_colors, name = NULL) +
    labs(x = "Day post-injury", y = rd) +
    theme_classic(base_size = 12) +
    theme(strip.text = element_text(face = "bold"),
          strip.background = element_rect(fill = "grey90"),
          legend.position = "top")
  print(p_fig)
}

p_es <- ggplot(day_tbl %>% dplyr::filter(!is.na(g)),
               aes(x = g, y = day, color = anatomy)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = "grey50") +
  geom_point(size = 2.8, position = position_dodge(width = 0.4)) +
  facet_wrap(~readout, scales = "free_x") +
  scale_color_manual(values = c("Cortex" = "#2C3E50", "Ventricles" = "#8DA9C4"),
                     name = NULL) +
  labs(x = "Hedges' g", y = "Day post-injury") +
  theme_classic(base_size = 11) +
  theme(strip.text = element_text(face = "bold"),
        strip.background = element_rect(fill = "grey90"),
        legend.position = "top")
print(p_es)

# =====================================================================
# PART 5: CELL-LEVEL SCORE DISTRIBUTIONS
# =====================================================================

sham_dens <- cell_scored %>% dplyr::filter(group == "Sham") %>% dplyr::select(-day)
dens_all <- bind_rows(
  cell_scored %>% dplyr::filter(group != "Sham", day %in% injury_days),
  tidyr::crossing(day = injury_days, sham_dens)) %>%
  mutate(day = factor(as.character(day), levels = injury_days),
         group = factor(group, levels = c("Sham", "Vehicle", "NL-1")),
         anatomy = factor(anatomy, levels = regions))

tau_tbl <- cell_scored %>% distinct(anatomy, tau) %>%
  mutate(anatomy = factor(anatomy, levels = regions))

xlim_dens <- quantile(cell_scored$mis, c(0.005, 0.995), na.rm = TRUE)

# No significance marks here. These curves show how cells are
# distributed along the score; the tests in Part 4 compare animal
# means. Marking one on the other invites a reader to take the
# asterisk as a statement about the shapes.
p_dens <- ggplot(dens_all, aes(x = mis, fill = group, color = group)) +
  geom_density(alpha = 0.22, linewidth = 0.7) +
  facet_grid(anatomy ~ day, scales = "free_y",
             labeller = labeller(day = function(x) paste("Day", x))) +
  scale_fill_manual(values = group_colors, name = NULL) +
  scale_color_manual(values = group_colors, name = NULL) +
  coord_cartesian(xlim = xlim_dens) +
  labs(x = "Injury score", y = "Density") +
  theme_classic(base_size = 12) +
  theme(strip.text = element_text(face = "bold"),
        strip.background = element_rect(fill = "grey90"),
        legend.position = "top")
print(p_dens)

first_region <- regions[1]
p_dens_ctx <- ggplot(dens_all %>% dplyr::filter(anatomy == first_region),
                     aes(x = mis, fill = group, color = group)) +
  geom_density(alpha = 0.22, linewidth = 0.8) +
  facet_wrap(~day, nrow = 1, labeller = labeller(day = function(x) paste("Day", x))) +
  scale_fill_manual(values = group_colors, name = NULL) +
  scale_color_manual(values = group_colors, name = NULL) +
  coord_cartesian(xlim = xlim_dens) +
  labs(x = "Injury score", y = "Density") +
  theme_classic(base_size = 12) +
  theme(strip.text = element_text(face = "bold"),
        strip.background = element_rect(fill = "grey90"),
        legend.position = "top")
print(p_dens_ctx)

# Per-animal check: is any shift present across animals or driven by one?
# The original pinned this to day 3; use the middle day present instead,
# so it still draws when the days differ.
focus_day <- injury_days[max(1, ceiling(length(injury_days) / 2))]
dens_focus <- cell_scored %>%
  dplyr::filter(anatomy == first_region, day == focus_day,
                group %in% c("Vehicle", "NL-1")) %>%
  mutate(group = factor(group, levels = c("Vehicle", "NL-1")))

if (nrow(dens_focus) > 0) {
  p_dens_animal <- ggplot(dens_focus, aes(x = mis, color = animal_id)) +
    geom_density(linewidth = 0.7) +
    geom_vline(data = tau_tbl %>% dplyr::filter(anatomy == first_region),
               aes(xintercept = tau),
               linetype = "dashed", color = "grey40", linewidth = 0.4) +
    geom_vline(xintercept = 1, linetype = "dashed",
               color = "#B2182B", linewidth = 0.4) +
    facet_wrap(~group) +
    coord_cartesian(xlim = xlim_dens) +
    labs(x = "Injury score", y = "Density") +
    theme_classic(base_size = 12) +
    theme(strip.text = element_text(face = "bold"),
          strip.background = element_rect(fill = "grey90"),
          legend.position = "right", legend.title = element_blank())
  print(p_dens_animal)
}

# =====================================================================
# PART 6: SENSITIVITY GRID
# =====================================================================

sens_summary <- NULL

if (run_sensitivity) {
  grid <- expand.grid(var_target = grid_var, quant = grid_quant,
                      anchor = grid_anchor, stringsAsFactors = FALSE)

  sens <- bind_rows(lapply(seq_len(nrow(grid)), function(i) {
    g <- grid[i, ]
    cs <- tryCatch(compute_scores(label_map, n_pc_use = n_pc_for(g$var_target),
                                  anchor = g$anchor, quant = g$quant,
                                  refit_pca = FALSE), error = function(e) NULL)
    if (is.null(cs)) return(NULL)
    aggregate_animals(cs) %>%
      dplyr::filter(group %in% c("Vehicle", "NL-1"), day %in% injury_days) %>%
      pivot_longer(all_of(readout_levels), names_to = "readout", values_to = "value") %>%
      group_by(anatomy, day, readout) %>%
      group_modify(~{
        n1 <- .x$value[.x$group == "NL-1"]; v1 <- .x$value[.x$group == "Vehicle"]
        if (sum(!is.na(n1)) < 2 || sum(!is.na(v1)) < 2) {
          return(tibble(g_es = NA_real_, p = NA_real_))
        }
        fit <- tryCatch(lm(value ~ group, data = droplevels(.x)), error = function(e) NULL)
        tibble(g_es = hedges_g(n1, v1),
               p = if (is.null(fit)) NA_real_ else anova(fit)["group", "Pr(>F)"])
      }) %>% ungroup() %>%
      mutate(var_target = g$var_target, quant = g$quant, anchor = g$anchor)
  }))

  sens_summary <- sens %>%
    dplyr::filter(!is.na(p)) %>%
    group_by(anatomy, day, readout) %>%
    summarise(n_settings = n(), n_sig = sum(p < 0.05),
              frac_sig = round(mean(p < 0.05), 2),
              median_g = round(median(g_es, na.rm = TRUE), 2),
              min_g = round(min(g_es, na.rm = TRUE), 2),
              max_g = round(max(g_es, na.rm = TRUE), 2),
              sign_stable = (min(g_es, na.rm = TRUE) * max(g_es, na.rm = TRUE)) > 0,
              .groups = "drop") %>%
    arrange(desc(frac_sig), desc(abs(median_g)))

  cat("\n\n------------------------------------------------------------\n")
  cat("SENSITIVITY across all parameter settings\n")
  cat("------------------------------------------------------------\n")
  print(as.data.frame(sens_summary))

  p_sens <- ggplot(sens %>%
                     dplyr::filter(!is.na(g_es)) %>%
                     mutate(day = factor(as.character(day), levels = injury_days)),
                   aes(x = factor(var_target), y = factor(quant), fill = g_es)) +
    geom_tile(color = "white", linewidth = 0.4) +
    geom_text(aes(label = ifelse(!is.na(p) & p < 0.05, "*", "")),
              fontface = "bold", size = 4) +
    ggh4x::facet_nested(anatomy + readout ~ anchor + day) +
    scale_fill_gradient2(low = "#2166AC", mid = "grey92", high = "#B2182B",
                         midpoint = 0, name = "Hedges' g") +
    labs(x = "Cumulative variance target (%)", y = "Sham threshold quantile") +
    theme_classic(base_size = 9) +
    theme(strip.text = element_text(face = "bold", size = 7),
          panel.grid = element_blank())
  print(p_sens)
}

# =====================================================================
# PART 7: PERMUTATION NULL
# =====================================================================

perm_p <- NULL

if (run_permutation) {
  cat("\n\n------------------------------------------------------------\n")
  cat(sprintf("PERMUTATION NULL, %d shuffles\n", n_perm))
  cat("------------------------------------------------------------\n")

  obs_stat <- inj_long %>%
    group_by(anatomy, readout, day) %>%
    summarise(stat = mean(value[group == "NL-1"], na.rm = TRUE) -
                mean(value[group == "Vehicle"], na.rm = TRUE), .groups = "drop")

  day_key <- meta_cc %>% dplyr::select(animal_id, day) %>% distinct() %>%
    mutate(day = as.character(day))
  perm_pool <- animal_key %>%
    dplyr::filter(group %in% c("Vehicle", "NL-1")) %>%
    left_join(day_key, by = "animal_id")

  set.seed(perm_seed)
  perm_stats <- vector("list", n_perm)

  for (b in seq_len(n_perm)) {
    shuffled <- perm_pool %>% group_by(day) %>%
      mutate(group = sample(group)) %>% ungroup()
    lm_b <- label_map
    lm_b[shuffled$animal_id] <- shuffled$group

    cs_b <- tryCatch(compute_scores(lm_b, refit_pca = FALSE), error = function(e) NULL)
    if (is.null(cs_b)) next

    perm_stats[[b]] <- aggregate_animals(cs_b) %>%
      dplyr::filter(group %in% c("Vehicle", "NL-1"), day %in% injury_days) %>%
      pivot_longer(all_of(readout_levels), names_to = "readout", values_to = "value") %>%
      group_by(anatomy, readout, day) %>%
      summarise(stat = mean(value[group == "NL-1"], na.rm = TRUE) -
                  mean(value[group == "Vehicle"], na.rm = TRUE), .groups = "drop") %>%
      mutate(perm = b)

    if (b %% 50 == 0) cat(sprintf("  %d / %d\n", b, n_perm))
  }

  perm_df <- bind_rows(perm_stats) %>%
    mutate(readout = factor(readout, levels = readout_levels, labels = readout_labels),
           day = factor(as.character(day), levels = injury_days))

  perm_p <- obs_stat %>%
    left_join(perm_df %>% dplyr::select(anatomy, readout, day, perm_stat = stat),
              by = c("anatomy", "readout", "day"), relationship = "one-to-many") %>%
    group_by(anatomy, readout, day) %>%
    summarise(obs = first(stat),
              p_perm = (1 + sum(abs(perm_stat) >= abs(first(stat)), na.rm = TRUE)) /
                (1 + sum(!is.na(perm_stat))), .groups = "drop") %>%
    arrange(p_perm)

  cat("\nTwo-sided permutation p-values:\n")
  print(as.data.frame(perm_p %>% mutate(across(where(is.numeric), ~round(.x, 4)))))

  for (rd in readout_labels) {
    p_perm_fig <- ggplot(perm_df %>% dplyr::filter(readout == rd), aes(x = stat)) +
      geom_histogram(bins = 40, fill = "grey80", color = "white") +
      geom_vline(data = obs_stat %>%
                   mutate(day = factor(as.character(day), levels = injury_days)) %>%
                   dplyr::filter(readout == rd),
                 aes(xintercept = stat), color = "#B2182B", linewidth = 0.8) +
      facet_grid(anatomy ~ day, scales = "free",
                 labeller = labeller(day = function(x) paste("Day", x))) +
      labs(x = "NL-1 minus Vehicle", y = "Count") +
      theme_classic(base_size = 11) +
      theme(strip.text = element_text(face = "bold"),
            strip.background = element_rect(fill = "grey90"))
    print(p_perm_fig)
  }
}

# =====================================================================
# PART 8: CONSOLIDATED EVIDENCE TABLE
# =====================================================================

cat("\n\n============================================================\n")
cat("CONSOLIDATED EVIDENCE, NL-1 vs Vehicle\n")
cat("============================================================\n")

final_tbl <- day_tbl %>%
  dplyr::select(anatomy, readout, day, n_veh, n_nl1, mean_veh, mean_nl1, g, F_val, p)

if (!is.null(sens_summary)) {
  final_tbl <- final_tbl %>%
    left_join(sens_summary %>%
                mutate(readout = factor(readout, levels = readout_levels,
                                        labels = readout_labels)) %>%
                dplyr::select(anatomy, readout, day, frac_sig, sign_stable),
              by = c("anatomy", "readout", "day"))
}
if (!is.null(perm_p)) {
  final_tbl <- final_tbl %>%
    left_join(perm_p %>% dplyr::select(anatomy, readout, day, p_perm),
              by = c("anatomy", "readout", "day"))
}

print(as.data.frame(final_tbl %>% arrange(p) %>%
                      mutate(across(where(is.numeric), ~round(.x, 3)))))

cat("\n============================================================\n")
cat("DONE\n")
cat("============================================================\n")
