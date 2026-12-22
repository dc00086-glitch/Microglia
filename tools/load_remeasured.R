########################################################################
# LOAD THE RE-MEASURED SHEET, IN MEMORY
#
# Replaces the CONFIG and LOADING sections of the full-pipeline script.
# Nothing is written to disk: the normalising happens in memory and
# leaves `master` ready, so PART 1 of that script runs straight after.
#
# To use it:
#   1. Set csv_path below.
#   2. Run this whole file.
#   3. Paste your pipeline from "# PART 1: HEATMAP" downward, or run it
#      with the CONFIG and LOADING sections deleted.
#
# Everything those two sections defined is defined here: master,
# regions, injury_days, soma_group_keep, fill_limits, the palettes,
# recode_group, meta_cols, drop_cols.
#
# What it fixes, which a plain read.csv would not:
#
#   * tools/batch_from_masks.py writes BARE column names, the way MMPS
#     names them. The pipeline keys its drop list and its metric
#     grouping off sholl_ and skel_ prefixes, so those go back on.
#   * The Sholl pass reports soma_area_um2 as well, which is the same
#     measurement as soma_area. Two copies of one feature carry twice
#     the weight in a PCA, so one goes.
#   * regions and injury_days are taken from the data. The pipeline
#     hard-codes two regions and INTERSECTS their metric lists, so with
#     one region present the heatmap comes out empty rather than
#     failing.
########################################################################

suppressPackageStartupMessages({
  library(dplyr); library(tidyr); library(stringr); library(ggplot2)
})

# PART 1 needs ggh4x for the nested strips and emmeans for the Tukey
# contrasts. They are loaded in the header this file replaces, so they
# have to be loaded here or PART 1 fails on its first facet.
for (pkg in c("ggh4x", "emmeans")) {
  if (!requireNamespace(pkg, quietly = TRUE)) {
    message("installing ", pkg)
    install.packages(pkg)
  }
  suppressPackageStartupMessages(library(pkg, character.only = TRUE))
}

# =====================================================================
# THE ONE THING TO SET
# =====================================================================

csv_path <- "~/Desktop/AllCells.csv"

# =====================================================================
# CONFIG  (the pipeline's own, unchanged except where noted)
# =====================================================================

soma_group_keep <- NULL        # the re-measured sheet has no soma_group
fill_limits <- c(-1.5, 1.5)

phenotype_colors <- c("Ramified" = "#64B5F6", "Reactive" = "#FFB74D",
                      "Amoeboid" = "#AB47BC", "Rod" = "#81C784")
group_colors <- c("Sham" = "#A6A6A6", "Vehicle" = "#C4714A",
                  "NL-1" = "#3D7FA6")
two_group_colors <- c("Vehicle" = "#C4714A", "NL-1" = "#3D7FA6")

recode_group <- function(x) {
  x <- trimws(as.character(x))
  dplyr::case_when(
    grepl("^(v|veh|vehicle)$", x, ignore.case = TRUE) ~ "Vehicle",
    grepl("^(s|sh|sham)$", x, ignore.case = TRUE) ~ "Sham",
    grepl("^nl.?1$", x, ignore.case = TRUE) ~ "NL-1",
    TRUE ~ x)
}

meta_cols <- c("animal_id", "treatment", "group", "day", "Day",
               "image_name", "soma_id", "soma_idx", "area_um2",
               "target_area_um2", "mask_name", "soma_group", "anatomy")

drop_cols <- c("hull_perimeter_px", "hull_area_px",
               "fractal_foreground_pixels", "skel_mask_aspect_ratio",
               "skel_mask_circularity", "skel_mask_perimeter_um",
               "skel_mask_roundness", "polarity_index", "principal_angle",
               "hull_max_span_px", "skel_mask_solidity",
               "sholl_mean_value", "sholl_polynomial_degree",
               "sholl_kurtosis_fit", "sholl_ramification_index_fit",
               # identifiers that happen to be numeric, so they would be
               # treated as morphology by a "numeric and not metadata" rule
               "sholl_centroid_x_px", "sholl_centroid_y_px",
               "centroid_x_px", "centroid_y_px",
               # the spread block, if a newer MMPS run put it here: none
               # of it measures a cell's SHAPE, and spread_group_id is a
               # label, so a PCA loading on it means nothing
               "spread_touching_cells", "spread_shared_area_um2",
               "spread_shared_fraction", "spread_reach_um",
               "spread_group_id", "spread_group_cells",
               "spread_group_span_um")

coloc_drop_cols <- c("ch1_coloc_percent", "ch1_mean_intensity",
                     "ch2_coloc_percent", "ch2_mean_intensity",
                     "n_ch1_signal", "n_ch2_signal", "n_coloc_pixels",
                     "n_mask_pixels", "nearest_neighbor_um", "pearson_r")

drop_cols <- c(drop_cols, coloc_drop_cols)

# =====================================================================
# LOAD
# =====================================================================

cat("\n============================================================\n")
cat("LOADING RE-MEASURED SHEET\n")
cat("============================================================\n")

csv_path <- path.expand(csv_path)
if (!file.exists(csv_path)) {
  stop("Not found: ", csv_path,
       "\nRun tools/batch_from_masks.py first.")
}

master <- read.csv(csv_path, check.names = FALSE, stringsAsFactors = FALSE)
cat(sprintf("read %d rows, %d columns\n", nrow(master), ncol(master)))

# --- the prefixes the pipeline keys off --------------------------------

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

# The Sholl pass reports the soma it used; soma_area is the same thing.
for (cc in c("sholl_soma_area_um2", "soma_area_um2")) {
  if (cc %in% names(master)) master[[cc]] <- NULL
}
# Text identifiers. Harmless to a numeric selector, dropped for clarity.
for (cc in c("mask_file", "cell_name", "skeleton_file", "mask_name",
             "error")) {
  if (cc %in% names(master)) master[[cc]] <- NULL
}

for (col in drop_cols) if (col %in% names(master)) master[[col]] <- NULL

if ("area_um2" %in% names(master) &&
    !"target_area_um2" %in% names(master)) {
  names(master)[names(master) == "area_um2"] <- "target_area_um2"
}

# --- identifiers -------------------------------------------------------

master$animal_id <- gsub("^[Yy]r", "YR", trimws(as.character(master$animal_id)))
master$animal_id <- ifelse(!grepl("^YR", master$animal_id),
                           paste0("YR ", master$animal_id),
                           master$animal_id)
master$animal_id <- gsub("\\s+", " ", master$animal_id)

master$group <- recode_group(
  if ("group" %in% names(master)) master$group else master$treatment)
master$treatment <- master$group

master$day <- as.character(master$day)
master$day[master$group == "Sham"] <- "Sham"

if (!"anatomy" %in% names(master)) stop("No 'anatomy' column.")
master$anatomy <- as.character(master$anatomy)

# One row per cell. batch_from_masks.py already keeps only the largest
# mask, so this is a guard rather than a filter.
if (all(c("image_name", "soma_id") %in% names(master))) {
  before <- nrow(master)
  master <- master %>% distinct(image_name, soma_id, .keep_all = TRUE)
  if (nrow(master) < before) {
    cat(sprintf("\n%d duplicate cell row(s) dropped\n",
                before - nrow(master)))
  }
}

# --- what the pipeline will reach for ----------------------------------

need <- c("animal_id", "group", "day", "anatomy", "image_name", "soma_id",
          "soma_area", "mask_area", "roundness", "eccentricity")
missing <- setdiff(need, names(master))
if (length(missing)) {
  stop("The sheet is missing: ", paste(missing, collapse = ", "))
}

blank <- sum(is.na(master$group) | trimws(master$group) == "")
if (blank > 0) {
  cat(sprintf("\nWARNING: %d cell(s) have no group and cannot be placed\n",
              blank))
  cat("in any comparison. Fix parse_group() in batch_from_masks.py and\n")
  cat("re-run it rather than guessing here. The offending images:\n")
  bad <- unique(master$image_name[is.na(master$group) |
                                    trimws(master$group) == ""])
  for (b in head(bad, 10)) cat("   ", b, "\n")
}

# --- taken from the data, not assumed ----------------------------------

regions <- sort(unique(master$anatomy))
injury_days <- setdiff(sort(unique(master$day)), "Sham")
ord <- c("1", "3", "7", "28")
injury_days <- c(intersect(ord, injury_days), setdiff(injury_days, ord))

cat(sprintf("\nmaster: %d cells, %d columns\n", nrow(master),
            ncol(master)))
cat(sprintf("regions     : %s\n", paste(regions, collapse = ", ")))
cat(sprintf("injury_days : %s\n", paste(injury_days, collapse = ", ")))

cat("\nCells per region / day / group:\n")
print(as.data.frame(master %>%
                      dplyr::count(anatomy, day, group, name = "n_cells") %>%
                      arrange(anatomy, day, group)))

cat("\nAnimals per day / group:\n")
print(as.data.frame(master %>%
                      dplyr::distinct(animal_id, day, group) %>%
                      dplyr::count(day, group, name = "n_animals") %>%
                      arrange(day, group)))

if (length(regions) == 1) {
  cat(sprintf("\nOne region only (%s), so the heatmap's region facet is\n",
              regions))
  cat("a single column. That is the data, not a fault.\n")
}

metric_n <- master %>% dplyr::select(where(is.numeric)) %>%
  dplyr::select(-dplyr::any_of(meta_cols)) %>% ncol()
cat(sprintf("\nmetrics the pipeline will see: %d\n", metric_n))

cat("\n============================================================\n")
cat("READY. Nothing was written to disk.\n")
cat("Run your pipeline from 'PART 1: HEATMAP' down.\n")
cat("============================================================\n")

# ======================================================================
# PASTE YOUR PIPELINE FROM "# PART 1: HEATMAP" BELOW THIS LINE
# ======================================================================
