########################################################################
# Turn a re-measured mask sheet into the master-sheet shape
#
# tools/batch_from_masks.py writes BARE column names, the way MMPS names
# them. The full-pipeline script was written against a Fiji-era merge,
# where the Sholl block carried a sholl_ prefix and the mask descriptors
# that came in beside the skeleton carried skel_. Its drop_cols and its
# metric grouping both key off those prefixes.
#
# Rather than edit 900 lines of a script that already works, this puts
# the prefixes back. Run it once, then change ONE line in that script:
#
#     master_path <- "~/Desktop/AllCells_master.csv"
#
# Usage:
#   Rscript tools/make_master_from_remeasured.R \
#       ~/Desktop/AllCells.csv ~/Desktop/AllCells_master.csv
#
# or set the two paths below and source it.
########################################################################

args <- commandArgs(trailingOnly = TRUE)
in_path  <- if (length(args) >= 1) args[1] else "~/Desktop/AllCells.csv"
out_path <- if (length(args) >= 2) args[2] else "~/Desktop/AllCells_master.csv"

in_path  <- path.expand(in_path)
out_path <- path.expand(out_path)

if (!file.exists(in_path)) {
  stop("Not found: ", in_path,
       "\nRun tools/batch_from_masks.py first.")
}

d <- read.csv(in_path, check.names = FALSE, stringsAsFactors = FALSE)
cat(sprintf("read %d rows, %d columns from %s\n",
            nrow(d), ncol(d), basename(in_path)))

# --- the Sholl block, exactly SHOLL_COLS from mmps_ij/runner.py -------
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

# --- the mask descriptors that rode in beside the skeleton -----------
# NOT mask_area: the pipeline's classifier and its simple-metric block
# both want a bare mask_area, and that is the shape block's own column.
skel_cols <- c("mask_area_um2", "mask_perimeter_um", "mask_circularity",
               "mask_aspect_ratio", "mask_roundness", "mask_solidity")

prefix <- function(df, cols, pre) {
  hit <- intersect(cols, names(df))
  if (length(hit) == 0) return(df)
  names(df)[match(hit, names(df))] <- paste0(pre, hit)
  cat(sprintf("  %s : %d column(s)\n", pre, length(hit)))
  df
}

cat("prefixes restored\n")
d <- prefix(d, sholl_cols, "sholl_")
d <- prefix(d, skel_cols, "skel_")

# soma_area_um2 comes from the Sholl pass and is the same measurement as
# soma_area. Keeping both would put a duplicate into the PCA, where two
# copies of one feature carry twice the weight they should.
if ("sholl_soma_area_um2" %in% names(d)) d$sholl_soma_area_um2 <- NULL
if ("soma_area_um2" %in% names(d)) d$soma_area_um2 <- NULL

# Columns that identify a file rather than measure a cell. The pipeline
# selects numeric columns, so text ones are harmless, but centroid_x_px
# and centroid_y_px are numeric and would be treated as morphology.
for (cc in c("mask_file", "cell_name", "skeleton_file", "mask_name",
             "centroid_x_px", "centroid_y_px", "sholl_centroid_x_px",
             "sholl_centroid_y_px", "error")) {
  if (cc %in% names(d)) d[[cc]] <- NULL
}

# --- what the pipeline needs to exist --------------------------------
need <- c("animal_id", "group", "day", "anatomy", "image_name", "soma_id",
          "target_area_um2", "soma_area", "mask_area", "roundness",
          "eccentricity")
missing <- setdiff(need, names(d))
if (length(missing) > 0) {
  stop("The sheet is missing: ", paste(missing, collapse = ", "))
}

if (!"treatment" %in% names(d)) d$treatment <- d$group

blank <- sum(is.na(d$group) | trimws(d$group) == "")
if (blank > 0) {
  cat(sprintf("\nWARNING: %d row(s) have no group. Those cells cannot be\n",
              blank))
  cat("placed in any comparison. Fix parse_group() in batch_from_masks.py\n")
  cat("and re-run it, rather than guessing here.\n")
}

cat("\ncells per day and group:\n")
print(as.data.frame(table(day = d$day, group = d$group)))

write.csv(d, out_path, row.names = FALSE)
cat(sprintf("\nwrote %d rows, %d columns to %s\n",
            nrow(d), ncol(d), out_path))
cat("\nNow set this in the full-pipeline script:\n")
cat(sprintf('  master_path <- "%s"\n', out_path))

# The pipeline hard-codes two regions and intersects their metric lists.
# With only one region present the other side of that intersect is empty,
# which empties the heatmap rather than failing loudly.
present <- sort(unique(as.character(d$anatomy)))
cat(sprintf('  regions     <- %s\n',
            if (length(present) == 1) sprintf('"%s"', present)
            else sprintf('c(%s)',
                         paste(sprintf('"%s"', present), collapse = ", "))))

days_present <- setdiff(sort(unique(as.character(d$day))), "Sham")
ord <- c("1", "3", "7", "28")
days_present <- c(intersect(ord, days_present), setdiff(days_present, ord))
cat(sprintf('  injury_days <- c(%s)\n',
            paste(sprintf('"%s"', days_present), collapse = ", ")))

cat("\nThose three lines are the only edits. Everything from PART 1\n")
cat("onward runs unchanged.\n")
if (length(present) == 1) {
  cat("\nNote: only one region here, so the heatmap's Cortex/Ventricles\n")
  cat("facet collapses to one column. That is the data, not a fault.\n")
}
