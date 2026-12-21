########################################################################
# WHICH STAGE CHANGES THE ANSWER?
#
# Three runs over the same day-1 images:
#
#   Manual      cells picked, outlined and sized by hand
#   Semi        cells picked BY HAND, every stage after that automatic
#   Automatic   every stage automatic
#
# Semi shares its CELLS with Manual and its DOWNSTREAM with Automatic, so
# it splits the gap in two and says how much of it each stage owns:
#
#   Manual -> Semi        automatic outlining, growth and sizing
#   Semi   -> Automatic   automatic cell picking
#
# If Semi lands on top of Manual, the picker is the whole problem and
# everything after it is sound. If it lands halfway, both contribute.
#
# Manual and Semi were given the same hand-picked somas, so every manual
# cell SHOULD appear in Semi. Any that does not was dropped by a later
# automatic stage, and that count is reported on its own: it is the
# clearest single number about what the downstream gates throw away.
#
#   Rscript tools/compare_three_ways.R
########################################################################

suppressPackageStartupMessages({ library(dplyr); library(tidyr) })

# =====================================================================
# CONFIG
# =====================================================================

paths <- c(
  Manual    = "/Users/dc00086/Desktop/MMPS Test/Output Manual/MicrogliaMorphologyResults.csv",
  Semi      = "/Users/dc00086/Desktop/MMPS Test/Output Manual Soma Auto Rest/MicrogliaMorphologyResults.csv",
  Automatic = "/Users/dc00086/Desktop/MMPS Test/Output Auto/MicrogliaMorphologyResults.csv")

METHODS    <- names(paths)
pixel_size <- 0.104
match_um   <- 5.0     # two cells are the same cell within this distance
out_dir    <- "~/Desktop/AutoVsManual"

dir.create(path.expand(out_dir), showWarnings = FALSE, recursive = TRUE)

# =====================================================================
# HELPERS
# =====================================================================

say  <- function(...) cat(sprintf(...), "\n", sep = "")
rule <- function(t) cat("\n", strrep("=", 70), "\n", t, "\n",
                        strrep("=", 70), "\n", sep = "")

# count() is masked by matrixStats in a session that has already run the
# main analysis, and the error it then gives names the type, not the
# function, so it reads like bad data. Everything below is namespaced.
.where <- tryCatch(environmentName(environment(get("count"))),
                   error = function(e) "")
if (!.where %in% c("dplyr", "")) {
  cat(sprintf("note: count() currently comes from %s, not dplyr\n", .where))
}

fix_animal <- function(x) {
  x <- gsub("^[Yy]r", "YR", trimws(as.character(x)))
  x <- ifelse(!grepl("^YR", x), paste0("YR ", x), x)
  gsub("\\s+", " ", x)
}

recode_group <- function(x) {
  x <- trimws(as.character(x))
  dplyr::case_when(
    grepl("^(v|veh|vehicle)$", x, ignore.case = TRUE) ~ "Vehicle",
    grepl("^(s|sh|sham)$", x, ignore.case = TRUE) ~ "Sham",
    grepl("^nl.?1$", x, ignore.case = TRUE) ~ "NL-1",
    TRUE ~ x)
}

hedges_g <- function(x, y) {
  x <- x[is.finite(x)]; y <- y[is.finite(y)]
  nx <- length(x); ny <- length(y)
  if (nx < 2 || ny < 2) return(NA_real_)
  sp <- sqrt(((nx - 1) * var(x) + (ny - 1) * var(y)) / (nx + ny - 2))
  if (!is.finite(sp) || sp == 0) return(NA_real_)
  d <- (mean(x) - mean(y)) / sp
  d * (1 - 3 / (4 * (nx + ny) - 9))
}

stars_of <- function(p) dplyr::case_when(
  is.na(p) ~ "", p < .001 ~ "***", p < .01 ~ "**", p < .05 ~ "*", TRUE ~ "")

anova_p <- function(value, grp) {
  ok <- is.finite(value) & !is.na(grp)
  value <- value[ok]; grp <- factor(grp[ok])
  if (nlevels(grp) < 2 || length(value) < 4) return(NA_real_)
  if (any(table(grp) < 2)) return(NA_real_)
  out <- tryCatch(summary(aov(value ~ grp))[[1]][["Pr(>F)"]][1],
                  error = function(e) NA_real_)
  if (is.null(out)) NA_real_ else out
}

RESULTS <- list()
keep_result <- function(name, df, note = NULL) {
  RESULTS[[name]] <<- list(df = as.data.frame(df), note = note)
  invisible(df)
}

# =====================================================================
# LOAD
# =====================================================================

rule("LOADING")

for (p in paths) if (!file.exists(p)) stop("Not found: ", p)

load_one <- function(path, label) {
  d <- utils::read.csv(path, check.names = FALSE, stringsAsFactors = FALSE)
  d <- d[, !duplicated(names(d)), drop = FALSE]   # duplicate headers -> lists
  d$animal_id <- fix_animal(d$animal_id)
  gcol <- if ("group" %in% names(d)) d$group else d$treatment
  d$group <- recode_group(gcol)
  d$method <- label
  d
}

raw <- lapply(METHODS, function(m) load_one(paths[[m]], m))
names(raw) <- METHODS
for (m in METHODS) say("%-10s %d rows, %d columns", m, nrow(raw[[m]]),
                       ncol(raw[[m]]))

# All three come from the same app, so the columns are the same names.
# Compare only the ones every file actually has and that are numeric
# everywhere -- a column that read as text in one file would otherwise
# drop out silently halfway through.
meta_cols <- c("animal_id", "treatment", "group", "day", "Day", "image_name",
               "soma_id", "soma_idx", "area_um2", "target_area_um2",
               "mask_name", "soma_group", "anatomy", "pixel_size", "method")
common <- Reduce(intersect, lapply(raw, names))
metrics <- setdiff(common, meta_cols)
metrics <- metrics[vapply(metrics, function(m)
  all(vapply(raw, function(d) is.numeric(d[[m]]), logical(1))), logical(1))]
say("metrics compared: %d", length(metrics))

animals <- Reduce(intersect, lapply(raw, function(d) unique(d$animal_id)))
say("animals in all three files: %d", length(animals))
if (length(animals) == 0) stop("No animal_id appears in all three files.")

# One row per cell: the largest mask kept for it, as the main comparison
# does, so "a cell" means the same thing under every method.
largest_mask <- function(d) {
  if (!all(c("image_name", "soma_id", "target_area_um2") %in% names(d))) return(d)
  as.data.frame(d %>% dplyr::group_by(image_name, soma_id) %>%
    dplyr::slice_max(target_area_um2, n = 1, with_ties = FALSE) %>%
    dplyr::ungroup())
}

parse_rc <- function(id) {
  m <- regmatches(id, regexec("^soma_(-?[0-9]+)_(-?[0-9]+)$", id))
  pick <- function(k) vapply(m, function(v)
    if (length(v) == 3) as.numeric(v[k]) else NA_real_, numeric(1))
  list(r = pick(2), c = pick(3))
}

D <- list()
for (m in METHODS) {
  d <- raw[[m]][raw[[m]]$animal_id %in% animals, , drop = FALSE]
  d <- largest_mask(d)
  rc <- parse_rc(d$soma_id)
  d$.r <- rc$r; d$.c <- rc$c
  d$.id <- seq_len(nrow(d))
  D[[m]] <- d
  say("%-10s %d cells kept", m, nrow(d))
}

cells <- dplyr::bind_rows(lapply(METHODS, function(m)
  D[[m]][, c("animal_id", "group", "image_name", "soma_id", "method", metrics)]))
cells$method <- factor(cells$method, levels = METHODS)

# =====================================================================
# A  HOW MANY CELLS, AND ARE THEY THE SAME ONES
# =====================================================================

rule("A  CELLS FOUND")

per_animal <- as.data.frame(cells %>%
  dplyr::count(method, group, animal_id, name = "cells") %>%
  tidyr::pivot_wider(names_from = method, values_from = cells,
                     values_fill = 0L) %>%
  dplyr::arrange(dplyr::desc(group), animal_id))
keep_result("01_cells_per_animal", per_animal,
            "Cells reaching the results file under each method.")

per_image <- as.data.frame(cells %>%
  dplyr::count(image_name, method, name = "cells") %>%
  tidyr::pivot_wider(names_from = method, values_from = cells,
                     values_fill = 0L) %>%
  dplyr::left_join(unique(cells[, c("image_name", "animal_id", "group")]),
                   by = "image_name") %>%
  dplyr::arrange(dplyr::desc(group), animal_id, image_name))
keep_result("02_cells_per_image", per_image, NULL)

# --- pair the cells, every combination -------------------------------
# Greedy nearest-neighbour inside each image, the same rule the two-way
# comparison uses, so the matched counts here mean what they do there.
match_pairs <- function(A, B) {
  tol <- match_um / pixel_size
  out <- list()
  for (img in intersect(unique(A$image_name), unique(B$image_name))) {
    a <- A[A$image_name == img & !is.na(A$.r), ]
    b <- B[B$image_name == img & !is.na(B$.r), ]
    if (nrow(a) == 0 || nrow(b) == 0) next
    M <- sqrt(outer(a$.r, b$.r, "-")^2 + outer(a$.c, b$.c, "-")^2)
    repeat {
      if (all(!is.finite(M)) || min(M, na.rm = TRUE) > tol) break
      ij <- which(M == min(M, na.rm = TRUE), arr.ind = TRUE)[1, ]
      out[[length(out) + 1]] <- data.frame(
        image_name = img, a_row = a$.id[ij[1]], b_row = b$.id[ij[2]],
        dist_um = M[ij[1], ij[2]] * pixel_size, stringsAsFactors = FALSE)
      M[ij[1], ] <- Inf; M[, ij[2]] <- Inf
    }
  }
  if (length(out) == 0) return(NULL)
  dplyr::bind_rows(out)
}

PAIRS <- list()
combos <- list(c("Manual", "Semi"), c("Manual", "Automatic"),
               c("Semi", "Automatic"))
ovl <- list()
for (cb in combos) {
  key <- paste(cb, collapse = " vs ")
  pr <- match_pairs(D[[cb[1]]], D[[cb[2]]])
  PAIRS[[key]] <- pr
  n <- if (is.null(pr)) 0L else nrow(pr)
  ovl[[length(ovl) + 1]] <- data.frame(
    comparison = key, cells_a = nrow(D[[cb[1]]]), cells_b = nrow(D[[cb[2]]]),
    matched = n,
    pct_of_a = round(100 * n / max(nrow(D[[cb[1]]]), 1), 1),
    pct_of_b = round(100 * n / max(nrow(D[[cb[2]]]), 1), 1),
    stringsAsFactors = FALSE)
  say("%-24s %d matched", key, n)
}
keep_result("03_cell_overlap", dplyr::bind_rows(ovl),
            paste("Manual and Semi were handed the SAME picked somas, so",
                  "pct_of_a there is the share of hand-picked cells that",
                  "survived the automatic stages after picking. Anything",
                  "short of 100% was dropped by a later gate."))

# --- which hand-picked cells the automatic stages dropped -------------
lost <- NULL
pr_ms <- PAIRS[["Manual vs Semi"]]
if (!is.null(pr_ms)) {
  kept <- D$Manual$.id %in% pr_ms$a_row
  lost_rows <- D$Manual[!kept, , drop = FALSE]
  say("hand-picked cells missing from the Semi run: %d of %d",
      nrow(lost_rows), nrow(D$Manual))
  if (nrow(lost_rows) > 0) {
    want <- intersect(c("mask_area_um2", "soma_area", "num_branches",
                        "total_skeleton_length_um", "mask_circularity"),
                      metrics)
    kept_rows <- D$Manual[kept, , drop = FALSE]
    lost <- dplyr::bind_rows(lapply(want, function(m) {
      a <- suppressWarnings(as.numeric(kept_rows[[m]]))
      b <- suppressWarnings(as.numeric(lost_rows[[m]]))
      a <- a[is.finite(a)]; b <- b[is.finite(b)]
      if (length(a) < 3 || length(b) < 3) return(NULL)
      data.frame(metric = m, n_kept = length(a), n_dropped = length(b),
                 mean_kept = round(mean(a), 3),
                 mean_dropped = round(mean(b), 3),
                 dropped_over_kept = round(mean(b) / mean(a), 3),
                 p = round(tryCatch(stats::t.test(a, b)$p.value,
                                    error = function(e) NA_real_), 4),
                 stringsAsFactors = FALSE)
    }))
    if (!is.null(lost) && nrow(lost) > 0) {
      lost$star <- stars_of(lost$p)
      keep_result("04_handpicked_cells_the_auto_stages_dropped", lost,
                  paste("Hand-picked cells that did NOT survive the",
                        "automatic outlining/growth/sizing, measured as the",
                        "manual run measured them. Above 1 means the stages",
                        "are discarding the BIGGER cells."))
    }
    show <- intersect(c("mask_area_um2", "num_branches", "mask_circularity"),
                      metrics)
    if (length(show) > 0) {
      ord <- if ("mask_area_um2" %in% show)
        order(-suppressWarnings(as.numeric(lost_rows[["mask_area_um2"]])))
      else seq_len(nrow(lost_rows))
      keep_result("04b_dropped_cell_list",
                  utils::head(lost_rows[ord, c("image_name", "soma_id",
                                               "group", show)], 40),
                  "Largest first. Open a few in MMPS to see what was rejected.")
    }
  }
}

# =====================================================================
# B  THE SAME CELL, MEASURED UNDER TWO METHODS
# =====================================================================

rule("B  THE SAME CELL, TWO WAYS")

paired_tbl <- dplyr::bind_rows(lapply(names(PAIRS), function(key) {
  pr <- PAIRS[[key]]
  if (is.null(pr) || nrow(pr) < 5) return(NULL)
  cb <- strsplit(key, " vs ")[[1]]
  A <- D[[cb[1]]][pr$a_row, , drop = FALSE]
  B <- D[[cb[2]]][pr$b_row, , drop = FALSE]
  rows <- dplyr::bind_rows(lapply(metrics, function(m) {
    x <- suppressWarnings(as.numeric(A[[m]]))
    y <- suppressWarnings(as.numeric(B[[m]]))
    ok <- is.finite(x) & is.finite(y)
    if (sum(ok) < 5) return(NULL)
    x <- x[ok]; y <- y[ok]
    rel <- ifelse(abs(x) > .Machine$double.eps, abs(y - x) / abs(x), NA_real_)
    data.frame(comparison = key, metric = m, n = length(x),
               r = round(suppressWarnings(cor(x, y)), 4),
               fold = round(mean(y) / mean(x), 4),
               median_abs_pct = round(100 * median(rel, na.rm = TRUE), 2),
               stringsAsFactors = FALSE)
  }))
  rows
}))

if (!is.null(paired_tbl) && nrow(paired_tbl) > 0) {
  keep_result("05_same_cell_agreement_summary",
              as.data.frame(paired_tbl %>% dplyr::group_by(comparison) %>%
                dplyr::summarise(
                  metrics = dplyr::n(),
                  median_r = round(median(r, na.rm = TRUE), 3),
                  median_pct_apart = round(median(median_abs_pct,
                                                  na.rm = TRUE), 2),
                  metrics_over_20pct_apart =
                    sum(abs(log(pmax(fold, 1e-9))) > log(1.2), na.rm = TRUE),
                  .groups = "drop")),
              paste("Cells both methods call the same cell. A high r with a",
                    "small percentage means the two are the same ruler."))
  keep_result("05b_same_cell_agreement_by_metric",
              as.data.frame(paired_tbl %>%
                              dplyr::arrange(comparison,
                                             dplyr::desc(median_abs_pct))),
              NULL)
}

# =====================================================================
# C  THE TREATMENT EFFECT UNDER EACH METHOD
# =====================================================================

rule("C  TREATMENT EFFECT, METHOD BY METHOD")

# Per animal first: cells within an animal are not independent, and the
# treatment was given to animals, not cells.
animal <- as.data.frame(cells %>%
  dplyr::group_by(method, animal_id, group) %>%
  dplyr::summarise(dplyr::across(dplyr::all_of(metrics),
                                 ~mean(.x, na.rm = TRUE)), .groups = "drop"))

eff <- dplyr::bind_rows(lapply(metrics, function(m) {
  dplyr::bind_rows(lapply(METHODS, function(meth) {
    d <- animal[animal$method == meth, ]
    v <- suppressWarnings(as.numeric(d[[m]]))
    nl <- v[d$group == "NL-1"]; ve <- v[d$group == "Vehicle"]
    data.frame(metric = m, method = meth,
               g_nl1_veh = round(hedges_g(nl, ve), 4),
               p = round(anova_p(v, d$group), 4),
               mean_veh = round(mean(ve[is.finite(ve)]), 4),
               mean_nl1 = round(mean(nl[is.finite(nl)]), 4),
               stringsAsFactors = FALSE)
  }))
}))
eff$star <- stars_of(eff$p)
keep_result("06_treatment_effect_by_method", eff,
            "One-way ANOVA on treatment, within each method.")

g_wide <- as.data.frame(eff %>%
  dplyr::select(metric, method, g_nl1_veh) %>%
  tidyr::pivot_wider(names_from = method, values_from = g_nl1_veh))
keep_result("06b_effect_size_side_by_side", g_wide,
            "Hedges' g for NL-1 vs Vehicle. Columns that track each other mean the methods tell the same story.")

# --- how closely does each method track Manual? ----------------------
agree <- dplyr::bind_rows(lapply(setdiff(METHODS, "Manual"), function(meth) {
  ok <- is.finite(g_wide$Manual) & is.finite(g_wide[[meth]])
  if (sum(ok) < 3) return(NULL)
  a <- g_wide$Manual[ok]; b <- g_wide[[meth]][ok]
  data.frame(method = meth, metrics = sum(ok),
             pearson_r = round(cor(a, b), 3),
             median_abs_diff_in_g = round(median(abs(a - b)), 3),
             sign_flips = sum(sign(a) != sign(b)),
             stringsAsFactors = FALSE)
}))
keep_result("07_agreement_with_manual", agree,
            paste("Each method's NL-1 vs Vehicle effects against the manual",
                  "run's. Semi keeps the hand-picked cells, so the distance",
                  "left between Semi and Manual belongs to the automatic",
                  "stages AFTER picking; the extra distance from Semi to",
                  "Automatic belongs to the picker."))

# --- how many metrics differ between methods, within a treatment -----
within <- dplyr::bind_rows(lapply(metrics, function(m) {
  dplyr::bind_rows(lapply(c("Vehicle", "NL-1"), function(g) {
    dplyr::bind_rows(lapply(list(c("Manual", "Semi"),
                                 c("Manual", "Automatic"),
                                 c("Semi", "Automatic")), function(cb) {
      d <- animal[animal$group == g & animal$method %in% cb, ]
      v <- suppressWarnings(as.numeric(d[[m]]))
      if (sum(is.finite(v)) < 4) return(NULL)
      a <- v[d$method == cb[1]]; b <- v[d$method == cb[2]]
      data.frame(metric = m, group = g,
                 comparison = paste(cb, collapse = " vs "),
                 fold = round(mean(b[is.finite(b)]) /
                                mean(a[is.finite(a)]), 3),
                 p = round(anova_p(v, d$method), 4),
                 stringsAsFactors = FALSE)
    }))
  }))
}))
if (!is.null(within) && nrow(within) > 0) {
  within$star <- stars_of(within$p)
  keep_result("08_method_differences_within_treatment",
              as.data.frame(within %>% dplyr::arrange(p)), NULL)
  keep_result("08b_method_differences_summary",
              as.data.frame(within %>% dplyr::group_by(comparison, group) %>%
                dplyr::summarise(metrics = dplyr::n(),
                                 differ_p_lt_0.05 = sum(p < 0.05,
                                                        na.rm = TRUE),
                                 .groups = "drop")),
              "How many metrics the two methods disagree on inside one treatment group.")
}

# =====================================================================
# RESULTS
# =====================================================================

rule("RESULTS")

for (nm in sort(names(RESULTS))) {
  r <- RESULTS[[nm]]
  cat("\n---- ", nm, " ", strrep("-", max(0, 56 - nchar(nm))), "\n", sep = "")
  if (!is.null(r$note)) cat(r$note, "\n", sep = "")
  print(r$df, row.names = FALSE)
  utils::write.csv(r$df, file.path(path.expand(out_dir),
                                   paste0("3way_", nm, ".csv")),
                   row.names = FALSE)
}

rule("VERDICT")

say("cells reaching the results file:")
for (m in METHODS) say("  %-10s %d", m, nrow(D[[m]]))
say("")

if (!is.null(PAIRS[["Manual vs Semi"]])) {
  n <- nrow(PAIRS[["Manual vs Semi"]])
  say("Manual and Semi were given the SAME hand-picked somas.")
  say("  %d of %d hand-picked cells survived the automatic stages (%.0f%%)",
      n, nrow(D$Manual), 100 * n / max(nrow(D$Manual), 1))
  say("  Whatever did not survive was dropped after picking, by the")
  say("  outlining, growth or sizing gates -- not by the picker.")
  say("")
}

if (!is.null(agree) && nrow(agree) > 0) {
  say("agreement with the manual run, on NL-1 vs Vehicle effect sizes:")
  for (i in seq_len(nrow(agree))) {
    say("  %-10s r %.2f, %d sign flips, median |delta g| %.2f",
        agree$method[i], agree$pearson_r[i], agree$sign_flips[i],
        agree$median_abs_diff_in_g[i])
  }
  r_semi <- agree$pearson_r[agree$method == "Semi"]
  r_auto <- agree$pearson_r[agree$method == "Automatic"]
  if (length(r_semi) == 1 && length(r_auto) == 1) {
    say("")
    if (r_semi > 0.9 && r_semi - r_auto > 0.15) {
      say("  Semi tracks the manual run closely and Automatic does not, so")
      say("  the stages after picking are sound and the CELL PICKER owns")
      say("  the disagreement. Fix the picker and the rest follows.")
    } else if (r_semi - r_auto > 0.15) {
      say("  Hand-picking the cells recovers most of the agreement, so the")
      say("  picker owns most of the disagreement -- but Semi is still")
      say("  short of the manual run, so the later stages own some of it.")
    } else if (r_semi < 0.7) {
      say("  Hand-picking the cells does NOT recover the agreement, so the")
      say("  picker is not the main problem. The automatic outlining,")
      say("  growth or sizing is changing the answer on cells that were")
      say("  chosen by hand.")
    } else {
      say("  Semi and Automatic track the manual run about equally well, so")
      say("  the picker is not what separates them. Look at the stages")
      say("  after picking.")
    }
  }
}

say("")
say("every table above is also a CSV in %s", path.expand(out_dir))

rule("DONE")
