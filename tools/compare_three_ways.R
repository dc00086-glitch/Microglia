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

MMPS_ROOT <- "/Users/dc00086/Desktop/MMPS Test"

# A rerun normally goes in a NEW folder beside the old one, which would make
# this an edit every single time and a silent mistake whenever the edit was
# forgotten. So take the most recently written results file from any folder
# here whose name says it was a hand-picked soma run -- and print which file
# that was, with its date, so the choice is never a guess.
newest_results <- function(root, pattern, fallback) {
  hits <- list.files(root, pattern = "^MicrogliaMorphologyResults\\.csv$",
                     recursive = TRUE, full.names = TRUE)
  hits <- hits[grepl(pattern, dirname(hits), ignore.case = TRUE)]
  if (length(hits) == 0) return(fallback)
  hits[order(file.mtime(hits), decreasing = TRUE)][1]
}

# MMPS now writes the sheets an analysis reads into a RESULTS folder inside
# the output folder. Older runs have them loose in the output folder, so
# look in both and take whichever is there.
results_in <- function(folder) {
  inside <- file.path(folder, "RESULTS", "MicrogliaMorphologyResults.csv")
  if (file.exists(inside)) return(inside)
  file.path(folder, "MicrogliaMorphologyResults.csv")
}

paths <- c(
  Manual    = results_in(file.path(MMPS_ROOT, "Output Manual")),
  Semi      = newest_results(
    MMPS_ROOT, "manual soma",
    results_in(file.path(MMPS_ROOT, "Output Manual Soma Auto Rest"))),
  Automatic = results_in(file.path(MMPS_ROOT, "Output Auto")))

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
  # The cluster spread job used to call avg_centroid_distance "cell_spread",
  # which is a different measurement entirely -- cell spread is about masks
  # that touch, not about one cell's own extremities. Map the mislabelled
  # column back onto the metric it actually holds, so an older export lines
  # up instead of looking like a column the other files lack.
  if ("cell_spread" %in% names(d) &&
      !"avg_centroid_distance" %in% names(d)) {
    names(d)[names(d) == "cell_spread"] <- "avg_centroid_distance"
  }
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
say("")
for (m in METHODS) say("%-10s %s  (written %s)", m,
                       sub(paste0("^", MMPS_ROOT, "/"), "", paths[[m]]),
                       format(file.mtime(paths[[m]]), "%Y-%m-%d %H:%M"))

# --- how many cells were THERE, not how many survived ----------------
# A count off the results file counts the cells that got through sizing.
# MMPS writes soma_counts.csv beside it with the cells that were marked,
# so where that file exists the two can be shown together and the loss is
# not left to be inferred from a row count.
survival <- dplyr::bind_rows(lapply(METHODS, function(m) {
  f <- file.path(dirname(paths[[m]]), "soma_counts.csv")
  if (!file.exists(f)) return(NULL)
  d <- utils::read.csv(f, stringsAsFactors = FALSE)
  if (!all(c("somas_marked", "cells_measured") %in% names(d))) return(NULL)
  dplyr::bind_rows(lapply(c("Vehicle", "NL-1", "ALL"), function(g) {
    s <- if (g == "ALL") d else d[d$treatment == g, , drop = FALSE]
    if (nrow(s) == 0) return(NULL)
    mk <- sum(s$somas_marked); me <- sum(s$cells_measured)
    data.frame(method = m, group = g, marked = mk, measured = me,
               lost = mk - me,
               pct_lost = round(100 * (mk - me) / max(mk, 1), 1),
               stringsAsFactors = FALSE)
  }))
}))
if (!is.null(survival) && nrow(survival) > 0) {
  keep_result("00_cells_marked_vs_measured", survival,
              paste("From soma_counts.csv, where the run wrote one. A count",
                    "taken from the results file is the `measured` column;",
                    "`marked` is how many cells were there. A loss that falls",
                    "unevenly between the groups moves the group means on its",
                    "own, whatever the measurements then say."))
  say("")
  for (i in seq_len(nrow(survival))) {
    if (survival$group[i] != "ALL") next
    say("%-10s %d of %d marked cells measured (%.0f%% lost)",
        survival$method[i], survival$measured[i], survival$marked[i],
        survival$pct_lost[i])
  }
}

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

# --- does the automatic mask fall short MORE on big cells? ------------
# A group can come out low for two unrelated reasons: cells missing from
# it, or the cells it has measured small. The missing cells are easy to
# over-blame -- losing a seventh of a group whose lost cells are 7% bigger
# than its kept ones moves the mean by about 1%, not by the 7% seen here.
# So ask the other question directly: on the cells both runs found, does
# the ratio depend on how big the cell is? If it does, a group holding
# bigger cells comes out low without a single cell going missing, and no
# amount of fixing the drop-out will touch it.
size_bias <- NULL
if (!is.null(PAIRS[["Manual vs Semi"]]) && "mask_area_um2" %in% metrics) {
  pr <- PAIRS[["Manual vs Semi"]]
  A <- D$Manual[pr$a_row, , drop = FALSE]
  B <- D$Semi[pr$b_row, , drop = FALSE]
  x <- suppressWarnings(as.numeric(A[["mask_area_um2"]]))
  y <- suppressWarnings(as.numeric(B[["mask_area_um2"]]))
  g <- as.character(A$group)
  ok <- is.finite(x) & is.finite(y) & x > 0 & y > 0
  x <- x[ok]; y <- y[ok]; g <- g[ok]
  if (length(x) >= 20) {
    br <- unique(stats::quantile(x, c(0, .25, .5, .75, 1), na.rm = TRUE))
    if (length(br) >= 3) {
      bin <- cut(x, br, include.lowest = TRUE)
      rows <- lapply(levels(bin), function(b) {
        k <- which(bin == b)
        if (length(k) < 3) return(NULL)
        data.frame(manual_mask_area = b, n = length(k),
                   mean_manual = round(mean(x[k]), 1),
                   mean_semi = round(mean(y[k]), 1),
                   semi_over_manual = round(mean(y[k]) / mean(x[k]), 3),
                   pct_vehicle = round(100 * mean(g[k] == "Vehicle")),
                   stringsAsFactors = FALSE)
      })
      size_bias <- dplyr::bind_rows(Filter(Negate(is.null), rows))
    }
    # Split by the flag the run itself wrote. A cell the model was sure
    # about and one it only guessed at are different evidence: if the
    # compression lives in the guesses, reviewing them fixes it and the
    # model is sound; if it is in the confident ones too, the model is
    # picking middling sizes whatever it is looking at.
    if ("size_unreviewed" %in% names(B)) {
      # Say what the column actually holds before bucketing it. This table
      # reported 117 confident and nothing else from a file carrying 46
      # flagged cells, and with only the buckets printed there was no way
      # to see that the counts did not add up.
      .raw <- trimws(as.character(B[["size_unreviewed"]]))[ok]
      .raw[is.na(.raw) | .raw == ""] <- "(blank)"
      say("")
      say("size_unreviewed as read, over the %d matched cells:", length(.raw))
      for (v in sort(unique(.raw))) {
        say("  %-22s %d", v, sum(.raw == v))
      }
      fl <- tolower(.raw)
      fl[fl %in% c("(blank)", "na", "false", "0")] <- "confident"
      # Older runs wrote a bare yes; newer ones say which rule stood in.
      fl[fl %in% c("yes", "true", "1")] <- "guessed"
      by_f <- dplyr::bind_rows(lapply(unique(fl), function(ff) {
        k <- fl == ff
        # A group too small to mean anything is still worth naming, or the
        # table silently covers fewer cells than it appears to.
        if (sum(k) < 5) {
          return(data.frame(sized = ff, n = sum(k),
                            ratio_small_cells = NA_real_,
                            ratio_big_cells = NA_real_,
                            stringsAsFactors = FALSE))
        }
        big <- x[k] > stats::median(x)
        data.frame(sized = ff, n = sum(k),
                   ratio_small_cells = round(
                     mean(y[k][!big]) / mean(x[k][!big]), 3),
                   ratio_big_cells = round(
                     mean(y[k][big]) / mean(x[k][big]), 3),
                   stringsAsFactors = FALSE)
      }))
      if (!is.null(by_f) && nrow(by_f) > 0) {
        keep_result("05d_shortfall_by_how_the_size_was_chosen", by_f,
                    paste("Split by the size_unreviewed flag the run wrote.",
                          "If the big-cell shortfall is only in the guessed",
                          "rows, reviewing them removes it. If the confident",
                          "rows are just as short, the sizing model itself",
                          "is choosing middling masks."))
      }
    }
    r_fit <- suppressWarnings(stats::cor(x, y / x, method = "spearman"))
    by_g <- dplyr::bind_rows(lapply(unique(g), function(gg) {
      k <- g == gg
      if (sum(k) < 5) return(NULL)
      data.frame(manual_mask_area = paste("ALL -", gg), n = sum(k),
                 mean_manual = round(mean(x[k]), 1),
                 mean_semi = round(mean(y[k]), 1),
                 semi_over_manual = round(mean(y[k]) / mean(x[k]), 3),
                 pct_vehicle = ifelse(gg == "Vehicle", 100, 0),
                 stringsAsFactors = FALSE)
    }))
    size_bias <- dplyr::bind_rows(size_bias, by_g)
    if (!is.null(size_bias) && nrow(size_bias) > 0) {
      keep_result("05c_mask_shortfall_by_cell_size", size_bias,
                  sprintf(paste("Cells both the manual and semi-automatic",
                                "runs found, in quartiles of the size the",
                                "MANUAL run measured. semi_over_manual",
                                "falling as the cells get bigger means the",
                                "automatic mask under-reaches on big cells,",
                                "and any group holding more big cells then",
                                "comes out low with no cell missing.",
                                "Spearman of size against ratio: %.3f."),
                          r_fit))
      say("")
      say("mask shortfall against cell size (Spearman %.3f):", r_fit)
      for (i in seq_len(nrow(size_bias))) {
        say("  %-22s n=%3d  manual %6.1f  semi %6.1f  = %.3f",
            size_bias$manual_mask_area[i], size_bias$n[i],
            size_bias$mean_manual[i], size_bias$mean_semi[i],
            size_bias$semi_over_manual[i])
      }
    }
  }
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
  # Counting significant differences is not enough on its own. With five
  # animals a group these tests see almost nothing, so "0 of 75 differ" is
  # as consistent with no power as with no difference -- and a shift that
  # hits ONE group moves the treatment contrast whether or not any single
  # test notices. So report the typical fold change beside the count: if
  # the medians sit either side of 1 by the same amount the methods agree,
  # and if one group is systematically lower it does not matter that no
  # test reached 0.05.
  keep_result("08b_method_differences_summary",
              as.data.frame(within %>% dplyr::group_by(comparison, group) %>%
                dplyr::summarise(metrics = dplyr::n(),
                                 differ_p_lt_0.05 = sum(p < 0.05,
                                                        na.rm = TRUE),
                                 median_fold = round(median(fold,
                                                            na.rm = TRUE), 3),
                                 metrics_over_10pct_off = sum(
                                   abs(log(pmax(fold, 1e-9))) > log(1.1),
                                   na.rm = TRUE),
                                 .groups = "drop")),
              paste("How far apart the two methods are inside one treatment",
                    "group. median_fold is the second method over the first:",
                    "1.0 means no shift. A median well under 1 in one group",
                    "and not the other moves the treatment contrast on its",
                    "own, and at five animals a group no single test has the",
                    "power to flag it."))
}

# =====================================================================
# FIGURES
# =====================================================================

rule("FIGURES")

suppressPackageStartupMessages(library(ggplot2))

FIGS <- list(); FIG_NAMES <- character(0)
keep_fig <- function(p, name = NULL) {
  FIGS[[length(FIGS) + 1]] <<- p
  FIG_NAMES <<- c(FIG_NAMES, if (is.null(name)) "(figure)" else name)
  invisible(p)
}
method_colors <- c(Manual = "#2C3E50", Semi = "#4E9A6A",
                   Automatic = "#E07B54")
group_colors  <- c(Sham = "#A6A6A6", Vehicle = "#C4714A", "NL-1" = "#3D7FA6")
ph_colors <- c(Ramified = "#64B5F6", Reactive = "#FFB74D",
               Amoeboid = "#AB47BC", Rod = "#81C784")

animal$method <- factor(animal$method, levels = METHODS)

# --- 1  how many cells each method kept ------------------------------
cnt_long <- as.data.frame(cells %>%
  dplyr::count(method, group, animal_id, name = "n_cells"))
keep_fig(ggplot(cnt_long, aes(method, n_cells, fill = method)) +
           geom_boxplot(width = 0.6, alpha = 0.5, outlier.shape = NA) +
           geom_point(size = 1.8, alpha = 0.8, colour = "grey20",
                      position = position_jitter(width = 0.12, height = 0)) +
           scale_fill_manual(values = method_colors, guide = "none") +
           labs(x = NULL, y = "cells per animal") +
           theme_classic(base_size = 12),
         "cells per animal, by method")

keep_fig(ggplot(cnt_long, aes(method, n_cells, group = animal_id,
                              colour = group)) +
           geom_line(alpha = 0.7) + geom_point(size = 2) +
           scale_colour_manual(values = group_colors, name = NULL) +
           labs(x = NULL, y = "cells per animal",
                subtitle = "one line per animal") +
           theme_classic(base_size = 12) + theme(legend.position = "top"),
         "cells per animal, followed animal by animal")

# --- 2  what the automatic stages threw away -------------------------
if (!is.null(lost) && nrow(lost) > 0) {
  ld <- tidyr::pivot_longer(lost[, c("metric", "mean_kept", "mean_dropped")],
                            c("mean_kept", "mean_dropped"),
                            names_to = "which", values_to = "value")
  ld$which <- factor(ld$which, levels = c("mean_kept", "mean_dropped"),
                     labels = c("survived", "dropped"))
  keep_fig(ggplot(ld, aes(which, value, fill = which)) +
             geom_col(width = 0.65, alpha = 0.85) +
             facet_wrap(~metric, scales = "free_y") +
             scale_fill_manual(values = c(survived = "#2C3E50",
                                          dropped = "#C0392B"),
                               guide = "none") +
             labs(x = NULL, y = NULL,
                  subtitle = paste("Hand-picked cells: what survived the",
                                   "automatic stages, and what did not")) +
             theme_classic(base_size = 11),
           "hand-picked cells the automatic stages dropped")
}

# --- 3  does each method track the manual effect sizes? --------------
gl <- tidyr::pivot_longer(g_wide, dplyr::all_of(setdiff(METHODS, "Manual")),
                          names_to = "method", values_to = "g")
gl <- gl[is.finite(gl$Manual) & is.finite(gl$g), ]
if (nrow(gl) > 0) {
  gl$method <- factor(gl$method, levels = setdiff(METHODS, "Manual"))
  lab <- as.data.frame(gl %>% dplyr::group_by(method) %>%
    dplyr::summarise(txt = sprintf("r = %.2f, %d sign flips",
                                   cor(Manual, g), sum(sign(Manual) != sign(g))),
                     .groups = "drop"))
  keep_fig(ggplot(gl, aes(Manual, g, colour = method)) +
             geom_hline(yintercept = 0, colour = "grey80") +
             geom_vline(xintercept = 0, colour = "grey80") +
             geom_abline(slope = 1, intercept = 0, linetype = 2,
                         colour = "grey50") +
             geom_point(size = 2, alpha = 0.8) +
             facet_wrap(~method) +
             geom_text(data = lab, inherit.aes = FALSE, hjust = 0, size = 3.4,
                       aes(x = -Inf, y = Inf, label = paste0("  ", txt)),
                       vjust = 1.6) +
             scale_colour_manual(values = method_colors, guide = "none") +
             labs(x = "Hedges' g, manual run",
                  y = "Hedges' g, this method",
                  subtitle = paste("On the dashed line = the same answer as",
                                   "by hand. Off-diagonal quadrants = a",
                                   "reversed effect.")) +
             theme_classic(base_size = 12),
           "effect size against the manual run")
}

# --- 4  the forest, all three methods --------------------------------
fo <- eff[is.finite(eff$g_nl1_veh), ]
if (nrow(fo) > 0) {
  ord <- fo[fo$method == "Manual", ]
  ord <- ord$metric[order(ord$g_nl1_veh)]
  fo$metric <- factor(fo$metric, levels = unique(c(ord, fo$metric)))
  fo$method <- factor(fo$method, levels = METHODS)
  keep_fig(ggplot(fo, aes(g_nl1_veh, metric, colour = method)) +
             geom_vline(xintercept = 0, linetype = 2, colour = "grey50") +
             geom_point(size = 1.6, alpha = 0.85,
                        position = position_dodge(width = 0.6)) +
             scale_colour_manual(values = method_colors, name = NULL) +
             labs(x = "Hedges' g, NL-1 vs Vehicle", y = NULL) +
             theme_classic(base_size = 7) +
             theme(legend.position = "top",
                   legend.text = element_text(size = 9)),
           "effect size per metric, all three methods")

  keep_fig(ggplot(fo, aes(method, metric, fill = g_nl1_veh)) +
             geom_tile() +
             scale_fill_gradient2(low = "#3D7FA6", mid = "white",
                                  high = "#C4714A", midpoint = 0,
                                  name = "g") +
             labs(x = NULL, y = NULL) +
             theme_classic(base_size = 7) +
             theme(legend.position = "right",
                   legend.text = element_text(size = 8)),
           "heatmap: Hedges' g by method")
}

# --- 5  PCA, fitted inside each method -------------------------------
pca_fits <- list()
for (meth in METHODS) {
  sub <- as.data.frame(cells[cells$method == meth, ])
  fm <- sub[, metrics, drop = FALSE]
  keep <- vapply(fm, function(v) {
    v <- suppressWarnings(as.numeric(v))
    sum(is.finite(v)) > 5 && is.finite(stats::sd(v, na.rm = TRUE)) &&
      stats::sd(v, na.rm = TRUE) > 0
  }, logical(1))
  fm <- fm[, keep, drop = FALSE]
  cc <- stats::complete.cases(fm)
  if (sum(cc) < 10 || ncol(fm) < 3) next
  pca_fits[[meth]] <- list(
    pca = stats::prcomp(fm[cc, , drop = FALSE], center = TRUE, scale. = TRUE),
    sub = sub[cc, , drop = FALSE], cols = names(fm))
}

if (length(pca_fits) >= 2) {
  scree <- dplyr::bind_rows(lapply(names(pca_fits), function(meth) {
    v <- pca_fits[[meth]]$pca$sdev^2
    v <- 100 * v / sum(v)
    k <- min(10, length(v))
    data.frame(method = meth, PC = seq_len(k), pct = v[seq_len(k)],
               stringsAsFactors = FALSE)
  }))
  scree$method <- factor(scree$method, levels = METHODS)
  keep_fig(ggplot(scree, aes(PC, pct, colour = method)) +
             geom_line() + geom_point(size = 2) +
             scale_x_continuous(breaks = 1:10) +
             scale_colour_manual(values = method_colors, name = NULL) +
             labs(x = "principal component", y = "% of variance") +
             theme_classic(base_size = 12) + theme(legend.position = "top"),
           "PCA scree, all three methods")

  # Do the methods describe the same structure? Compare the loadings of
  # each method's own fit against the manual fit, on the columns they
  # share. A low correlation means the axes are not the same axes, and
  # any score drawn on them is not comparable.
  if ("Manual" %in% names(pca_fits)) {
    lw <- dplyr::bind_rows(lapply(setdiff(names(pca_fits), "Manual"),
                                  function(meth) {
      a <- pca_fits$Manual; b <- pca_fits[[meth]]
      sh <- intersect(a$cols, b$cols)
      if (length(sh) < 3) return(NULL)
      dplyr::bind_rows(lapply(1:3, function(i) {
        if (i > ncol(a$pca$rotation) || i > ncol(b$pca$rotation)) return(NULL)
        data.frame(method = meth, PC = paste0("PC", i),
                   abs_r = round(abs(stats::cor(a$pca$rotation[sh, i],
                                                b$pca$rotation[sh, i])), 3),
                   stringsAsFactors = FALSE)
      }))
    }))
    if (!is.null(lw) && nrow(lw) > 0) {
      lw$reads_as <- ifelse(lw$abs_r > 0.9, "same axis",
                            ifelse(lw$abs_r > 0.7, "similar",
                                   "NOT the same axis"))
      keep_result("09_pca_loading_agreement", lw,
                  "Each method's PCA against the manual run's, on the metrics they share.")
      keep_fig(ggplot(lw, aes(PC, abs_r, fill = method)) +
                 geom_col(position = position_dodge(0.7), width = 0.65,
                          alpha = 0.85) +
                 geom_hline(yintercept = 0.9, linetype = 2,
                            colour = "grey40") +
                 scale_fill_manual(values = method_colors, name = NULL) +
                 ylim(0, 1) +
                 labs(x = NULL, y = "|r| with the manual loadings",
                      subtitle = "above the dashed line = the same axis") +
                 theme_classic(base_size = 12) +
                 theme(legend.position = "top"),
               "PCA loadings against the manual run")
    }
  }

  sc_all <- dplyr::bind_rows(lapply(names(pca_fits), function(meth) {
    f <- pca_fits[[meth]]
    k <- min(2, ncol(f$pca$x))
    data.frame(method = meth, group = f$sub$group,
               PC1 = f$pca$x[, 1],
               PC2 = if (k > 1) f$pca$x[, 2] else NA_real_,
               stringsAsFactors = FALSE)
  }))
  sc_all$method <- factor(sc_all$method, levels = METHODS)
  keep_fig(ggplot(sc_all, aes(PC1, PC2, colour = group)) +
             geom_point(size = 1.4, alpha = 0.6) +
             stat_ellipse(level = 0.68, linewidth = 0.7) +
             facet_wrap(~method) +
             scale_colour_manual(values = group_colors, name = NULL) +
             labs(subtitle = "one point per cell, 68% ellipse per group") +
             theme_classic(base_size = 12) + theme(legend.position = "top"),
           "PCA PC1 vs PC2 by treatment")
}

# --- 6  the Vehicle-to-NL-1 axis, under each method ------------------
axis_tbl <- NULL
if (length(pca_fits) >= 2) {
  axis_tbl <- dplyr::bind_rows(lapply(names(pca_fits), function(meth) {
    f <- pca_fits[[meth]]
    k <- min(10, ncol(f$pca$x))
    scm <- f$pca$x[, seq_len(k), drop = FALSE]
    g <- f$sub$group
    if (!all(c("Vehicle", "NL-1") %in% g)) return(NULL)
    cv <- colMeans(scm[g == "Vehicle", , drop = FALSE])
    cn <- colMeans(scm[g == "NL-1", , drop = FALSE])
    ax <- cn - cv
    nrm <- sqrt(sum(ax^2)); if (!is.finite(nrm) || nrm == 0) return(NULL)
    ax <- ax / nrm
    centred <- sweep(scm, 2, cv, "-")
    data.frame(method = meth, animal_id = f$sub$animal_id, group = g,
               score = as.numeric(centred %*% ax), stringsAsFactors = FALSE)
  }))
}
if (!is.null(axis_tbl) && nrow(axis_tbl) > 0) {
  axis_tbl$method <- factor(axis_tbl$method, levels = METHODS)
  ax_animal <- as.data.frame(axis_tbl %>%
    dplyr::group_by(method, animal_id, group) %>%
    dplyr::summarise(score = mean(score, na.rm = TRUE), .groups = "drop"))
  keep_result("10_axis_score_per_animal",
              ax_animal %>% dplyr::mutate(score = round(score, 3)),
              paste("Each cell projected onto that method's own",
                    "Vehicle-to-NL-1 axis, averaged per animal."))
  keep_fig(ggplot(axis_tbl, aes(score, fill = group)) +
             geom_density(alpha = 0.45, colour = NA) +
             facet_wrap(~method, ncol = 1, scales = "free_y") +
             scale_fill_manual(values = group_colors, name = NULL) +
             labs(x = "Vehicle-to-NL-1 axis score", y = NULL) +
             theme_classic(base_size = 12) + theme(legend.position = "top"),
           "axis score, every cell")
  keep_fig(ggplot(ax_animal, aes(group, score, fill = group)) +
             geom_boxplot(width = 0.6, alpha = 0.5, outlier.shape = NA) +
             geom_point(size = 2, alpha = 0.85, colour = "grey20",
                        position = position_jitter(width = 0.1, height = 0)) +
             facet_wrap(~method) +
             scale_fill_manual(values = group_colors, guide = "none") +
             labs(x = NULL, y = "axis score (animal mean)") +
             theme_classic(base_size = 12),
           "axis score by treatment, per animal")
}

# --- 7  morphotypes --------------------------------------------------
req <- c("soma_area", "mask_area", "roundness", "eccentricity")
if (all(req %in% names(cells))) {
  ph_levels <- names(ph_colors)
  pcells <- as.data.frame(cells %>% dplyr::mutate(
    scr = ifelse(mask_area > 0, soma_area / mask_area, NA_real_),
    phenotype = dplyr::case_when(
      scr > 0.50 & roundness > 0.45 ~ "Amoeboid",
      roundness < 0.15 & eccentricity > 0.85 ~ "Rod",
      scr > 0.35 ~ "Reactive", TRUE ~ "Ramified"),
    phenotype = factor(phenotype, levels = ph_levels)))
  shares <- as.data.frame(pcells %>%
    dplyr::count(method, group, phenotype, name = "n") %>%
    dplyr::group_by(method, group) %>%
    dplyr::mutate(pct = round(100 * n / sum(n), 1)) %>% dplyr::ungroup())
  keep_result("11_morphotype_shares",
              as.data.frame(shares %>% dplyr::select(-n) %>%
                tidyr::pivot_wider(names_from = method, values_from = pct)),
              "% of cells in each class, pooled within a treatment.")
  keep_fig(ggplot(shares, aes(group, pct, fill = phenotype)) +
             geom_col(width = 0.7, alpha = 0.85) +
             facet_wrap(~method) +
             scale_fill_manual(values = ph_colors, name = NULL) +
             labs(x = NULL, y = "% of cells") +
             theme_classic(base_size = 12) + theme(legend.position = "top"),
           "morphotype shares, stacked")
  for (ph in ph_levels) {
    d <- shares[shares$phenotype == ph, ]
    if (nrow(d) == 0) next
    keep_fig(ggplot(d, aes(method, pct, fill = group)) +
               geom_col(position = position_dodge(0.7), width = 0.65,
                        alpha = 0.85) +
               scale_fill_manual(values = group_colors, name = NULL) +
               labs(x = NULL, y = sprintf("%% %s", ph)) +
               theme_classic(base_size = 12) + theme(legend.position = "top"),
             sprintf("morphotype: %% %s", ph))
  }
}

# --- 8  one page per metric, with the brackets -----------------------
# The brackets are the same tests as tables 06 and 08, so what is drawn
# and what is printed cannot drift apart.
cap3 <- function(m) {
  v <- tapply(suppressWarnings(as.numeric(animal[[m]])), animal$method,
              function(x) mean(x[is.finite(x)]))
  if (!("Manual" %in% names(v)) || !is.finite(v[["Manual"]]) ||
      v[["Manual"]] == 0) return("")
  others <- setdiff(METHODS, "Manual")
  sprintf("mean relative to manual:   %s",
          paste(sprintf("%s %.2fx", others,
                        as.numeric(v[others]) / v[["Manual"]]),
                collapse = "    "))
}

metric_panel <- function(m) {
  d <- animal[, c("method", "group", "animal_id")]
  d$value <- suppressWarnings(as.numeric(animal[[m]]))
  d <- d[is.finite(d$value), ]
  if (nrow(d) < 6) return(NULL)
  d$group <- droplevels(factor(d$group))
  if (nlevels(d$group) < 2) return(NULL)
  d$method <- factor(d$method, levels = METHODS)

  rng <- diff(range(d$value))
  if (!is.finite(rng) || rng == 0) rng <- max(abs(d$value), 1) * 0.1
  dodge <- 0.8
  off <- stats::setNames(c(-dodge / 3, 0, dodge / 3), METHODS)
  lv <- levels(d$group)
  xof <- stats::setNames(seq_along(lv), lv)
  top <- max(d$value)

  p <- ggplot(d, aes(x = group, y = value, fill = method)) +
    geom_boxplot(position = position_dodge(width = dodge), width = 0.68,
                 alpha = 0.55, outlier.shape = NA) +
    geom_point(position = position_jitterdodge(jitter.width = 0.1,
                                               dodge.width = dodge),
               size = 1.4, alpha = 0.8, colour = "grey20") +
    scale_fill_manual(values = method_colors, name = NULL) +
    scale_y_continuous(expand = expansion(mult = c(0.06, 0.34))) +
    labs(x = NULL, y = m, caption = cap3(m)) +
    theme_classic(base_size = 12) +
    theme(legend.position = "top",
          plot.caption = element_text(hjust = 0, size = 8, colour = "grey30"))

  # method against method, inside each treatment
  mb <- within[within$metric == m & !is.na(within$p) & within$p < 0.05, ,
               drop = FALSE]
  level_y <- 0
  if (nrow(mb) > 0) {
    seg <- list(); txt <- list()
    for (i in seq_len(nrow(mb))) {
      cb <- strsplit(mb$comparison[i], " vs ")[[1]]
      if (!(mb$group[i] %in% lv)) next
      xc <- xof[[mb$group[i]]]
      x1 <- xc + off[[cb[1]]]; x2 <- xc + off[[cb[2]]]
      yb <- top + rng * (0.05 + 0.075 * level_y)
      level_y <- level_y + 1
      seg[[length(seg) + 1]] <- data.frame(
        x = c(x1, x1, x2, x2),
        y = c(yb - rng * 0.02, yb, yb, yb - rng * 0.02),
        grp = paste0("m", i))
      txt[[length(txt) + 1]] <- data.frame(
        x = (x1 + x2) / 2, y = yb + rng * 0.005, label = mb$star[i])
    }
    if (length(seg) > 0) {
      p <- p + geom_path(data = dplyr::bind_rows(seg), inherit.aes = FALSE,
                         linewidth = 0.4, aes(x = x, y = y, group = grp)) +
        geom_text(data = dplyr::bind_rows(txt), inherit.aes = FALSE,
                  fontface = "bold", size = 4, vjust = 0,
                  aes(x = x, y = y, label = label))
    }
  }

  # treatment against treatment, inside each method
  tb <- eff[eff$metric == m & !is.na(eff$p) & eff$p < 0.05, , drop = FALSE]
  if (nrow(tb) > 0 && all(c("Vehicle", "NL-1") %in% lv)) {
    seg <- list(); txt <- list()
    for (i in seq_len(nrow(tb))) {
      sgn <- off[[as.character(tb$method[i])]]
      yb <- top + rng * (0.05 + 0.075 * level_y)
      level_y <- level_y + 1
      x1 <- xof[["Vehicle"]] + sgn; x2 <- xof[["NL-1"]] + sgn
      seg[[length(seg) + 1]] <- data.frame(
        x = c(x1, x1, x2, x2),
        y = c(yb - rng * 0.02, yb, yb, yb - rng * 0.02),
        grp = paste0("t", i))
      txt[[length(txt) + 1]] <- data.frame(
        x = (x1 + x2) / 2, y = yb + rng * 0.005, label = tb$star[i])
    }
    p <- p + geom_path(data = dplyr::bind_rows(seg), inherit.aes = FALSE,
                       linewidth = 0.4, colour = "grey35",
                       aes(x = x, y = y, group = grp)) +
      geom_text(data = dplyr::bind_rows(txt), inherit.aes = FALSE,
                fontface = "bold", size = 3.6, vjust = 0, colour = "grey25",
                aes(x = x, y = y, label = label))
  }
  p
}

metric_figs <- Filter(Negate(is.null), lapply(metrics, metric_panel))
say("metric panels drawn: %d", length(metric_figs))

all_figs <- c(FIGS, metric_figs)
all_names <- c(FIG_NAMES, sprintf("metric: %s", metrics[seq_along(metric_figs)]))

fig_path <- file.path(path.expand(out_dir), "ThreeWay_figures.pdf")
grDevices::pdf(fig_path, width = 8, height = 5.2, onefile = TRUE)
for (p in all_figs) print(p)
invisible(grDevices::dev.off())
say("figures written to %s (%d pages)", fig_path, length(all_figs))

keep_result("12_figure_index",
            data.frame(figure = seq_along(all_figs), shows = all_names),
            "Page in the PDF, and position in the Plots pane.")

# Also in the Plots pane, when there is one. Under Rscript there is no
# screen device and this would only refill the PDF, so it is skipped.
if (interactive()) {
  say("drawing %d figures in the Plots pane; use its arrows to page back",
      length(all_figs))
  for (p in all_figs) print(p)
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
  say("cells the manual and semi-automatic runs agree are the same cell:")
  say("  %d of the manual run's %d (%.0f%%)",
      n, nrow(D$Manual), 100 * n / max(nrow(D$Manual), 1))
  # This used to be reported as the share of hand-picked cells that
  # survived the automatic stages, which assumed the two runs were handed
  # the SAME picks. They are only the same when the second run reuses the
  # first one's session; a fresh pick differs by a cell here and there, and
  # that difference lands in this number as though a gate had eaten it.
  # soma_counts.csv counts the run's own picks, so where it exists it is the
  # honest figure and this one is only an overlap.
  if (!is.null(survival) && nrow(survival) > 0) {
    s <- survival[survival$method == "Semi" & survival$group == "ALL", ]
    if (nrow(s) == 1) {
      say("  but what the automatic stages themselves lost is %d of %d",
          s$lost[1], s$marked[1])
      say("  (%.0f%% -- from its own soma_counts.csv). The gap between the",
          s$pct_lost[1])
      say("  two is cells the two runs did not both pick, not cells a gate")
      say("  discarded.")
    }
  }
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

  # A method can disagree about the treatment effect for two unrelated
  # reasons, and the correlation alone cannot tell them apart: it can
  # MEASURE the cells it keeps differently, or it can KEEP a different
  # set. Ask the first question separately before blaming either, or a
  # run that measures perfectly and throws half the cells away reads as
  # a broken ruler.
  surv <- if (!is.null(PAIRS[["Manual vs Semi"]]))
    nrow(PAIRS[["Manual vs Semi"]]) / max(nrow(D$Manual), 1) else NA_real_
  n_diff <- if (exists("within") && nrow(within) > 0)
    sum(within$comparison == "Manual vs Semi" & within$p < 0.05,
        na.rm = TRUE) else NA_integer_
  n_tot <- if (exists("within") && nrow(within) > 0)
    sum(within$comparison == "Manual vs Semi") else NA_integer_

  say("")
  if (is.finite(n_diff) && is.finite(n_tot) && n_tot > 0) {
    say("  on the cells it kept, Semi differs from the manual run on")
    say("  %d of %d metric-by-group tests", n_diff, n_tot)
  }
  if (is.finite(surv)) {
    say("  but it kept only %.0f%% of the hand-picked cells", 100 * surv)
  }
  say("")

  measures_alike <- is.finite(n_diff) && is.finite(n_tot) && n_tot > 0 &&
    n_diff / n_tot < 0.1
  drops_a_lot <- is.finite(surv) && surv < 0.8

  if (measures_alike && drops_a_lot) {
    say("  So the automatic stages MEASURE almost exactly as the manual")
    say("  run does -- they just do not keep the same cells. The damage")
    say("  is a GATE discarding cells, not a ruler reading wrong, and")
    say("  table 04 says which cells it discards.")
    if (length(r_semi) == 1 && length(r_auto) == 1 && r_auto < r_semi) {
      say("  The picker then adds to it: Automatic is further from the")
      say("  manual run than Semi (r %.2f against %.2f). Both contribute,",
          r_auto, r_semi)
      say("  but the drop-out is the larger of the two.")
    }
  } else if (length(r_semi) == 1 && length(r_auto) == 1) {
    if (r_semi > 0.9 && r_semi - r_auto > 0.15) {
      say("  Semi tracks the manual run closely and Automatic does not, so")
      say("  the stages after picking are sound and the CELL PICKER owns")
      say("  the disagreement. Fix the picker and the rest follows.")
    } else if (r_semi - r_auto > 0.15) {
      say("  Hand-picking the cells recovers some of the agreement, so the")
      say("  picker owns part of the disagreement -- but Semi is still")
      say("  short of the manual run, so the later stages own some too.")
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
