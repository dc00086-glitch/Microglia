########################################################################
# DOES THE AUTOMATIC PIPELINE CHANGE THE ANSWER?
#
# Day 1. One dataset picked, outlined and QA'd by hand; one by the Full
# Automatic Run. The two cannot give identical numbers -- they do not
# find the same cells -- so the question is whether any CONCLUSION moves.
#
# Everything is computed first and every table is printed together at the
# end, under RESULTS, so the output can be read and sorted in one place.
# Figures go to a PDF, one metric per page.
#
#   A  cells compared, per image and per animal
#   B  the same cell measured both ways
#   C  every metric graphed by treatment, within each method, with stars
#   D  injury axis: PCA, injured cells, score by treatment
#   E  morphotypes
#   F  agreement: which conclusions moved
#
# Inference is one-way ANOVA throughout. Hedges' g is descriptive.
#
#   Rscript tools/compare_auto_vs_manual.R
########################################################################

suppressPackageStartupMessages({
  library(dplyr); library(tidyr); library(ggplot2)
})

# =====================================================================
# CONFIG
# =====================================================================

# Both sides are now MMPS results files, from the same version of the app.
# The old master sheet is left here because a run against it answers a
# different question: whether the BASELINE moved between app versions.
manual_path <- "/Users/dc00086/Desktop/MMPS Test/Output Manual/MicrogliaMorphologyResults.csv"
auto_path   <- "/Users/dc00086/Desktop/MMPS Test/Output Auto/MicrogliaMorphologyResults.csv"
# old hand-done master sheet:
# "/Volumes/Expansion/CCI Young Rat NL1 Study Data/Raw Data/MicrogliaMorphology63x.csv"

auto_day     <- "1"
auto_anatomy <- "Cortex"
pixel_size   <- 0.104
match_um     <- 5.0
out_dir      <- "~/Desktop/AutoVsManual"
show_plots   <- interactive()   # also draw every figure in the Plots pane

var_target   <- 90      # cumulative variance the injury axis is built in
inj_quantile <- 0.95    # a cell above this percentile of Sham is "injured"
min_anchor_n <- 2       # animals needed in each anchor group

group_colors  <- c("Sham" = "#A6A6A6", "Vehicle" = "#C4714A", "NL-1" = "#3D7FA6")
method_colors <- c("Manual" = "#2C3E50", "Automatic" = "#E07B54")

dir.create(path.expand(out_dir), showWarnings = FALSE, recursive = TRUE)
fig_path <- file.path(path.expand(out_dir), "AutoVsManual_figures.pdf")

# =====================================================================
# HELPERS
# =====================================================================

say <- function(...) cat(sprintf(...), "\n", sep = "")

# Every dplyr and tidyr verb below is written with its package in front.
# Run in a fresh session this changes nothing; run in a session that has
# already loaded the main analysis script, it is the difference between
# working and "Argument 'x' is not a vector: list" from every count(),
# which is what a masked count() reports -- the message names the type and
# not the function, so it reads like bad data.
for (.fn in c("count", "complete", "filter", "select", "mutate")) {
  .where <- tryCatch(environmentName(environment(get(.fn))),
                     error = function(e) "")
  if (.fn == "count" && !.where %in% c("dplyr", "")) {
    cat(sprintf("note: count() currently comes from %s, not dplyr\n", .where))
  }
}
rule <- function(t) cat("\n", strrep("=", 70), "\n", t, "\n",
                        strrep("=", 70), "\n", sep = "")

recode_group <- function(x) {
  x <- trimws(as.character(x))
  dplyr::case_when(
    grepl("^(v|veh|vehicle)$", x, ignore.case = TRUE) ~ "Vehicle",
    grepl("^(s|sh|sham)$", x, ignore.case = TRUE) ~ "Sham",
    grepl("^nl.?1$", x, ignore.case = TRUE) ~ "NL-1",
    TRUE ~ x)
}

fix_animal <- function(x) {
  x <- gsub("^[Yy]r", "YR", trimws(as.character(x)))
  x <- ifelse(!grepl("^YR", x), paste0("YR ", x), x)
  gsub("\\s+", " ", x)
}

hedges_g <- function(x, y) {
  x <- x[!is.na(x)]; y <- y[!is.na(y)]
  nx <- length(x); ny <- length(y)
  if (nx < 2 || ny < 2) return(NA_real_)
  sp <- sqrt(((nx - 1) * var(x) + (ny - 1) * var(y)) / (nx + ny - 2))
  if (!is.finite(sp) || sp == 0) return(NA_real_)
  ((mean(x) - mean(y)) / sp) * (1 - 3 / (4 * (nx + ny) - 9))
}

stars_of <- function(p) dplyr::case_when(
  is.na(p) ~ "", p < .001 ~ "***", p < .01 ~ "**", p < .05 ~ "*", TRUE ~ "")

aov1 <- function(d, value_col = "value", by = "group") {
  d <- as.data.frame(d)
  d <- d[!is.na(d[[value_col]]), c(value_col, by), drop = FALSE]
  names(d) <- c("v", "g")
  d$g <- droplevels(factor(d$g))
  if (dplyr::n_distinct(d$g) < 2) return(c(F = NA_real_, p = NA_real_))
  if (any(table(d$g) < 2)) return(c(F = NA_real_, p = NA_real_))
  fit <- tryCatch(lm(v ~ g, data = d), error = function(e) NULL)
  if (is.null(fit)) return(c(F = NA_real_, p = NA_real_))
  at <- anova(fit)
  c(F = at["g", "F value"], p = at["g", "Pr(>F)"])
}

# value ~ treatment * method. The interaction is the question: does the
# treatment effect depend on which method measured it. A treatment effect
# that is real under one method and absent under the other shows up here
# and nowhere else -- comparing two separate one-way ANOVAs cannot tell a
# changed effect from two noisy estimates of the same one.
#
# The same animals appear under both methods, so method is a within-animal
# factor. The plain two-way treats the two rows for one animal as
# independent, which is the model that was asked for and is reported as
# such; the repeated-measures interaction, which blocks on the animal, is
# reported beside it. Where they disagree, trust the blocked one.
aov2 <- function(d) {
  na4 <- c(p_group = NA_real_, p_method = NA_real_,
           p_interaction = NA_real_, p_interaction_rm = NA_real_,
           p_interaction_log = NA_real_, p_interaction_z = NA_real_,
           fold_change = NA_real_)
  d <- as.data.frame(d)
  d <- d[!is.na(d$value), c("value", "group", "method", "animal_id")]
  if (nrow(d) < 6) return(na4)
  d$group <- droplevels(factor(d$group))
  d$method <- droplevels(factor(d$method))
  if (dplyr::n_distinct(d$group) < 2 || dplyr::n_distinct(d$method) < 2) {
    return(na4)
  }
  if (any(table(d$group, d$method) < 2)) return(na4)
  fit <- tryCatch(lm(value ~ group * method, data = d), error = function(e) NULL)
  if (is.null(fit)) return(na4)
  at <- tryCatch(anova(fit), error = function(e) NULL)
  if (is.null(at)) return(na4)
  g <- function(term) if (term %in% rownames(at)) at[term, "Pr(>F)"] else NA_real_
  out <- c(p_group = g("group"), p_method = g("method"),
           p_interaction = g("group:method"), p_interaction_rm = NA_real_,
           p_interaction_log = NA_real_, p_interaction_z = NA_real_,
           fold_change = NA_real_)

  # How far apart the two methods are, as a ratio. The interaction above
  # cannot see this at all -- it asks whether the TREATMENT difference
  # changes, so a metric that is eight times larger under one method but
  # equally flat under both passes it.
  mm <- mean(d$value[d$method == "Manual"], na.rm = TRUE)
  ma <- mean(d$value[d$method == "Automatic"], na.rm = TRUE)
  if (is.finite(mm) && is.finite(ma) && abs(mm) > .Machine$double.eps) {
    out["fold_change"] <- ma / mm
  }

  # On the raw scale a metric measured eight times larger also varies
  # eight times more, so the interaction is dominated by whichever method
  # has the bigger numbers and has little power to see a PROPORTIONAL
  # change in the treatment effect. Two scale-free versions of the same
  # test: on the log, where a constant ratio between methods cancels, and
  # on values standardised within each method, which is the scale
  # conclusions are actually drawn on.
  if (all(d$value > 0, na.rm = TRUE)) {
    fl <- tryCatch(anova(lm(log(value) ~ group * method, data = d)),
                   error = function(e) NULL)
    if (!is.null(fl) && "group:method" %in% rownames(fl)) {
      out["p_interaction_log"] <- fl["group:method", "Pr(>F)"]
    }
  }
  dz <- d
  dz$value <- ave(dz$value, dz$method, FUN = function(v) {
    sdv <- sd(v, na.rm = TRUE)
    if (!is.finite(sdv) || sdv == 0) return(v * 0)
    (v - mean(v, na.rm = TRUE)) / sdv
  })
  fz <- tryCatch(anova(lm(value ~ group * method, data = dz)),
                 error = function(e) NULL)
  if (!is.null(fz) && "group:method" %in% rownames(fz)) {
    out["p_interaction_z"] <- fz["group:method", "Pr(>F)"]
  }
  rm_p <- tryCatch({
    d$animal_id <- factor(d$animal_id)
    fit2 <- aov(value ~ group * method + Error(animal_id), data = d)
    sm <- summary(fit2)
    w <- sm[["Error: Within"]]
    if (is.null(w)) NA_real_ else {
      tab <- w[[1]]
      rn <- trimws(rownames(tab))
      if ("group:method" %in% rn) tab[rn == "group:method", "Pr(>F)"][1]
      else NA_real_
    }
  }, error = function(e) NA_real_, warning = function(w) NA_real_)
  out["p_interaction_rm"] <- as.numeric(rm_p)
  out
}

# Every table the run produces is kept here and printed together at the
# end, rather than scattered through the log where sorting them means
# scrolling back through three screens of working.
# A column that is not a plain vector -- a one-column data frame left by a
# repeated header, or a df-column from a reshape -- travels quietly until
# something tries to group by it, and then reports only "Argument 'x' is
# not a vector: list" with no hint of which column. This says which, where,
# and flattens the frame to a plain data.frame on the way past.
audit <- function(d, what) {
  d <- as.data.frame(d)
  bad <- names(d)[!vapply(d, is.atomic, logical(1))]
  if (length(bad) > 0) {
    say("%s: %d column(s) are not plain vectors", what, length(bad))
    for (b in bad) {
      say("  %-28s class: %s", b, paste(class(d[[b]]), collapse = "/"))
    }
    stop(what, ": not plain vectors: ", paste(bad, collapse = ", "))
  }
  d
}

RESULTS <- list()
keep_result <- function(name, df, note = NULL) {
  RESULTS[[name]] <<- list(df = as.data.frame(df), note = note)
  invisible(df)
}
FIGS <- list()
FIG_NAMES <- character(0)
keep_fig <- function(p, name = NULL) {
  FIGS[[length(FIGS) + 1]] <<- p
  FIG_NAMES <<- c(FIG_NAMES, if (is.null(name)) "" else name)
  invisible(p)
}

# =====================================================================
# LOAD AND HARMONISE
# =====================================================================

rule("LOADING")

for (p in c(manual_path, auto_path)) {
  if (!file.exists(p)) stop("Not found: ", p)
}

manual <- read.csv(manual_path, check.names = FALSE, stringsAsFactors = FALSE)
auto   <- read.csv(auto_path,   check.names = FALSE, stringsAsFactors = FALSE)
say("manual sheet : %d rows, %d columns", nrow(manual), ncol(manual))
say("automatic run: %d rows, %d columns", nrow(auto), ncol(auto))

# check.names = FALSE keeps the header as written, duplicates included, and
# a repeated name makes df[, "x"] return a two-column frame rather than a
# vector -- which travels as a list column until something groups by it.
dedupe <- function(df, what) {
  dup <- unique(names(df)[duplicated(names(df))])
  if (length(dup) > 0) {
    say("%s: %d duplicated column name(s), keeping the first of each",
        what, length(dup))
    print(dup)
    df <- df[, !duplicated(names(df)), drop = FALSE]
  }
  blank <- which(is.na(names(df)) | trimws(names(df)) == "")
  if (length(blank) > 0) df <- df[, -blank, drop = FALSE]
  df
}
manual <- dedupe(manual, "manual sheet")
auto <- dedupe(auto, "automatic run")

prefixes <- c("", "sholl_", "skel_", "skel_mask_", "fractal_", "hull_")
meta_cols <- c("animal_id", "treatment", "group", "day", "Day", "image_name",
               "soma_id", "soma_idx", "area_um2", "target_area_um2",
               "mask_name", "soma_group", "anatomy", "pixel_size")

match_col <- function(nm, pool) {
  cand <- paste0(prefixes, nm)
  hit <- cand[cand %in% pool]
  if (length(hit)) return(hit[1])
  tail_hit <- pool[grepl(paste0("(^|_)", nm, "$"), pool)]
  if (length(tail_hit) == 1) return(tail_hit)
  NA_character_
}

auto_num <- setdiff(names(auto)[vapply(auto, is.numeric, logical(1))],
                    meta_cols)
map_tbl <- data.frame(auto = auto_num,
                      manual = vapply(auto_num, match_col, character(1),
                                      pool = names(manual)),
                      stringsAsFactors = FALSE)
matched <- map_tbl[!is.na(map_tbl$manual), ]
unmatched <- map_tbl[is.na(map_tbl$manual), ]
matched <- matched[!duplicated(matched$manual), ]
matched <- matched[!(matched$manual %in% c("animal_id", "group", "day",
                                           "image_name", "soma_id",
                                           "method")), ]
metrics <- matched$manual
say("metrics compared: %d  (automatic-only: %d)", length(metrics),
    nrow(unmatched))
keep_result("00_columns_not_compared",
            # rep() rather than a bare string: with both sides now coming from
            # the same app every column matches, so this table is empty, and
            # data.frame() will not recycle one value into no rows.
            data.frame(column = unmatched$auto,
                       side = rep("automatic only", nrow(unmatched)),
                       stringsAsFactors = FALSE),
            "In the automatic run with no counterpart in the master sheet.")

prep_common <- function(df, which_method) {
  df$animal_id <- fix_animal(df$animal_id)
  gcol <- if ("group" %in% names(df)) df$group else df$treatment
  df$group <- recode_group(gcol)
  df$method <- which_method
  df
}
manual <- prep_common(manual, "Manual")
auto <- prep_common(auto, "Automatic")

if (!"anatomy" %in% names(auto)) auto$anatomy <- auto_anatomy
if (!"day" %in% names(auto)) auto$day <- auto_day
auto$day <- as.character(auto$day)
# The manual side used to be the hand-done master sheet, which carries a Day
# column. An MMPS results file carries neither, so default it the same way
# the automatic side is defaulted -- otherwise manual$Day is NULL and the
# assignment fails with "replacement has 0 rows", naming nothing useful.
if (!"anatomy" %in% names(manual)) manual$anatomy <- auto_anatomy
manual$day <- as.character(
  if ("day" %in% names(manual)) manual$day
  else if ("Day" %in% names(manual)) manual$Day
  else auto_day)
manual$day[manual$group == "Sham"] <- "Sham"
auto$day[auto$group == "Sham"] <- "Sham"

animals <- intersect(unique(auto$animal_id), unique(manual$animal_id))
if (length(animals) == 0) stop("No animal_id appears in both files.")
say("animals in both files: %d", length(animals))

# Animal, region AND timepoint. Injured animals belong to one day here, so
# the animal alone is usually enough -- and "usually" is how a day-7 cell
# gets into a day-1 comparison with nothing on screen to show that it did.
keep_rows <- function(df) {
  d <- df[df$animal_id %in% animals, , drop = FALSE]
  if ("anatomy" %in% names(d)) d <- d[d$anatomy == auto_anatomy, , drop = FALSE]
  d[d$day %in% c(auto_day, "Sham"), , drop = FALSE]
}
manual_d <- keep_rows(manual)
auto_d <- keep_rows(auto)
say("rows kept: manual %d, automatic %d", nrow(manual_d), nrow(auto_d))
say("groups: manual {%s}, automatic {%s}",
    paste(sort(unique(manual_d$group)), collapse = ", "),
    paste(sort(unique(auto_d$group)), collapse = ", "))
if (nrow(manual_d) == 0 || nrow(auto_d) == 0) {
  stop("One side has no rows after filtering. Check auto_day / auto_anatomy.")
}

largest_mask <- function(d) {
  if (!all(c("image_name", "soma_id", "target_area_um2") %in% names(d))) return(d)
  d %>% dplyr::group_by(image_name, soma_id) %>%
    dplyr::slice_max(target_area_um2, n = 1, with_ties = FALSE) %>% dplyr::ungroup()
}
manual_d <- as.data.frame(largest_mask(manual_d))
auto_d <- as.data.frame(largest_mask(auto_d))
manual_d$.id <- seq_len(nrow(manual_d))
auto_d$.id <- seq_len(nrow(auto_d))

std <- function(d, cols_from, cols_to) {
  out <- d[, c("animal_id", "group", "day", "image_name", "soma_id",
               "method", cols_from), drop = FALSE]
  names(out)[(ncol(out) - length(cols_to) + 1):ncol(out)] <- cols_to
  bad <- names(out)[!vapply(out, is.atomic, logical(1))]
  if (length(bad) > 0) stop("not plain vectors: ", paste(bad, collapse = ", "))
  out
}
cells <- dplyr::bind_rows(std(manual_d, matched$manual, metrics),
                   std(auto_d, matched$auto, metrics)) %>%
  dplyr::mutate(method = factor(method, levels = c("Manual", "Automatic")),
         group = factor(group, levels = c("Sham", "Vehicle", "NL-1")))
cells <- audit(cells, "cells")

# Every metric must be numeric to be averaged or tested. A column that
# read as text -- one stray "NaN", "Inf" or empty string in the CSV is
# enough -- would otherwise average to NA for a whole method and look
# like missing data rather than a parsing problem.
non_num <- metrics[!vapply(cells[, metrics, drop = FALSE], is.numeric,
                           logical(1))]
if (length(non_num) > 0) {
  say("coercing %d metric(s) that read as text: %s", length(non_num),
      paste(non_num, collapse = ", "))
  for (m in non_num) cells[[m]] <- suppressWarnings(as.numeric(cells[[m]]))
  all_na <- non_num[vapply(non_num, function(m) all(is.na(cells[[m]])),
                           logical(1))]
  if (length(all_na) > 0) {
    say("dropping %d that held no numbers at all", length(all_na))
    metrics <- setdiff(metrics, all_na)
    matched <- matched[matched$manual %in% metrics, ]
  }
}

animal <- audit(cells %>% dplyr::group_by(method, animal_id, group) %>%
                  dplyr::summarise(dplyr::across(dplyr::all_of(metrics), ~mean(.x, na.rm = TRUE)),
                            .groups = "drop"), "animal means")

# =====================================================================
# A  CELLS COMPARED
# =====================================================================

rule("A  CELLS COMPARED")

per_image <- cells %>%
  dplyr::count(image_name, method, name = "cells") %>%
  tidyr::pivot_wider(names_from = method, values_from = cells, values_fill = 0) %>%
  dplyr::left_join(cells %>% dplyr::distinct(image_name, animal_id, group),
            by = "image_name") %>%
  dplyr::mutate(difference = Automatic - Manual,
         ratio = round(ifelse(Manual > 0, Automatic / Manual, NA), 2)) %>%
  dplyr::select(image_name, animal_id, group, Manual, Automatic,
                difference, ratio) %>%
  dplyr::arrange(group, animal_id, image_name)
keep_result("01_cells_per_image", per_image,
            "Cells reaching the results file, per image, under each method.")

per_animal <- cells %>% dplyr::count(method, group, animal_id, name = "cells") %>%
  tidyr::pivot_wider(names_from = method, values_from = cells, values_fill = 0) %>%
  dplyr::mutate(difference = Automatic - Manual,
         ratio = round(ifelse(Manual > 0, Automatic / Manual, NA), 2)) %>%
  dplyr::arrange(group, animal_id)
keep_result("02_cells_per_animal", per_animal, NULL)

cnt_long <- per_animal %>%
  tidyr::pivot_longer(c(Manual, Automatic), names_to = "method", values_to = "cells") %>%
  dplyr::mutate(method = factor(method, levels = c("Manual", "Automatic")))
cnt <- aov1(cnt_long %>% dplyr::select(method, value = cells), by = "method")
keep_result("03_cell_count_test",
            data.frame(comparison = "cells per animal, Manual vs Automatic",
                       F = round(cnt["F"], 3), p = round(cnt["p"], 4),
                       star = stars_of(cnt["p"])),
            "A difference is expected: the automatic run finds a different set of cells.")

keep_fig(ggplot(cnt_long, aes(method, cells, fill = method)) +
           geom_boxplot(alpha = 0.5, width = 0.6, outlier.shape = NA) +
           geom_point(size = 1.6, alpha = 0.7,
                      position = position_jitter(width = 0.08, height = 0)) +
           facet_wrap(~group) +
           scale_fill_manual(values = method_colors, guide = "none") +
           labs(x = NULL, y = "Cells per animal") +
           theme_classic(base_size = 12) +
           theme(strip.background = element_rect(fill = "grey90"),
                 strip.text = element_text(face = "bold")),
           name = "cells per animal, by method")

# =====================================================================
# B  THE SAME CELL, BOTH WAYS
# =====================================================================

rule("B  PAIRED CELLS")

parse_rc <- function(id) {
  m <- regmatches(id, regexec("^soma_(-?[0-9]+)_(-?[0-9]+)$", id))
  pick <- function(k) vapply(m, function(v)
    if (length(v) == 3) as.numeric(v[k]) else NA_real_, numeric(1))
  list(r = pick(2), c = pick(3))
}
mm <- parse_rc(manual_d$soma_id); manual_d$.r <- mm$r; manual_d$.c <- mm$c
aa <- parse_rc(auto_d$soma_id);   auto_d$.r <- aa$r;   auto_d$.c <- aa$c

paired <- NULL
if (sum(!is.na(manual_d$.r)) > 0 && sum(!is.na(auto_d$.r)) > 0) {
  tol_px <- match_um / pixel_size
  pair_rows <- list()
  for (img in intersect(unique(manual_d$image_name), unique(auto_d$image_name))) {
    M <- manual_d[manual_d$image_name == img & !is.na(manual_d$.r), ]
    A <- auto_d[auto_d$image_name == img & !is.na(auto_d$.r), ]
    if (nrow(M) == 0 || nrow(A) == 0) next
    D <- sqrt(outer(M$.r, A$.r, "-")^2 + outer(M$.c, A$.c, "-")^2)
    repeat {
      if (all(!is.finite(D)) || min(D, na.rm = TRUE) > tol_px) break
      ij <- which(D == min(D, na.rm = TRUE), arr.ind = TRUE)[1, ]
      pair_rows[[length(pair_rows) + 1]] <- data.frame(
        image_name = img, dist_um = D[ij[1], ij[2]] * pixel_size,
        m_row = M$.id[ij[1]], a_row = A$.id[ij[2]],
        stringsAsFactors = FALSE)
      D[ij[1], ] <- Inf; D[, ij[2]] <- Inf
    }
  }
  if (length(pair_rows) > 0) {
    pr <- dplyr::bind_rows(pair_rows)
    PAIRS <- pr          # kept for the like-for-like section below
    say("cells matched within %.1f um: %d", match_um, nrow(pr))
    keep_result("04_cells_matched_per_image",
                pr %>% dplyr::count(image_name, name = "matched") %>%
                  dplyr::right_join(per_image, by = "image_name") %>%
                  dplyr::mutate(matched = ifelse(is.na(matched), 0L, matched),
                         pct_of_manual = round(100 * matched /
                                                 pmax(Manual, 1), 1),
                         pct_of_auto = round(100 * matched /
                                               pmax(Automatic, 1), 1)) %>%
                  dplyr::select(image_name, animal_id, group, Manual,
                                Automatic, matched, pct_of_manual,
                                pct_of_auto) %>%
                  dplyr::arrange(group, animal_id, image_name),
                "Cells both methods agree are the same cell, within 5 um.")

    Mv <- manual_d[pr$m_row, matched$manual, drop = FALSE]
    Av <- auto_d[pr$a_row, matched$auto, drop = FALSE]
    names(Mv) <- metrics; names(Av) <- metrics
    paired <- dplyr::bind_rows(lapply(metrics, function(m) {
      x <- suppressWarnings(as.numeric(Mv[[m]]))
      y <- suppressWarnings(as.numeric(Av[[m]]))
      ok <- is.finite(x) & is.finite(y)
      if (sum(ok) < 3) return(NULL)
      x <- x[ok]; y <- y[ok]
      rel <- ifelse(abs(x) > .Machine$double.eps, abs(y - x) / abs(x), NA_real_)
      data.frame(metric = m, n = length(x), r = suppressWarnings(cor(x, y)),
                 mean_manual = mean(x), mean_auto = mean(y),
                 bias = mean(y - x),
                 median_abs_pct = 100 * median(rel, na.rm = TRUE),
                 stringsAsFactors = FALSE)
    })) %>% dplyr::arrange(desc(median_abs_pct)) %>%
      dplyr::mutate(dplyr::across(where(is.numeric), ~round(.x, 4)))
    keep_result("05_paired_metric_agreement", paired,
                "The same cell measured both ways; r near 1 with a small percentage is the same measurement.")
  }
}

# =====================================================================
# C  EVERY METRIC BY TREATMENT, WITHIN EACH METHOD
# =====================================================================

rule("C  METRIC BY TREATMENT")

# --- the same cells on both sides -----------------------------------
# The two methods can find much the same NUMBER of cells and still not
# find the same cells: here the totals are close, yet only about half of
# either set has a counterpart in the other. The per-animal ratio swings
# from 0.26 to 2.00, so the automatic run is both missing cells and
# adding its own, and not evenly between the groups. If what it adds is
# smaller than what was picked by hand, every size-related effect swings
# in one direction -- which is what the forest plot shows, with the whole
# skeleton family flipping sign together.
#
# Restricting BOTH methods to the cells they both found separates the two
# explanations. If the effects then agree, the measurements were never
# the problem and the disagreement is about WHICH CELLS are in the set.
cells_matched <- NULL
if (exists("PAIRS") && !is.null(PAIRS) && nrow(PAIRS) > 0) {
  mk <- manual_d[PAIRS$m_row, , drop = FALSE]
  ak <- auto_d[PAIRS$a_row, , drop = FALSE]
  cells_matched <- dplyr::bind_rows(
    std(mk, matched$manual, metrics), std(ak, matched$auto, metrics)) %>%
    dplyr::mutate(method = factor(method,
                                  levels = c("Manual", "Automatic")),
                  group = factor(group,
                                 levels = c("Sham", "Vehicle", "NL-1")))
  for (m in metrics) {
    if (!is.numeric(cells_matched[[m]])) {
      cells_matched[[m]] <- suppressWarnings(as.numeric(cells_matched[[m]]))
    }
  }
  say("like-for-like set: %d cells per method", nrow(PAIRS))
}

# --- what the cells each method found ALONE look like -----------------
# Knowing the disagreement is about selection does not say WHICH way. Two
# very different faults look the same in the totals: the automatic run
# adding objects that are not whole microglia, and the automatic run
# missing cells the eye picked. Both are happening here -- the per-animal
# counts swing above and below 1.0 -- so compare, within each method and
# group, the cells BOTH methods found against the ones that method found
# on its own. If a method's own cells are much smaller and less branched
# than the shared ones, that is what is moving its group mean.
unmatched_tbl <- NULL
if (exists("PAIRS") && !is.null(PAIRS) && nrow(PAIRS) > 0) {
  key_metrics <- intersect(
    c("mask_area_um2", "soma_area", "num_branches", "num_junctions",
      "total_skeleton_length_um", "longest_shortest_path_um",
      "hull_area_um2", "enclosing_radius", "mask_circularity"), metrics)
  mside <- std(manual_d, matched$manual, metrics)
  aside <- std(auto_d,   matched$auto,   metrics)
  mside$.shared <- manual_d$.id %in% PAIRS$m_row
  aside$.shared <- auto_d$.id   %in% PAIRS$a_row
  both_sides <- dplyr::bind_rows(mside, aside)

  unmatched_tbl <- dplyr::bind_rows(lapply(key_metrics, function(m) {
    dplyr::bind_rows(lapply(c("Manual", "Automatic"), function(meth) {
      dplyr::bind_rows(lapply(c("Vehicle", "NL-1"), function(g) {
        d <- both_sides[both_sides$method == meth &
                          as.character(both_sides$group) == g, , drop = FALSE]
        v <- suppressWarnings(as.numeric(d[[m]]))
        sh <- v[d$.shared & is.finite(v)]
        al <- v[!d$.shared & is.finite(v)]
        if (length(sh) < 3 || length(al) < 3) return(NULL)
        data.frame(
          metric = m, method = meth, group = g,
          n_shared = length(sh), n_alone = length(al),
          mean_shared = round(mean(sh), 3), mean_alone = round(mean(al), 3),
          alone_over_shared = round(mean(al) / mean(sh), 3),
          p = round(tryCatch(stats::t.test(sh, al)$p.value,
                             error = function(e) NA_real_), 4),
          stringsAsFactors = FALSE)
      }))
    }))
  }))

  if (!is.null(unmatched_tbl) && nrow(unmatched_tbl) > 0) {
    unmatched_tbl <- unmatched_tbl %>%
      dplyr::mutate(star = stars_of(p)) %>%
      dplyr::arrange(metric, group, method)
    keep_result("04b_cells_found_by_one_method_only", unmatched_tbl,
                paste("Within each method and group: the cells BOTH methods",
                      "found, against the ones that method found alone.",
                      "alone_over_shared well under 1 means that method's",
                      "own cells are smaller than the agreed ones -- the",
                      "direction that drags a group mean down."))
  }

  # Statistics can say the automatic run's own cells are blob-shaped; only
  # looking at one says whether it is a cell at all. Name them, worst first,
  # so they can be opened in MMPS rather than argued about from means.
  .want <- c("mask_area_um2", "num_branches", "mask_circularity",
             "total_skeleton_length_um", "soma_area")
  if (all(.want %in% names(both_sides))) {
    alone <- both_sides[both_sides$method == "Automatic" &
                          !both_sides$.shared, , drop = FALSE]
    if (nrow(alone) > 0) {
      alone <- alone[, c("image_name", "soma_id", "group", .want)]
      for (.c in .want) alone[[.c]] <- round(
        suppressWarnings(as.numeric(alone[[.c]])), 2)
      alone <- alone[order(alone$num_branches, alone$mask_circularity), ]
      keep_result("04c_automatic_only_cells", utils::head(alone, 40),
                  paste("The cells the automatic run found and the manual run",
                        "did not, fewest branches first. Open the first few in",
                        "MMPS: a normal soma with no processes is either not a",
                        "cell or one whose processes were never segmented, and",
                        "which it is decides whether to tighten the picker or",
                        "the mask step. Full list in the CSV."))
      utils::write.csv(alone,
                       file.path(path.expand(out_dir),
                                 "04c_automatic_only_cells_FULL.csv"),
                       row.names = FALSE)
    }
  }
}

treat_tbl <- dplyr::bind_rows(lapply(metrics, function(m) {
  dplyr::bind_rows(lapply(c("Manual", "Automatic"), function(meth) {
    d <- animal %>% dplyr::filter(method == meth) %>%
      dplyr::select(group, value = dplyr::all_of(m))
    s <- aov1(d, by = "group")
    pw <- aov1(d %>% dplyr::filter(group %in% c("Vehicle", "NL-1")),
               by = "group")
    sh <- d$value[d$group == "Sham"]
    ve <- d$value[d$group == "Vehicle"]
    nl <- d$value[d$group == "NL-1"]
    data.frame(metric = m, method = meth, F = s["F"], p = s["p"],
               p_nl1_vs_veh = pw["p"],
               g_veh_sham = hedges_g(ve, sh), g_nl1_sham = hedges_g(nl, sh),
               g_nl1_veh = hedges_g(nl, ve), stringsAsFactors = FALSE)
  }))
})) %>% dplyr::mutate(star = stars_of(p), star_nl1_veh = stars_of(p_nl1_vs_veh),
               method = factor(method, levels = c("Manual", "Automatic")))
keep_result("06_treatment_effect_by_method",
            treat_tbl %>% dplyr::mutate(dplyr::across(where(is.numeric), ~round(.x, 4))),
            "One-way ANOVA on treatment, run separately within each method.")

# --- two-way: treatment x method ---------------------------------------
two_way <- dplyr::bind_rows(lapply(metrics, function(m) {
  d <- animal %>% dplyr::select(animal_id, group, method,
                                value = dplyr::all_of(m))
  a <- aov2(d)
  mean_of <- function(meth, grp) {
    v <- d$value[d$method == meth & d$group == grp]
    if (length(v) == 0) NA_real_ else mean(v, na.rm = TRUE)
  }
  man_d <- mean_of("Manual", "NL-1") - mean_of("Manual", "Vehicle")
  aut_d <- mean_of("Automatic", "NL-1") - mean_of("Automatic", "Vehicle")
  pm <- treat_tbl$p_nl1_vs_veh[treat_tbl$metric == m &
                                 treat_tbl$method == "Manual"][1]
  pa <- treat_tbl$p_nl1_vs_veh[treat_tbl$metric == m &
                                 treat_tbl$method == "Automatic"][1]
  sig_m <- !is.na(pm) && pm < 0.05
  sig_a <- !is.na(pa) && pa < 0.05
  data.frame(
    metric = m,
    p_group = a["p_group"], p_method = a["p_method"],
    p_interaction = a["p_interaction"],
    p_interaction_rm = a["p_interaction_rm"],
    p_interaction_log = a["p_interaction_log"],
    p_interaction_z = a["p_interaction_z"],
    fold_change = a["fold_change"],
    nl1_minus_veh_manual = man_d, nl1_minus_veh_auto = aut_d,
    p_nl1_veh_manual = pm, p_nl1_veh_auto = pa,
    verdict = dplyr::case_when(
      is.na(pm) | is.na(pa) ~ "not testable",
      sig_m & sig_a & (man_d * aut_d) < 0 ~ "DIRECTION REVERSED",
      sig_m & !sig_a ~ "significant by hand only",
      !sig_m & sig_a ~ "significant automatically only",
      sig_m & sig_a ~ "agree, both significant",
      TRUE ~ "agree, neither"),
    stringsAsFactors = FALSE)
})) %>%
  dplyr::mutate(star_interaction = stars_of(p_interaction),
                star_interaction_rm = stars_of(p_interaction_rm)) %>%
  dplyr::arrange(p_interaction)

keep_result("06b_two_way_treatment_by_method",
            two_way %>% dplyr::mutate(dplyr::across(where(is.numeric),
                                                    ~round(.x, 4))),
            paste("Two-way ANOVA, value ~ treatment * method.",
                  "p_interaction is the test that matters: a small value",
                  "means the treatment effect is not the same under the two",
                  "methods. p_interaction_rm blocks on the animal, which is",
                  "the correct model since the same animals appear twice."))

keep_result("06c_two_way_summary",
            data.frame(
              question = c(
                "THE METHODS MEASURE DIFFERENT NUMBERS",
                "  the method shifts the value (p_method)",
                "  more than 2x apart",
                "  more than 5x apart",
                "THE TREATMENT EFFECT ITSELF",
                "  any treatment effect, pooled over methods",
                "  effect differs between methods (raw scale)",
                "    the same, blocked on animal",
                "    the same, on the log scale",
                "    the same, standardised within method",
                "  direction of NL-1 vs Vehicle reversed"),
              metrics_at_p_lt_0.05 = c(
                NA,
                sum(two_way$p_method < 0.05, na.rm = TRUE),
                sum(abs(log(pmax(two_way$fold_change, 1e-12))) >
                      log(2), na.rm = TRUE),
                sum(abs(log(pmax(two_way$fold_change, 1e-12))) >
                      log(5), na.rm = TRUE),
                NA,
                sum(two_way$p_group < 0.05, na.rm = TRUE),
                sum(two_way$p_interaction < 0.05, na.rm = TRUE),
                sum(two_way$p_interaction_rm < 0.05, na.rm = TRUE),
                sum(two_way$p_interaction_log < 0.05, na.rm = TRUE),
                sum(two_way$p_interaction_z < 0.05, na.rm = TRUE),
                sum(two_way$verdict == "DIRECTION REVERSED")),
              of_total = nrow(two_way)),
            paste("Two questions, and they are not the same one.",
                  "The top block asks whether the two methods produce the",
                  "same NUMBER; the bottom asks whether they produce the",
                  "same TREATMENT EFFECT. A metric measured eight times",
                  "larger under one method can still show the same (flat)",
                  "treatment effect under both, which is why the",
                  "interaction alone does not detect it."))

# The metrics where the two methods are not measuring the same quantity,
# whatever they then say about treatment.
keep_result("06e_method_scale_difference",
            two_way %>%
              dplyr::select(metric, fold_change, p_method,
                            p_interaction, p_interaction_log,
                            p_interaction_z) %>%
              dplyr::mutate(
                how_far_apart = dplyr::case_when(
                  is.na(fold_change) ~ "not comparable",
                  abs(log(pmax(fold_change, 1e-12))) > log(5) ~
                    "MORE THAN 5x",
                  abs(log(pmax(fold_change, 1e-12))) > log(2) ~
                    "more than 2x",
                  abs(log(pmax(fold_change, 1e-12))) > log(1.2) ~
                    "20-100% apart",
                  TRUE ~ "within 20%")) %>%
              dplyr::arrange(dplyr::desc(abs(log(pmax(fold_change,
                                                      1e-12))))) %>%
              dplyr::mutate(dplyr::across(where(is.numeric),
                                          ~round(.x, 4))),
            paste("fold_change is the automatic mean over the manual mean.",
                  "1 means the two agree; 0.13 means the automatic run",
                  "reports an eighth of the manual value for the same",
                  "cells. Anything past 2x is not the same measurement,",
                  "however well the treatment calls agree."))

keep_result("06d_conclusion_changes",
            two_way %>%
              dplyr::filter(verdict %in% c("DIRECTION REVERSED",
                                           "significant by hand only",
                                           "significant automatically only")) %>%
              dplyr::select(metric, verdict, p_nl1_veh_manual, p_nl1_veh_auto,
                            nl1_minus_veh_manual, nl1_minus_veh_auto,
                            p_interaction, p_interaction_rm) %>%
              dplyr::mutate(dplyr::across(where(is.numeric), ~round(.x, 4))),
            "Every metric whose NL-1 vs Vehicle conclusion is not the same under both methods.")

# --- what the effect looks like on the shared cells -------------------
if (!is.null(cells_matched)) {
  animal_mt <- cells_matched %>%
    dplyr::group_by(method, animal_id, group) %>%
    dplyr::summarise(dplyr::across(dplyr::all_of(metrics),
                                   ~mean(.x, na.rm = TRUE)),
                     .groups = "drop")
  like <- dplyr::bind_rows(lapply(metrics, function(m) {
    row <- list(metric = m)
    for (meth in c("Manual", "Automatic")) {
      d <- animal_mt %>% dplyr::filter(method == meth) %>%
        dplyr::select(group, value = dplyr::all_of(m))
      ve <- d$value[d$group == "Vehicle"]; nl <- d$value[d$group == "NL-1"]
      row[[paste0("g_matched_", tolower(substr(meth, 1, 3)))]] <-
        hedges_g(nl, ve)
    }
    full <- treat_tbl %>% dplyr::filter(metric == m)
    row$g_all_man <- full$g_nl1_veh[full$method == "Manual"][1]
    row$g_all_aut <- full$g_nl1_veh[full$method == "Automatic"][1]
    as.data.frame(row, stringsAsFactors = FALSE)
  })) %>%
    dplyr::mutate(
      flip_all = !is.na(g_all_man) & !is.na(g_all_aut) &
        g_all_man * g_all_aut < 0,
      flip_matched = !is.na(g_matched_man) & !is.na(g_matched_aut) &
        g_matched_man * g_matched_aut < 0)

  keep_result("18_like_for_like_effects",
              like %>% dplyr::mutate(dplyr::across(where(is.numeric),
                                                   ~round(.x, 3))),
              paste("Hedges' g on ALL the cells each method found, and on",
                    "only the cells both found. If the flips disappear on",
                    "the shared cells, the disagreement is about which",
                    "cells are included, not how they are measured."))

  ok <- like %>% dplyr::filter(!is.na(g_matched_man), !is.na(g_matched_aut),
                               !is.na(g_all_man), !is.na(g_all_aut))
  keep_result("19_like_for_like_summary",
              data.frame(
                comparison = c("all cells each method found",
                               "only the cells both found"),
                metrics = nrow(ok),
                pearson_r = c(round(cor(ok$g_all_man, ok$g_all_aut), 3),
                              round(cor(ok$g_matched_man,
                                        ok$g_matched_aut), 3)),
                median_abs_diff = c(
                  round(median(abs(ok$g_all_aut - ok$g_all_man)), 3),
                  round(median(abs(ok$g_matched_aut -
                                     ok$g_matched_man)), 3)),
                sign_flips = c(sum(ok$flip_all), sum(ok$flip_matched))),
              paste("The second row is the test. Agreement that improves",
                    "when the cell sets are made the same says the",
                    "measurements agree and the SELECTION does not."))

  lf <- like %>%
    dplyr::select(metric, g_matched_man, g_matched_aut) %>%
    tidyr::pivot_longer(-metric, names_to = "method", values_to = "g") %>%
    dplyr::mutate(method = ifelse(grepl("man$", method), "Manual",
                                  "Automatic"),
                  method = factor(method,
                                  levels = c("Manual", "Automatic"))) %>%
    dplyr::filter(!is.na(g))
  if (nrow(lf) > 0) {
    lf$metric <- factor(lf$metric,
                        levels = like %>% dplyr::arrange(g_matched_man) %>%
                          dplyr::pull(metric))
    keep_fig(ggplot(lf, aes(g, metric, colour = method)) +
               geom_vline(xintercept = 0, linetype = "dashed",
                          colour = "grey50") +
               geom_point(size = 1.8, alpha = 0.85) +
               scale_colour_manual(values = method_colors, name = NULL) +
               labs(x = "Hedges' g, NL-1 vs Vehicle, SHARED CELLS ONLY",
                    y = NULL) +
               theme_classic(base_size = 9) +
               theme(axis.text.y = element_text(size = 5),
                     legend.position = "top"),
             name = "effect size on the cells both methods found")
  }
}

# One page per metric: animal means by treatment, the two methods side by
# side, the omnibus result over each panel and a bracket where NL-1
# differs from Vehicle.
# Printed under each panel: whether the treatment effect differs between
# the methods, which is the thing the two panels are there to compare.
# Manual against Automatic WITHIN each treatment -- the brackets drawn on
# every panel. This is a simple effect, not the interaction: it asks
# whether the two methods give different numbers for the Vehicle animals,
# and separately for the NL-1 animals. A metric can fail both of these
# and still show no interaction, which is exactly the skeleton case.
simple_tbl <- dplyr::bind_rows(lapply(metrics, function(m) {
  d <- animal %>% dplyr::select(method, group, animal_id,
                                value = dplyr::all_of(m)) %>%
    dplyr::filter(!is.na(value))
  if (nrow(d) < 4) return(NULL)
  dplyr::bind_rows(lapply(levels(droplevels(factor(d$group))), function(g) {
    dg <- d[d$group == g, ]
    st <- aov1(dg %>% dplyr::select(method, value), by = "method")
    mm <- mean(dg$value[dg$method == "Manual"], na.rm = TRUE)
    ma <- mean(dg$value[dg$method == "Automatic"], na.rm = TRUE)
    pr <- NA_real_
    w <- tidyr::pivot_wider(dg[, c("animal_id", "method", "value")],
                            names_from = method, values_from = value)
    if (all(c("Manual", "Automatic") %in% names(w))) {
      ok <- is.finite(w$Manual) & is.finite(w$Automatic)
      if (sum(ok) >= 3) {
        pr <- tryCatch(stats::t.test(w$Manual[ok], w$Automatic[ok],
                                     paired = TRUE)$p.value,
                       error = function(e) NA_real_)
      }
    }
    data.frame(metric = m, group = g, mean_manual = mm, mean_auto = ma,
               fold_change = ifelse(abs(mm) > .Machine$double.eps,
                                    ma / mm, NA_real_),
               F = st["F"], p = st["p"], p_paired = pr,
               stringsAsFactors = FALSE)
  }))
})) %>% dplyr::mutate(star = stars_of(p), star_paired = stars_of(p_paired))

keep_result("06f_method_within_treatment",
            simple_tbl %>% dplyr::arrange(p) %>%
              dplyr::mutate(dplyr::across(where(is.numeric), ~round(.x, 4))),
            paste("Manual against Automatic inside each treatment group --",
                  "the brackets on every metric panel. p is the one-way",
                  "ANOVA those asterisks come from; p_paired is the same",
                  "comparison blocked on the animal, which is the correct",
                  "test since the same animals appear under both methods."))

keep_result("06g_method_within_treatment_summary",
            simple_tbl %>% dplyr::group_by(group) %>%
              dplyr::summarise(
                metrics = dplyr::n(),
                differ_p_lt_0.05 = sum(p < 0.05, na.rm = TRUE),
                differ_paired = sum(p_paired < 0.05, na.rm = TRUE),
                .groups = "drop"),
            "How many metrics the two methods disagree on, within each treatment.")

cap_text <- function(m) {
  r <- two_way[two_way$metric == m, ]
  if (nrow(r) == 0) return("")
  fc <- r$fold_change[1]
  sprintf(paste("automatic / manual = %s   |   treatment x method",
                "interaction p = %s (log %s, standardised %s)   |   %s"),
          ifelse(is.na(fc), "NA", sprintf("%.2fx", fc)),
          ifelse(is.na(r$p_interaction[1]), "NA",
                 format(round(r$p_interaction[1], 3), nsmall = 3)),
          ifelse(is.na(r$p_interaction_log[1]), "NA",
                 format(round(r$p_interaction_log[1], 3), nsmall = 3)),
          ifelse(is.na(r$p_interaction_z[1]), "NA",
                 format(round(r$p_interaction_z[1], 3), nsmall = 3)),
          r$verdict[1])
}

metric_panel <- function(m) {
  d <- animal %>% dplyr::select(method, group, animal_id,
                                value = dplyr::all_of(m)) %>%
    dplyr::filter(!is.na(value))
  if (nrow(d) < 4) return(NULL)
  d$group <- droplevels(factor(d$group))
  d$method <- factor(d$method, levels = c("Manual", "Automatic"))
  if (dplyr::n_distinct(d$group) < 2) return(NULL)

  rng <- diff(range(d$value, na.rm = TRUE))
  if (!is.finite(rng) || rng == 0) rng <- max(abs(d$value), 1) * 0.1
  dodge <- 0.75
  off <- dodge / 4            # where each box sits either side of its tick
  lv <- levels(d$group)
  xof <- stats::setNames(seq_along(lv), lv)

  # --- method against method, inside each treatment -------------------
  # The comparison the two boxes in a pair are there to invite. It was
  # impossible to draw while the methods were in separate facets, so the
  # facets are gone and all four boxes share one panel.
  meth <- dplyr::bind_rows(lapply(lv, function(g) {
    dg <- d[d$group == g, ]
    st <- aov1(dg %>% dplyr::select(method, value), by = "method")
    pr <- NA_real_
    w <- tidyr::pivot_wider(dg[, c("animal_id", "method", "value")],
                            names_from = method, values_from = value)
    if (all(c("Manual", "Automatic") %in% names(w))) {
      ok <- is.finite(w$Manual) & is.finite(w$Automatic)
      if (sum(ok) >= 3) {
        pr <- tryCatch(stats::t.test(w$Manual[ok], w$Automatic[ok],
                                     paired = TRUE)$p.value,
                       error = function(e) NA_real_)
      }
    }
    data.frame(group = g, p = st["p"], p_paired = pr,
               top = max(dg$value, na.rm = TRUE), stringsAsFactors = FALSE)
  })) %>% dplyr::mutate(star = stars_of(p))

  mb <- meth[meth$star != "", , drop = FALSE]
  mb_path <- NULL
  if (nrow(mb) > 0) {
    mb$xc <- xof[mb$group]
    mb$ybar <- mb$top + rng * 0.06
    mb$ytick <- mb$ybar - rng * 0.025
    mb$ytxt <- mb$ybar + rng * 0.01
    mb_path <- dplyr::bind_rows(lapply(seq_len(nrow(mb)), function(i)
      data.frame(x = c(mb$xc[i] - off, mb$xc[i] - off,
                       mb$xc[i] + off, mb$xc[i] + off),
                 y = c(mb$ytick[i], mb$ybar[i], mb$ybar[i], mb$ytick[i]),
                 grp = paste0("m", i))))
  }

  # --- treatment against treatment, inside each method ----------------
  tb <- treat_tbl %>% dplyr::filter(metric == m, star_nl1_veh != "")
  tb_path <- NULL
  if (nrow(tb) > 0 && all(c("Vehicle", "NL-1") %in% lv)) {
    base_y <- max(d$value, na.rm = TRUE) + rng * 0.16
    tb$k <- seq_len(nrow(tb))
    tb$sgn <- ifelse(tb$method == "Manual", -off, off)
    tb$ybar <- base_y + (tb$k - 1) * rng * 0.1
    tb$ytick <- tb$ybar - rng * 0.025
    tb$ytxt <- tb$ybar + rng * 0.01
    tb$x1 <- xof[["Vehicle"]] + tb$sgn
    tb$x2 <- xof[["NL-1"]] + tb$sgn
    tb_path <- dplyr::bind_rows(lapply(seq_len(nrow(tb)), function(i)
      data.frame(x = c(tb$x1[i], tb$x1[i], tb$x2[i], tb$x2[i]),
                 y = c(tb$ytick[i], tb$ybar[i], tb$ybar[i], tb$ytick[i]),
                 grp = paste0("t", i))))
    tb$xmid <- (tb$x1 + tb$x2) / 2
  }

  p <- ggplot(d, aes(x = group, y = value, fill = method)) +
    geom_boxplot(position = position_dodge(width = dodge), width = 0.6,
                 alpha = 0.55, outlier.shape = NA) +
    geom_point(position = position_jitterdodge(jitter.width = 0.12,
                                               dodge.width = dodge),
               size = 1.5, alpha = 0.8, colour = "grey20") +
    scale_fill_manual(values = method_colors, name = NULL) +
    scale_y_continuous(expand = expansion(mult = c(0.06, 0.3))) +
    labs(x = NULL, y = m, caption = cap_text(m)) +
    theme_classic(base_size = 12) +
    theme(legend.position = "top",
          plot.caption = element_text(hjust = 0, size = 8, colour = "grey30"))

  if (!is.null(mb_path)) {
    p <- p + geom_path(data = mb_path, inherit.aes = FALSE, linewidth = 0.4,
                       aes(x = x, y = y, group = grp)) +
      geom_text(data = mb, inherit.aes = FALSE, fontface = "bold",
                size = 4.5, vjust = 0,
                aes(x = xc, y = ytxt, label = star))
  }
  if (!is.null(tb_path)) {
    p <- p + geom_path(data = tb_path, inherit.aes = FALSE, linewidth = 0.4,
                       colour = "grey35", aes(x = x, y = y, group = grp)) +
      geom_text(data = tb, inherit.aes = FALSE, fontface = "bold",
                size = 4, vjust = 0, colour = "grey25",
                aes(x = xmid, y = ytxt, label = star_nl1_veh))
  }
  p
}

metric_figs <- Filter(Negate(is.null), lapply(metrics, metric_panel))
say("metric panels drawn: %d", length(metric_figs))

# =====================================================================
# D  INJURY AXIS
# =====================================================================

rule("D  INJURY AXIS")

inj_animal <- NULL
inj_cells <- NULL
pca_note <- list()

# The axis is anchored on two groups. Sham to Vehicle is the one the main
# analysis uses, but a day-1 set that contains no Sham has no such anchor
# and the whole section used to skip. Vehicle to NL-1 answers the same
# question about the METHOD -- does the automatic run place a cell at the
# same point along the axis -- so it is used when Sham is absent, and the
# figures are labelled for whichever was used rather than both being
# called an injury score.
anchor_pair <- function(groups) {
  g <- unique(as.character(groups))
  if (all(c("Sham", "Vehicle") %in% g)) return(c("Sham", "Vehicle"))
  if (all(c("Vehicle", "NL-1") %in% g)) return(c("Vehicle", "NL-1"))
  NULL
}
ANCHORS <- anchor_pair(cells$group)
AXIS_LABEL <- if (is.null(ANCHORS)) "Axis score" else
  if (identical(ANCHORS, c("Sham", "Vehicle"))) "Injury score" else
    "Vehicle-to-NL-1 axis score"

injury_for <- function(meth) {
  sub <- as.data.frame(cells %>% dplyr::filter(method == meth))
  fm <- sub[, metrics, drop = FALSE]
  keep <- names(fm)[vapply(fm, function(x) {
    s <- sd(x, na.rm = TRUE)
    is.finite(s) && s > 0 && mean(is.na(x)) < 0.30
  }, logical(1))]
  cc <- complete.cases(sub[, keep])
  if (sum(cc) < 30) return(NULL)
  sub <- sub[cc, ]
  Z <- scale(sub[, keep])
  pca <- prcomp(Z, center = FALSE, scale. = FALSE)
  ve <- 100 * pca$sdev^2 / sum(pca$sdev^2)
  k <- which(cumsum(ve) >= var_target)[1]
  if (is.na(k)) k <- length(ve)
  M <- pca$x[, seq_len(k), drop = FALSE]

  mis <- rep(NA_real_, nrow(sub)); res <- rep(NA_real_, nrow(sub))
  # Held out one animal at a time: an animal must not help define the axis
  # it is then scored on.
  for (a in unique(sub$animal_id)) {
    ia <- which(sub$animal_id == a)
    ih <- which(sub$animal_id != a)
    if (length(ih) < 10) next
    sdv <- apply(M[ih, , drop = FALSE], 2, sd)
    sdv[!is.finite(sdv) | sdv == 0] <- 1
    ctr <- colMeans(M[ih, , drop = FALSE])
    Zh <- sweep(sweep(M[ih, , drop = FALSE], 2, ctr, "-"), 2, sdv, "/")
    Za <- sweep(sweep(M[ia, , drop = FALSE], 2, ctr, "-"), 2, sdv, "/")
    gh <- as.character(sub$group[ih]); idh <- sub$animal_id[ih]
    s_rows <- which(gh == ANCHORS[1]); v_rows <- which(gh == ANCHORS[2])
    if (dplyr::n_distinct(idh[s_rows]) < min_anchor_n ||
        dplyr::n_distinct(idh[v_rows]) < min_anchor_n) next
    cen <- function(rows) {
      rs <- rowsum(Zh[rows, , drop = FALSE], idh[rows])
      colMeans(rs / as.vector(table(idh[rows])[rownames(rs)]))
    }
    cS <- cen(s_rows); cV <- cen(v_rows)
    axis_v <- cV - cS
    L2 <- sum(axis_v^2)
    if (!is.finite(L2) || L2 == 0) next
    D <- sweep(Za, 2, cS, "-")
    prj <- as.vector(D %*% axis_v) / L2
    mis[ia] <- prj
    res[ia] <- sqrt(pmax(rowSums(D^2) - (prj * sqrt(L2))^2, 0)) / sqrt(L2)
  }
  out <- sub[, c("animal_id", "group", "image_name", "soma_id", "method")]
  out$mis <- mis; out$res <- res
  out$PC1 <- pca$x[, 1]; out$PC2 <- pca$x[, 2]
  out <- out[!is.na(out$mis), ]
  if (nrow(out) == 0) return(NULL)
  sham_mis <- out$mis[out$group == ANCHORS[1]]
  if (length(sham_mis) < 5) return(NULL)
  tau <- as.numeric(quantile(sham_mis, inj_quantile, na.rm = TRUE))
  if (!is.finite(tau)) return(NULL)
  out$tau <- tau
  out$injured <- out$mis > tau
  pca_note[[meth]] <<- sprintf("%s: %d PCs for %d%% of variance, PC1 %.1f%%",
                               meth, k, var_target, ve[1])
  out
}

inj_list <- if (is.null(ANCHORS)) list() else
  Filter(Negate(is.null), lapply(c("Manual", "Automatic"), injury_for))
if (!is.null(ANCHORS)) {
  say("axis anchored %s -> %s, so the score is \"%s\"",
      ANCHORS[1], ANCHORS[2], AXIS_LABEL)
  if (!identical(ANCHORS, c("Sham", "Vehicle"))) {
    say("  (no Sham animals in this set, so Vehicle stands in as the low")
    say("   anchor; the question here is whether the two METHODS place a")
    say("   cell at the same point, which does not need Sham)")
  }
}

if (length(inj_list) < 2) {
  say("The axis needs two anchor groups under both methods.")
  say("It could not be built for at least one of them, so it is skipped.")
  say("Groups present: manual {%s}, automatic {%s}",
      paste(sort(unique(as.character(cells$group[cells$method == "Manual"]))),
            collapse = ", "),
      paste(sort(unique(as.character(cells$group[cells$method == "Automatic"]))),
            collapse = ", "))
} else {
  inj_cells <- dplyr::bind_rows(inj_list) %>%
    dplyr::mutate(method = factor(method, levels = c("Manual", "Automatic")),
           group = factor(group, levels = c("Sham", "Vehicle", "NL-1")))
  for (nm in names(pca_note)) say("%s", pca_note[[nm]])

  inj_animal <- inj_cells %>%
    dplyr::group_by(method, animal_id, group) %>%
    dplyr::summarise(n_cells = n(), mis_mean = mean(mis, na.rm = TRUE),
              res_mean = mean(res, na.rm = TRUE),
              pct_injured = 100 * mean(injured, na.rm = TRUE),
              .groups = "drop")
  keep_result("07_injury_score_per_animal",
              inj_animal %>% dplyr::mutate(dplyr::across(where(is.numeric), ~round(.x, 3))),
              "Projection onto the Sham->Vehicle axis, holding out one animal at a time.")

  readouts <- c("mis_mean", "pct_injured", "res_mean")
  labels_rd <- c(AXIS_LABEL, "% past the anchor threshold",
                 "Off-axis component")
  inj_tests <- dplyr::bind_rows(lapply(seq_along(readouts), function(i) {
    dplyr::bind_rows(lapply(c("Manual", "Automatic"), function(meth) {
      d <- inj_animal %>% dplyr::filter(method == meth) %>%
        dplyr::select(group, value = dplyr::all_of(readouts[i]))
      s_all <- aov1(d, by = "group")
      s_vn <- aov1(d %>% dplyr::filter(group %in% c("Vehicle", "NL-1")),
                   by = "group")
      data.frame(readout = labels_rd[i], method = meth,
                 F_all = s_all["F"], p_all = s_all["p"],
                 F_nl1_veh = s_vn["F"], p_nl1_veh = s_vn["p"],
                 g_nl1_veh = hedges_g(d$value[d$group == "NL-1"],
                                      d$value[d$group == "Vehicle"]),
                 stringsAsFactors = FALSE)
    }))
  })) %>% dplyr::mutate(star_all = stars_of(p_all),
                 star_nl1_veh = stars_of(p_nl1_veh))
  keep_result("08_injury_score_tests",
              inj_tests %>% dplyr::mutate(dplyr::across(where(is.numeric), ~round(.x, 4))),
              "Vehicle vs NL-1 on each injury readout, within each method.")

  cen2 <- inj_cells %>% dplyr::group_by(method, group) %>%
    dplyr::summarise(PC1 = mean(PC1), PC2 = mean(PC2), .groups = "drop")
  arrow_df <- cen2 %>% dplyr::filter(group %in% c("Sham", "Vehicle")) %>%
    tidyr::pivot_wider(names_from = group, values_from = c(PC1, PC2))

  p_pca <- ggplot(inj_cells, aes(PC1, PC2)) +
    geom_point(aes(color = group, shape = injured), alpha = 0.5, size = 1.2) +
    stat_ellipse(aes(color = group), level = 0.95, linewidth = 0.6) +
    facet_wrap(~method) +
    scale_color_manual(values = group_colors, name = NULL) +
    scale_shape_manual(values = c(`FALSE` = 1, `TRUE` = 16), name = "Injured") +
    labs(x = "PC1", y = "PC2") +
    theme_classic(base_size = 12) +
    theme(legend.position = "top",
          strip.background = element_rect(fill = "grey90"),
          strip.text = element_text(face = "bold"))
  if (all(c("PC1_Sham", "PC1_Vehicle") %in% names(arrow_df))) {
    p_pca <- p_pca +
      geom_segment(data = arrow_df, inherit.aes = FALSE, linewidth = 0.9,
                   colour = "black",
                   arrow = arrow(length = unit(0.18, "cm")),
                   aes(x = PC1_Sham, y = PC2_Sham,
                       xend = PC1_Vehicle, yend = PC2_Vehicle))
  }
  keep_fig(p_pca,
           name = "PCA with the injury axis and injured cells")

  keep_fig(ggplot(inj_cells, aes(mis, fill = group, color = group)) +
             geom_density(alpha = 0.22, linewidth = 0.7) +
             geom_vline(data = inj_cells %>% dplyr::distinct(method, tau),
                        inherit.aes = FALSE, linetype = "dashed",
                        colour = "grey35", aes(xintercept = tau)) +
             facet_wrap(~method, scales = "free_y") +
             scale_fill_manual(values = group_colors, name = NULL) +
             scale_color_manual(values = group_colors, name = NULL) +
             coord_cartesian(xlim = as.numeric(
               quantile(inj_cells$mis, c(.005, .995), na.rm = TRUE))) +
             labs(x = AXIS_LABEL, y = "Density") +
             theme_classic(base_size = 12) +
             theme(legend.position = "top",
                   strip.background = element_rect(fill = "grey90"),
                   strip.text = element_text(face = "bold")),
           name = "injury score distribution")

  for (i in seq_along(readouts)) {
    d <- inj_animal %>% dplyr::select(method, group, value = dplyr::all_of(readouts[i]))
    tt <- inj_tests %>% dplyr::filter(readout == labels_rd[i])
    rng <- diff(range(d$value, na.rm = TRUE))
    if (!is.finite(rng) || rng == 0) rng <- 1
    tops <- d %>% dplyr::group_by(method) %>%
      dplyr::summarise(top = max(value, na.rm = TRUE), .groups = "drop")
    br <- tt %>% dplyr::filter(star_nl1_veh != "") %>%
      dplyr::left_join(tops, by = "method") %>%
      dplyr::mutate(ybar = top + rng * 0.07, ytick = ybar - rng * 0.025,
             ytxt = ybar + rng * 0.015)
    brdf <- if (nrow(br) == 0) NULL else
      dplyr::bind_rows(lapply(seq_len(nrow(br)), function(j)
        data.frame(method = br$method[j], x = c(2, 2, 3, 3),
                   y = c(br$ytick[j], br$ybar[j], br$ybar[j], br$ytick[j]),
                   grp = j)))
    p <- ggplot(d, aes(group, value, fill = group)) +
      geom_boxplot(alpha = 0.55, width = 0.62, outlier.shape = NA) +
      geom_point(size = 1.7, alpha = 0.75,
                 position = position_jitter(width = 0.09, height = 0)) +
      facet_wrap(~method) +
      scale_fill_manual(values = group_colors, guide = "none") +
      scale_y_continuous(expand = expansion(mult = c(0.06, 0.2))) +
      labs(x = NULL, y = labels_rd[i]) +
      theme_classic(base_size = 12) +
      theme(strip.background = element_rect(fill = "grey90"),
            strip.text = element_text(face = "bold"))
    if (!is.null(brdf)) {
      p <- p + geom_path(data = brdf, inherit.aes = FALSE, linewidth = 0.4,
                         aes(x = x, y = y, group = grp)) +
        geom_text(data = br, inherit.aes = FALSE, fontface = "bold", size = 5,
                  vjust = 0, aes(x = 2.5, y = ytxt, label = star_nl1_veh))
    }
    keep_fig(p, name = sprintf("injury readout: %s", labels_rd[i]))
  }
}

# =====================================================================
# D2  EVERYTHING ELSE THE MAIN ANALYSIS DRAWS, SPLIT BY METHOD
# =====================================================================

rule("D2  THE MAIN ANALYSIS'S OWN FIGURES, BY METHOD")

# --- the heatmap, both ways and the difference -----------------------
# Hedges' g per metric per comparison, as the main analysis draws it,
# but faceted by method so the two can be read against each other, plus
# a third panel of what moved.
comp_levels <- c("Vehicle vs Sham", "NL-1 vs Sham", "NL-1 vs Vehicle")
hm <- treat_tbl %>%
  dplyr::select(metric, method, g_veh_sham, g_nl1_sham, g_nl1_veh, p) %>%
  tidyr::pivot_longer(dplyr::starts_with("g_"), names_to = "comparison",
                      values_to = "fill") %>%
  dplyr::mutate(comparison = dplyr::recode(comparison,
                                           g_veh_sham = "Vehicle vs Sham",
                                           g_nl1_sham = "NL-1 vs Sham",
                                           g_nl1_veh = "NL-1 vs Vehicle"),
                comparison = factor(comparison, levels = comp_levels),
                star = stars_of(p),
                fill_clamp = pmax(pmin(fill, 1.5), -1.5)) %>%
  dplyr::filter(!is.na(fill))

if (nrow(hm) > 0) {
  ord <- hm %>% dplyr::filter(method == "Manual",
                              comparison == "NL-1 vs Vehicle") %>%
    dplyr::arrange(fill) %>% dplyr::pull(metric)
  hm$metric <- factor(hm$metric,
                      levels = unique(c(ord, sort(unique(hm$metric)))))
  keep_fig(ggplot(hm, aes(comparison, metric, fill = fill_clamp)) +
             geom_tile(colour = "grey85", linewidth = 0.3) +
             geom_text(aes(label = star), fontface = "bold", size = 3) +
             facet_wrap(~method) +
             scale_fill_gradient2(low = "#2166AC", mid = "grey90",
                                  high = "#B2182B", midpoint = 0,
                                  limits = c(-1.5, 1.5),
                                  oob = scales::squish, name = "Hedges' g") +
             labs(x = NULL, y = NULL) +
             theme_classic(base_size = 10) +
             theme(axis.text.x = element_text(angle = 45, hjust = 1, size = 7),
                   axis.text.y = element_text(size = 5),
                   panel.grid = element_blank()),
           name = "heatmap: Hedges' g by method")

  dh <- hm %>% dplyr::select(metric, comparison, method, fill) %>%
    tidyr::pivot_wider(names_from = method, values_from = fill) %>%
    dplyr::mutate(delta = Automatic - Manual,
                  dc = pmax(pmin(delta, 1), -1)) %>%
    dplyr::filter(!is.na(delta))
  if (nrow(dh) > 0) {
    keep_fig(ggplot(dh, aes(comparison, metric, fill = dc)) +
               geom_tile(colour = "grey85", linewidth = 0.3) +
               scale_fill_gradient2(low = "#2166AC", mid = "grey95",
                                    high = "#B2182B", midpoint = 0,
                                    limits = c(-1, 1), oob = scales::squish,
                                    name = "g automatic\nminus manual") +
               labs(x = NULL, y = NULL) +
               theme_classic(base_size = 10) +
               theme(axis.text.x = element_text(angle = 45, hjust = 1,
                                                size = 7),
                     axis.text.y = element_text(size = 5),
                     panel.grid = element_blank()),
             name = "heatmap: what the method moved")
  }
}

# --- the effect sizes as a forest, the way the main analysis shows them
fo <- treat_tbl %>% dplyr::filter(!is.na(g_nl1_veh)) %>%
  dplyr::select(metric, method, g_nl1_veh)
if (nrow(fo) > 0) {
  fo$metric <- factor(fo$metric,
                      levels = fo %>% dplyr::filter(method == "Manual") %>%
                        dplyr::arrange(g_nl1_veh) %>% dplyr::pull(metric) %>%
                        unique())
  keep_fig(ggplot(fo %>% dplyr::filter(!is.na(metric)),
                  aes(g_nl1_veh, metric, colour = method)) +
             geom_vline(xintercept = 0, linetype = "dashed",
                        colour = "grey50") +
             geom_point(size = 1.8, alpha = 0.85) +
             scale_colour_manual(values = method_colors, name = NULL) +
             labs(x = "Hedges' g, NL-1 vs Vehicle", y = NULL) +
             theme_classic(base_size = 9) +
             theme(axis.text.y = element_text(size = 5),
                   legend.position = "top"),
           name = "effect size per metric, both methods")
}

# --- PCA: scree and loadings, per method -----------------------------
# Fitted separately within each method, which is the only way to ask
# whether the automatic run finds the same structure rather than whether
# it sits somewhere else inside one shared fit.
pca_fits <- list()
for (meth in c("Manual", "Automatic")) {
  sub <- as.data.frame(cells %>% dplyr::filter(method == meth))
  fm <- sub[, metrics, drop = FALSE]
  kp <- names(fm)[vapply(fm, function(x) {
    sdv <- sd(x, na.rm = TRUE)
    is.finite(sdv) && sdv > 0 && mean(is.na(x)) < 0.30
  }, logical(1))]
  cc <- complete.cases(sub[, kp])
  if (sum(cc) < 30) next
  pca_fits[[meth]] <- list(
    pca = prcomp(scale(sub[cc, kp]), center = FALSE, scale. = FALSE),
    meta = sub[cc, c("animal_id", "group", "method")], keep = kp)
}

if (length(pca_fits) > 0) {
  scree <- dplyr::bind_rows(lapply(names(pca_fits), function(meth) {
    v <- pca_fits[[meth]]$pca$sdev^2
    v <- 100 * v / sum(v)
    n <- min(15, length(v))
    data.frame(method = meth, PC = seq_len(n), variance = v[seq_len(n)])
  }))
  keep_fig(ggplot(scree, aes(factor(PC), variance, fill = method)) +
             geom_col(position = position_dodge(width = 0.8), width = 0.7,
                      alpha = 0.85) +
             scale_fill_manual(values = method_colors, name = NULL) +
             labs(x = "Principal component", y = "Variance explained (%)") +
             theme_classic(base_size = 11) +
             theme(legend.position = "top"),
           name = "PCA scree, both methods")

  load_df <- dplyr::bind_rows(lapply(names(pca_fits), function(meth) {
    r <- pca_fits[[meth]]$pca$rotation
    dplyr::bind_rows(lapply(1:min(3, ncol(r)), function(i)
      data.frame(method = meth, PC = paste0("PC", i),
                 feature = rownames(r), loading = r[, i],
                 stringsAsFactors = FALSE)))
  })) %>% dplyr::group_by(method, PC) %>%
    dplyr::slice_max(abs(loading), n = 8, with_ties = FALSE) %>%
    dplyr::ungroup()
  keep_fig(ggplot(load_df, aes(loading, reorder(feature, loading),
                               fill = loading > 0)) +
             geom_col(alpha = 0.85, width = 0.7) +
             geom_vline(xintercept = 0, colour = "grey30", linewidth = 0.4) +
             ggplot2::facet_wrap(~method + PC, scales = "free_y", ncol = 3) +
             scale_fill_manual(values = c(`TRUE` = "#B2182B",
                                          `FALSE` = "#2166AC"),
                               guide = "none") +
             labs(x = "Loading", y = NULL) +
             theme_classic(base_size = 9) +
             theme(axis.text.y = element_text(size = 6),
                   strip.background = element_rect(fill = "grey90"),
                   strip.text = element_text(face = "bold", size = 8)),
           name = "PCA loadings, top 8 per PC")

  # Do the two methods find the same axes at all?
  if (all(c("Manual", "Automatic") %in% names(pca_fits))) {
    kp <- intersect(pca_fits$Manual$keep, pca_fits$Automatic$keep)
    rows <- lapply(1:3, function(i) {
      a <- pca_fits$Manual$pca$rotation[kp, i]
      b <- pca_fits$Automatic$pca$rotation[kp, i]
      data.frame(PC = paste0("PC", i), abs_r = abs(cor(a, b)),
                 reads_as = ifelse(abs(cor(a, b)) > 0.9, "same axis",
                            ifelse(abs(cor(a, b)) > 0.7, "similar",
                                   "different")))
    })
    keep_result("15_pca_loading_agreement",
                dplyr::bind_rows(rows) %>%
                  dplyr::mutate(abs_r = round(abs_r, 3)),
                paste("Each method's PCA fitted on its own cells, then the",
                      "axes compared. A low correlation means the two are",
                      "not describing the same structure, whatever their",
                      "scores then show."))
  }

  # Scores, coloured three ways, as the main analysis draws them.
  sc <- dplyr::bind_rows(lapply(names(pca_fits), function(meth) {
    x <- pca_fits[[meth]]$pca$x
    cbind(pca_fits[[meth]]$meta,
          data.frame(PC1 = x[, 1], PC2 = x[, 2],
                     PC3 = if (ncol(x) >= 3) x[, 3] else NA_real_))
  })) %>% dplyr::mutate(method = factor(method,
                                        levels = c("Manual", "Automatic")))
  for (pr in list(c("PC1", "PC2"), c("PC1", "PC3"))) {
    if (all(!is.na(sc[[pr[2]]]))) {
      keep_fig(ggplot(sc, aes_string(pr[1], pr[2], colour = "group")) +
                 geom_point(alpha = 0.45, size = 1.1) +
                 stat_ellipse(level = 0.95, linewidth = 0.6) +
                 facet_wrap(~method) +
                 scale_colour_manual(values = group_colors, name = NULL) +
                 theme_classic(base_size = 12) +
                 theme(legend.position = "top",
                       strip.background = element_rect(fill = "grey90"),
                       strip.text = element_text(face = "bold")),
               name = sprintf("PCA %s vs %s by treatment", pr[1], pr[2]))
    }
  }
}

# --- sensitivity: does the axis result hold across settings? ---------
if (!is.null(inj_animal) && !is.null(ANCHORS)) {
  grid <- expand.grid(var_target = c(70, 80, 90),
                      quant = c(0.90, 0.95, 0.99))
  sens <- dplyr::bind_rows(lapply(seq_len(nrow(grid)), function(i) {
    vt <- grid$var_target[i]; q <- grid$quant[i]
    old_vt <- var_target; old_q <- inj_quantile
    var_target <<- vt; inj_quantile <<- q
    out <- tryCatch(Filter(Negate(is.null),
                           lapply(c("Manual", "Automatic"), injury_for)),
                    error = function(e) list())
    var_target <<- old_vt; inj_quantile <<- old_q
    if (length(out) < 2) return(NULL)
    dplyr::bind_rows(out) %>%
      dplyr::group_by(method, animal_id, group) %>%
      dplyr::summarise(mis_mean = mean(mis, na.rm = TRUE),
                       pct = 100 * mean(injured, na.rm = TRUE),
                       .groups = "drop") %>%
      dplyr::group_by(method) %>%
      dplyr::summarise(
        g = hedges_g(mis_mean[group == levels(droplevels(factor(group)))[2]],
                     mis_mean[group == levels(droplevels(factor(group)))[1]]),
        mean_score = mean(mis_mean, na.rm = TRUE),
        mean_pct = mean(pct, na.rm = TRUE), .groups = "drop") %>%
      dplyr::mutate(var_target = vt, quant = q)
  }))
  if (!is.null(sens) && nrow(sens) > 0) {
    keep_result("16_axis_sensitivity",
                sens %>% dplyr::mutate(dplyr::across(where(is.numeric),
                                                     ~round(.x, 3))),
                paste("The axis rebuilt at every combination of variance",
                      "target and threshold quantile. What matters is",
                      "whether the two methods move together as the",
                      "settings change, not the value at any one of them."))
    keep_fig(ggplot(sens, aes(factor(var_target), factor(quant),
                              fill = mean_score)) +
               geom_tile(colour = "white", linewidth = 0.4) +
               geom_text(aes(label = round(mean_score, 2)), size = 3) +
               facet_wrap(~method) +
               scale_fill_gradient2(low = "#2166AC", mid = "grey92",
                                    high = "#B2182B", midpoint = 0,
                                    name = "mean score") +
               labs(x = "Cumulative variance target (%)",
                    y = "Threshold quantile") +
               theme_classic(base_size = 10) +
               theme(strip.background = element_rect(fill = "grey90"),
                     strip.text = element_text(face = "bold")),
             name = "axis sensitivity grid")
  }
}

# --- permutation null on the treatment label, within each method -----
# The main analysis asks whether its treatment difference could have come
# from chance. Asked here inside each method, so the two nulls can be
# compared rather than one borrowed for both.
if (!is.null(inj_animal)) {
  set.seed(42)
  n_perm <- 500
  perm <- dplyr::bind_rows(lapply(c("Manual", "Automatic"), function(meth) {
    d <- inj_animal %>% dplyr::filter(method == meth)
    d$group <- droplevels(factor(d$group))
    if (dplyr::n_distinct(d$group) < 2) return(NULL)
    lv <- levels(d$group)
    obs <- mean(d$mis_mean[d$group == lv[2]], na.rm = TRUE) -
      mean(d$mis_mean[d$group == lv[1]], na.rm = TRUE)
    null <- vapply(seq_len(n_perm), function(b) {
      g <- sample(d$group)
      mean(d$mis_mean[g == lv[2]], na.rm = TRUE) -
        mean(d$mis_mean[g == lv[1]], na.rm = TRUE)
    }, numeric(1))
    data.frame(method = meth, stat = null, obs = obs,
               stringsAsFactors = FALSE)
  }))
  if (!is.null(perm) && nrow(perm) > 0) {
    pp <- perm %>% dplyr::group_by(method) %>%
      dplyr::summarise(obs = dplyr::first(obs),
                       p_perm = (1 + sum(abs(stat) >=
                                           abs(dplyr::first(obs)))) /
                         (1 + dplyr::n()), .groups = "drop")
    keep_result("17_axis_permutation",
                pp %>% dplyr::mutate(dplyr::across(where(is.numeric),
                                                   ~round(.x, 4))),
                paste("The treatment labels shuffled", n_perm, "times",
                      "inside each method. A method that reaches",
                      "significance only on the raw test and not here is",
                      "reporting noise."))
    keep_fig(ggplot(perm, aes(stat)) +
               geom_histogram(bins = 40, fill = "grey80", colour = "white") +
               geom_vline(data = pp, inherit.aes = FALSE, colour = "#B2182B",
                          linewidth = 0.8, aes(xintercept = obs)) +
               facet_wrap(~method, scales = "free") +
               labs(x = "NL-1 minus Vehicle on the axis", y = "Count") +
               theme_classic(base_size = 11) +
               theme(strip.background = element_rect(fill = "grey90"),
                     strip.text = element_text(face = "bold")),
             name = "permutation null, by method")
  }
}

# =====================================================================
# E  MORPHOTYPES
# =====================================================================

rule("E  MORPHOTYPES")

req <- c("soma_area", "mask_area", "roundness", "eccentricity")
if (!all(req %in% names(cells))) {
  say("skipped: needs %s", paste(req, collapse = ", "))
} else {
  ph_levels <- c("Ramified", "Reactive", "Amoeboid", "Rod")
  pcells <- cells %>%
    dplyr::mutate(scr = ifelse(mask_area > 0, soma_area / mask_area, NA),
           phenotype = dplyr::case_when(
             scr > 0.50 & roundness > 0.45 ~ "Amoeboid",
             roundness < 0.15 & eccentricity > 0.85 ~ "Rod",
             scr > 0.35 ~ "Reactive", TRUE ~ "Ramified"),
           phenotype = factor(phenotype, levels = ph_levels))
  pcells <- audit(pcells, "phenotype table")
  ap <- pcells %>% dplyr::count(method, animal_id, group, phenotype, name = "n") %>%
    dplyr::group_by(method, animal_id, group) %>%
    dplyr::mutate(pct = 100 * n / sum(n)) %>% dplyr::ungroup() %>%
    tidyr::complete(tidyr::nesting(method, animal_id, group), phenotype,
             fill = list(n = 0, pct = 0))
  # tidyr::nesting() leaves a packed column in some tidyr versions; flatten and
  # check before anything groups by it.
  ap <- audit(ap, "phenotype shares")

  keep_result("09_morphotype_tests",
              dplyr::bind_rows(lapply(ph_levels, function(ph) {
                dplyr::bind_rows(lapply(c("Manual", "Automatic"), function(meth) {
                  d <- ap %>% dplyr::filter(phenotype == ph,
                                            method == meth) %>%
                    dplyr::select(group, value = pct)
                  s <- aov1(d, by = "group")
                  s2 <- aov1(d %>% dplyr::filter(group %in%
                                                   c("Vehicle", "NL-1")),
                             by = "group")
                  data.frame(phenotype = ph, method = meth,
                             F = round(s["F"], 3), p = round(s["p"], 4),
                             star = stars_of(s["p"]),
                             p_nl1_veh = round(s2["p"], 4),
                             star_nl1_veh = stars_of(s2["p"]),
                             stringsAsFactors = FALSE)
                }))
              })), NULL)
  keep_result("10_morphotype_shares",
              ap %>% dplyr::group_by(method, group, phenotype) %>%
                dplyr::summarise(pct = round(mean(pct, na.rm = TRUE), 1),
                          .groups = "drop") %>%
                tidyr::pivot_wider(names_from = method, values_from = pct),
              "Mean % of an animal's cells in each class.")

  keep_fig(ggplot(pcells %>% dplyr::count(method, group, phenotype) %>%
                    dplyr::group_by(method, group) %>%
                    dplyr::mutate(pct = 100 * n / sum(n)) %>% dplyr::ungroup(),
                  aes(group, pct, fill = phenotype)) +
             geom_col(width = 0.7, alpha = 0.85) +
             facet_wrap(~method) +
             scale_fill_manual(values = c("Ramified" = "#64B5F6",
                                          "Reactive" = "#FFB74D",
                                          "Amoeboid" = "#AB47BC",
                                          "Rod" = "#81C784"), name = NULL) +
             labs(x = NULL, y = "% of cells") +
             theme_classic(base_size = 12) +
             theme(legend.position = "top",
                   strip.background = element_rect(fill = "grey90"),
                   strip.text = element_text(face = "bold")),
           name = "morphotype shares, stacked")

  for (ph in ph_levels) {
    keep_fig(ggplot(ap %>% dplyr::filter(phenotype == ph),
                    aes(group, pct, fill = group)) +
               geom_boxplot(alpha = 0.55, width = 0.62, outlier.shape = NA) +
               geom_point(size = 1.5, alpha = 0.75,
                          position = position_jitter(width = 0.09,
                                                     height = 0)) +
               facet_wrap(~method) +
               scale_fill_manual(values = group_colors, guide = "none") +
               labs(x = NULL, y = sprintf("%% %s", ph)) +
               theme_classic(base_size = 12) +
               theme(strip.background = element_rect(fill = "grey90"),
                     strip.text = element_text(face = "bold")),
             name = sprintf("morphotype: %% %s", ph))
  }
}

# =====================================================================
# F  WHICH CONCLUSIONS MOVED
# =====================================================================

rule("F  AGREEMENT")

agree <- treat_tbl %>%
  dplyr::select(metric, method, p, g_nl1_veh) %>%
  tidyr::pivot_wider(names_from = method, values_from = c(p, g_nl1_veh)) %>%
  dplyr::mutate(call = dplyr::case_when(
    is.na(p_Manual) | is.na(p_Automatic) ~ "not testable",
    p_Manual < 0.05 & p_Automatic < 0.05 ~ "both significant",
    p_Manual >= 0.05 & p_Automatic >= 0.05 ~ "neither",
    p_Manual < 0.05 ~ "LOST by automatic",
    TRUE ~ "GAINED by automatic"),
    delta_g = g_nl1_veh_Automatic - g_nl1_veh_Manual,
    sign_flip = !is.na(g_nl1_veh_Manual) & !is.na(g_nl1_veh_Automatic) &
      (g_nl1_veh_Manual * g_nl1_veh_Automatic) < 0) %>%
  dplyr::arrange(factor(call, levels = c("LOST by automatic", "GAINED by automatic",
                                  "both significant", "neither",
                                  "not testable")), metric)
keep_result("11_agreement_by_metric",
            agree %>% dplyr::mutate(dplyr::across(where(is.numeric), ~round(.x, 4))),
            "The treatment call under each method, metric by metric.")
keep_result("12_agreement_summary", agree %>% dplyr::count(call, name = "metrics"),
            NULL)

ok_g <- agree %>% dplyr::filter(!is.na(g_nl1_veh_Manual),
                                !is.na(g_nl1_veh_Automatic))
if (nrow(ok_g) >= 3) {
  keep_result("13_effect_size_agreement",
              data.frame(
                metrics = nrow(ok_g),
                pearson_r = round(cor(ok_g$g_nl1_veh_Manual,
                                      ok_g$g_nl1_veh_Automatic), 3),
                median_abs_change_in_g = round(
                  median(abs(ok_g$delta_g), na.rm = TRUE), 3),
                sign_flips = sum(ok_g$sign_flip, na.rm = TRUE)),
              "How closely the NL-1 vs Vehicle effect sizes track each other.")
  keep_fig(ggplot(ok_g, aes(g_nl1_veh_Manual, g_nl1_veh_Automatic)) +
             geom_abline(slope = 1, intercept = 0, linetype = "dashed",
                         colour = "grey50") +
             geom_hline(yintercept = 0, linewidth = 0.3, colour = "grey75") +
             geom_vline(xintercept = 0, linewidth = 0.3, colour = "grey75") +
             geom_point(size = 2, alpha = 0.75, colour = "#2C3E50") +
             labs(x = "Hedges' g, manual", y = "Hedges' g, automatic") +
             theme_classic(base_size = 12),
           name = "effect size, manual against automatic")
}

# =====================================================================
# FIGURES
# =====================================================================

all_figs <- c(FIGS, metric_figs)
all_names <- c(ifelse(FIG_NAMES == "", "(figure)", FIG_NAMES),
               sprintf("metric: %s", metrics[seq_along(metric_figs)]))

pdf(fig_path, width = 8, height = 5.2, onefile = TRUE)
for (p in all_figs) print(p)
invisible(dev.off())
say("\nfigures written to %s (%d pages)", fig_path, length(all_figs))

keep_result("14_figure_index",
            data.frame(figure = seq_along(all_figs), shows = all_names),
            "Page number in the PDF, and position in the Plots pane.")

# Drawn in the Plots pane as well as the file. Under Rscript there is no
# screen device, so this would only fill Rplots.pdf in the working
# directory with a second copy of what is already in out_dir.
if (isTRUE(show_plots)) {
  say("drawing %d figures in the Plots pane; use its arrows to page back",
      length(all_figs))
  for (p in all_figs) print(p)
} else {
  say("not an interactive session, so the figures are only in the PDF")
  say("(set show_plots <- TRUE at the top to draw them as well)")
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
  write.csv(r$df, file.path(path.expand(out_dir), paste0(nm, ".csv")),
            row.names = FALSE)
}

rule("VERDICT")

n_test <- sum(agree$call %in% c("both significant", "neither",
                                "LOST by automatic", "GAINED by automatic"))
n_same <- sum(agree$call %in% c("both significant", "neither"))
say("metrics compared                %d", nrow(agree))
say("testable under both methods     %d", n_test)
say("same significance call          %d  (%.0f%%)", n_same,
    100 * n_same / max(n_test, 1))
say("significant only by hand        %d",
    sum(agree$call == "LOST by automatic"))
say("significant only automatically  %d",
    sum(agree$call == "GAINED by automatic"))
say("effect changed sign             %d", sum(agree$sign_flip, na.rm = TRUE))
say("")
say("ARE THE TWO METHODS MEASURING THE SAME THING?")
.lfc <- abs(log(pmax(two_way$fold_change, 1e-12)))
say("  metrics the method shifts (p<0.05)          %d of %d",
    sum(two_way$p_method < 0.05, na.rm = TRUE), nrow(two_way))
say("  more than 2x apart                          %d",
    sum(.lfc > log(2), na.rm = TRUE))
say("  more than 5x apart                          %d",
    sum(.lfc > log(5), na.rm = TRUE))
.worst <- two_way[order(-.lfc), c("metric", "fold_change")]
.worst <- .worst[!is.na(.worst$fold_change), ]
if (nrow(.worst) > 0) {
  say("  furthest apart:")
  for (i in seq_len(min(6, nrow(.worst)))) {
    say("    %-34s %.2fx", .worst$metric[i], .worst$fold_change[i])
  }
}
say("")
if (exists("like") && is.data.frame(like)) {
  .ok <- like[!is.na(like$g_matched_man) & !is.na(like$g_matched_aut) &
                !is.na(like$g_all_man) & !is.na(like$g_all_aut), ]
  if (nrow(.ok) > 2) {
    say("  WHICH CELLS, OR HOW THEY ARE MEASURED?")
    say("    on all the cells each method found: r %.2f, %d sign flips",
        cor(.ok$g_all_man, .ok$g_all_aut), sum(.ok$flip_all))
    say("    on only the cells both found:       r %.2f, %d sign flips",
        cor(.ok$g_matched_man, .ok$g_matched_aut), sum(.ok$flip_matched))
    if (cor(.ok$g_matched_man, .ok$g_matched_aut) >
        cor(.ok$g_all_man, .ok$g_all_aut) + 0.1) {
      say("    The effects agree once the cell sets are the same, so the")
      say("    measurements were not the problem -- the SELECTION is. The")
      say("    automatic run adds cells, unevenly between the groups, and")
      say("    that is what moves the effect.")
      # Which way, though. Saying "selection" leaves two opposite faults
      # on the table: picking things that are not cells, and missing cells
      # that are. mask_area on the cells each method found ALONE tells them
      # apart, so print it here rather than leaving it in a table.
      if (exists("unmatched_tbl") && !is.null(unmatched_tbl)) {
        .u <- unmatched_tbl[unmatched_tbl$metric == "mask_area_um2", ]
        if (nrow(.u) > 0) {
          say("")
          say("    Size of the cells each method found ALONE, against the")
          say("    ones both agreed on (1.00 = no different):")
          for (i in seq_len(nrow(.u))) {
            say("      %-9s %-7s %3d alone  %.2fx the shared cells %s",
                .u$group[i], .u$method[i], .u$n_alone[i],
                .u$alone_over_shared[i], .u$star[i])
          }
        }
      }
    } else {
      say("    Matching the cell sets does not reconcile them, so the")
      say("    difference is in the measurement itself, not the selection.")
    }
    say("")
  }
}
say("  method vs method INSIDE each treatment (the panel brackets):")
for (.g in unique(simple_tbl$group)) {
  .sub <- simple_tbl[simple_tbl$group == .g, ]
  say("    %-10s %d of %d metrics differ (p<0.05), %d blocked on animal",
      .g, sum(.sub$p < 0.05, na.rm = TRUE), nrow(.sub),
      sum(.sub$p_paired < 0.05, na.rm = TRUE))
}
say("  A metric this far apart is not the same measurement, whatever the")
say("  treatment calls then agree about. The interaction cannot see it:")
say("  it asks whether the TREATMENT difference changes, and a metric")
say("  eight times larger under one method is still equally flat in both.")
say("")
say("two-way, treatment x method:")
say("  treatment effect differs between methods   %d of %d metrics",
    sum(two_way$p_interaction < 0.05, na.rm = TRUE), nrow(two_way))
say("  the same, blocked on animal                %d of %d metrics",
    sum(two_way$p_interaction_rm < 0.05, na.rm = TRUE), nrow(two_way))
say("  NL-1 vs Vehicle direction reversed         %d",
    sum(two_way$verdict == "DIRECTION REVERSED"))
.changed <- two_way$metric[two_way$verdict %in%
                             c("DIRECTION REVERSED",
                               "significant by hand only",
                               "significant automatically only")]
if (length(.changed) > 0) {
  say("  metrics whose conclusion is not the same: %s",
      paste(utils::head(.changed, 12), collapse = ", "))
  if (length(.changed) > 12) say("  ... and %d more, in 06d",
                                 length(.changed) - 12)
} else {
  say("  every testable metric reaches the same conclusion either way")
}
if (!is.null(paired)) {
  say("paired cells compared           %d", paired$n[1])
  say("median disagreement on those    %.1f%%",
      median(paired$median_abs_pct, na.rm = TRUE))
}
if (!is.null(inj_animal)) {
  it <- RESULTS[["08_injury_score_tests"]]$df
  say("\ninjury score, NL-1 vs Vehicle:")
  for (i in seq_len(nrow(it))) {
    say("  %-20s %-9s p=%s %s", it$readout[i], it$method[i],
        format(it$p_nl1_veh[i]), it$star_nl1_veh[i])
  }
}
say("\nevery table above is also a CSV in %s", path.expand(out_dir))
say("A metric that shifts but keeps its call is a different ruler, not a")
say("different answer. The ones that matter are LOST, GAINED and sign flips.")

rule("DONE")
