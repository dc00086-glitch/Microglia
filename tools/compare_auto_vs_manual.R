########################################################################
# DOES THE AUTOMATIC PIPELINE CHANGE THE ANSWER?
#
# Day 1 only. One dataset picked, outlined and QA'd by hand; one by the
# Full Automatic Run. The question is not "are the numbers identical" --
# they cannot be, the two runs do not even find the same cells -- but
# "does any conclusion move".
#
# PART 0  Load, harmonise column names, report what matched
# PART 1  Inventory: what each method found
# PART 2  Paired cells: the same soma measured both ways
# PART 3  Per-metric method effect, animal level
# PART 4  Treatment effect WITHIN each method, and whether the calls agree
# PART 5  Heatmaps: Hedges' g by method, and the difference
# PART 6  Morphotype proportions by method
# PART 7  PCA: pooled scores by method, and loading agreement
# PART 8  Permutation null on the method label
# PART 9  Verdict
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

manual_path <- "/Volumes/Expansion/CCI Young Rat NL1 Study Data/Raw Data/MicrogliaMorphology63x.csv"
auto_path   <- "/Users/dc00086/Desktop/MMPS Test/Output/MicrogliaMorphologyResults.csv"

auto_day     <- "1"        # the timepoint the automatic run covered
auto_anatomy <- "Cortex"   # the region it covered
pixel_size   <- 0.104      # um/px, for reading soma_id coordinates
match_um     <- 5.0        # two somas this close are taken to be one cell
out_dir      <- "~/Desktop/AutoVsManual"

group_colors <- c("Sham" = "#A6A6A6", "Vehicle" = "#C4714A", "NL-1" = "#3D7FA6")
method_colors <- c("Manual" = "#2C3E50", "Automatic" = "#E07B54")

dir.create(path.expand(out_dir), showWarnings = FALSE, recursive = TRUE)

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

aov1 <- function(df, value_col = "value", by = "group") {
  d <- df[!is.na(df[[value_col]]), c(value_col, by)]
  names(d) <- c("v", "g")
  d$g <- droplevels(factor(d$g))
  if (dplyr::n_distinct(d$g) < 2) return(c(F = NA, p = NA))
  n <- table(d$g)
  if (any(n < 2)) return(c(F = NA, p = NA))
  fit <- tryCatch(lm(v ~ g, data = d), error = function(e) NULL)
  if (is.null(fit)) return(c(F = NA, p = NA))
  at <- anova(fit)
  c(F = at["g", "F value"], p = at["g", "Pr(>F)"])
}

say <- function(...) cat(sprintf(...), "\n", sep = "")
rule <- function(t) {
  cat("\n", strrep("=", 70), "\n", t, "\n", strrep("=", 70), "\n", sep = "")
}

# =====================================================================
# PART 0: LOAD AND HARMONISE
# =====================================================================

rule("PART 0  LOADING")

for (p in c(manual_path, auto_path)) {
  if (!file.exists(p)) stop("Not found: ", p)
}

manual <- read.csv(manual_path, check.names = FALSE, stringsAsFactors = FALSE)
auto   <- read.csv(auto_path,   check.names = FALSE, stringsAsFactors = FALSE)

say("manual sheet : %d rows, %d columns", nrow(manual), ncol(manual))
say("automatic run: %d rows, %d columns", nrow(auto), ncol(auto))

# check.names = FALSE keeps the header exactly as written, duplicates and
# all -- and a duplicated name makes df[, "x"] return a two-column frame
# instead of a vector, which lands much later as "Argument 'x' is not a
# vector: list" from whatever first tries to use it. Caught and named here
# instead, keeping the first copy of each.
dedupe <- function(df, what) {
  dup <- unique(names(df)[duplicated(names(df))])
  if (length(dup) > 0) {
    say("\n%s has %d duplicated column name(s); keeping the first of each:",
        what, length(dup))
    print(dup)
    df <- df[, !duplicated(names(df)), drop = FALSE]
  }
  blank <- which(is.na(names(df)) | trimws(names(df)) == "")
  if (length(blank) > 0) df <- df[, -blank, drop = FALSE]
  df
}
manual <- dedupe(manual, "the manual sheet")
auto <- dedupe(auto, "the automatic run")

# MMPS writes the measurement columns unprefixed; the master sheet carries
# them with the prefix of whichever Fiji plugin produced them. Rather than
# hard-code a mapping that silently rots when a column is renamed, match
# each automatic column to a manual one by its own name or by that name
# under a known prefix, and print what matched and what did not.
prefixes <- c("", "sholl_", "skel_", "skel_mask_", "fractal_", "hull_")

match_col <- function(nm, pool) {
  cand <- paste0(prefixes, nm)
  hit <- cand[cand %in% pool]
  if (length(hit)) return(hit[1])
  # last resort: a manual column ending in _<nm>
  tail_hit <- pool[grepl(paste0("(^|_)", nm, "$"), pool)]
  if (length(tail_hit) == 1) return(tail_hit)
  NA_character_
}

auto_num <- names(auto)[vapply(auto, is.numeric, logical(1))]
meta_cols <- c("animal_id", "treatment", "group", "day", "Day", "image_name",
               "soma_id", "soma_idx", "area_um2", "target_area_um2",
               "mask_name", "soma_group", "anatomy", "pixel_size")
auto_num <- setdiff(auto_num, meta_cols)

map_tbl <- data.frame(
  auto = auto_num,
  manual = vapply(auto_num, match_col, character(1), pool = names(manual)),
  stringsAsFactors = FALSE)

matched <- map_tbl[!is.na(map_tbl$manual), ]
unmatched <- map_tbl[is.na(map_tbl$manual), ]

# A loose tail match can send two automatic columns to one manual column.
# Left alone that produces two columns with the same name, which is the
# same list-column fault by another route.
clash <- matched$manual[duplicated(matched$manual)]
if (length(clash) > 0) {
  say("\nthese manual columns were claimed by more than one automatic")
  say("column; keeping the first and leaving the rest uncompared:")
  print(matched[matched$manual %in% clash, ])
  matched <- matched[!duplicated(matched$manual), ]
}
# And never let a measurement collide with one of the keys.
bad_key <- matched$manual %in% c("animal_id", "group", "day", "image_name",
                                 "soma_id", "method")
if (any(bad_key)) {
  say("\ndropping %d metric(s) whose name collides with a key column",
      sum(bad_key))
  matched <- matched[!bad_key, ]
}

say("\nmetrics matched between the two files: %d", nrow(matched))
if (nrow(unmatched) > 0) {
  say("metrics present only in the automatic run (not compared): %d",
      nrow(unmatched))
  print(unmatched$auto)
}
only_manual <- setdiff(
  names(manual)[vapply(manual, is.numeric, logical(1))],
  c(meta_cols, matched$manual))
if (length(only_manual) > 0) {
  say("metrics present only in the manual sheet (not compared): %d",
      length(only_manual))
}

metrics <- matched$manual

# --- bring both to one long table ------------------------------------

prep_common <- function(df, which_method) {
  df$animal_id <- fix_animal(df$animal_id)
  gcol <- if ("group" %in% names(df)) df$group else df$treatment
  df$group <- recode_group(gcol)
  df$method <- which_method
  df
}

manual <- prep_common(manual, "Manual")
auto   <- prep_common(auto, "Automatic")

if (!"anatomy" %in% names(auto)) auto$anatomy <- auto_anatomy
if (!"day" %in% names(auto)) auto$day <- auto_day
auto$day <- as.character(auto$day)
manual$day <- as.character(if ("day" %in% names(manual)) manual$day else manual$Day)
manual$day[manual$group == "Sham"] <- "Sham"
auto$day[auto$group == "Sham"] <- "Sham"

# The automatic run covered one region and one timepoint, so the manual
# side is cut to the same animals rather than the same day label -- Sham
# animals carry the day "Sham" and would otherwise be dropped.
animals <- intersect(unique(auto$animal_id), unique(manual$animal_id))
if (length(animals) == 0) {
  stop("No animal_id appears in both files. Check the metadata entered ",
       "for the automatic run against the master sheet.")
}
say("\nanimals in both files: %d", length(animals))
missing_auto <- setdiff(unique(manual$animal_id[manual$day %in%
                                                c(auto_day, "Sham") &
                                                manual$anatomy == auto_anatomy]),
                        animals)
if (length(missing_auto) > 0) {
  say("animals in the manual day-%s set with no automatic run: %s",
      auto_day, paste(missing_auto, collapse = ", "))
}

# Animal, region AND timepoint. In this design an injured animal belongs
# to one day, so filtering on the animal alone would usually be enough --
# but "usually" is how a day-7 cell ends up in a day-1 comparison with
# nothing to show that it did. Sham carries the day "Sham" and is kept.
keep_rows <- function(df) {
  d <- df[df$animal_id %in% animals, , drop = FALSE]
  if ("anatomy" %in% names(d)) d <- d[d$anatomy == auto_anatomy, , drop = FALSE]
  d[d$day %in% c(auto_day, "Sham"), , drop = FALSE]
}
manual_d <- keep_rows(manual)
auto_d <- keep_rows(auto)
say("\nrows kept for the comparison: manual %d, automatic %d",
    nrow(manual_d), nrow(auto_d))
say("days present: manual {%s}, automatic {%s}",
    paste(sort(unique(manual_d$day)), collapse = ", "),
    paste(sort(unique(auto_d$day)), collapse = ", "))
say("groups present: manual {%s}, automatic {%s}",
    paste(sort(unique(manual_d$group)), collapse = ", "),
    paste(sort(unique(auto_d$group)), collapse = ", "))
if (nrow(manual_d) == 0 || nrow(auto_d) == 0) {
  stop("One side has no rows after filtering to animal, region and day. ",
       "Check auto_day and auto_anatomy against the master sheet.")
}

# One row per cell: the largest mask, as the main script does.
largest_mask <- function(d) {
  if (!all(c("image_name", "soma_id", "target_area_um2") %in% names(d))) return(d)
  d %>% group_by(image_name, soma_id) %>%
    slice_max(target_area_um2, n = 1, with_ties = FALSE) %>% ungroup()
}
manual_d <- largest_mask(manual_d)
auto_d <- largest_mask(auto_d)

std <- function(d, cols_from, cols_to) {
  out <- d[, c("animal_id", "group", "day", "image_name", "soma_id",
               "method", cols_from), drop = FALSE]
  names(out)[(ncol(out) - length(cols_to) + 1):ncol(out)] <- cols_to
  out
}
check_atomic <- function(d, what) {
  bad <- names(d)[!vapply(d, is.atomic, logical(1))]
  if (length(bad) > 0) {
    stop(what, ": these columns are not plain vectors, which usually means ",
         "the header repeats them: ", paste(bad, collapse = ", "))
  }
  d
}

cells <- bind_rows(
  check_atomic(std(manual_d, matched$manual, metrics), "manual sheet"),
  check_atomic(std(auto_d, matched$auto, metrics), "automatic run")) %>%
  mutate(method = factor(method, levels = c("Manual", "Automatic")),
         group = factor(group, levels = c("Sham", "Vehicle", "NL-1")))

# =====================================================================
# PART 1: WHAT EACH METHOD FOUND
# =====================================================================

rule("PART 1  WHAT EACH METHOD FOUND")

inv <- cells %>% count(method, group, animal_id, name = "cells") %>%
  group_by(method, group) %>%
  summarise(animals = n_distinct(animal_id), cells = sum(cells),
            per_animal = round(mean(cells), 1), .groups = "drop")
print(as.data.frame(inv))

per_animal <- cells %>% count(method, group, animal_id, name = "cells") %>%
  pivot_wider(names_from = method, values_from = cells, values_fill = 0) %>%
  mutate(difference = Automatic - Manual,
         ratio = round(ifelse(Manual > 0, Automatic / Manual, NA), 2))
say("\ncells per animal, each method:")
print(as.data.frame(per_animal))

cnt <- aov1(per_animal %>%
              pivot_longer(c(Manual, Automatic), names_to = "method",
                           values_to = "value") %>% as.data.frame(),
            by = "method")
say("\ncell count per animal, Manual vs Automatic: F=%.2f p=%.4f %s",
    cnt["F"], cnt["p"], stars_of(cnt["p"]))
say("A difference here is expected -- the automatic run finds a different")
say("set of cells. It matters only if it also moves the metrics below.")

p_count <- ggplot(per_animal %>%
                    pivot_longer(c(Manual, Automatic), names_to = "method",
                                 values_to = "cells") %>%
                    mutate(method = factor(method,
                                           levels = c("Manual", "Automatic"))),
                  aes(x = method, y = cells, fill = method)) +
  geom_boxplot(alpha = 0.5, width = 0.6, outlier.size = 1.2) +
  geom_point(size = 1.4, alpha = 0.6,
             position = position_jitter(width = 0.08, height = 0)) +
  scale_fill_manual(values = method_colors, guide = "none") +
  labs(x = NULL, y = "Cells per animal") +
  theme_classic(base_size = 12)
print(p_count)

# =====================================================================
# PART 2: THE SAME CELL, MEASURED BOTH WAYS
# =====================================================================

rule("PART 2  PAIRED CELLS")

# soma_id is "soma_<row>_<col>" in pixels, so two runs that found the same
# cell can be recognised by position. This is the strongest comparison
# available: it removes every difference that comes from the two runs
# measuring different cells, and leaves only the measurement itself.
parse_rc <- function(id) {
  m <- regmatches(id, regexec("^soma_(-?[0-9]+)_(-?[0-9]+)$", id))
  pick <- function(k) vapply(m, function(v)
    if (length(v) == 3) as.numeric(v[k]) else NA_real_, numeric(1))
  list(r = pick(2), c = pick(3))
}

# An explicit row id, because these are tibbles by now and tibbles carry
# no row names -- indexing the matched rows by name would silently return
# a frame of NAs rather than failing.
manual_d <- as.data.frame(manual_d); manual_d$.id <- seq_len(nrow(manual_d))
auto_d <- as.data.frame(auto_d);     auto_d$.id <- seq_len(nrow(auto_d))

mm <- parse_rc(manual_d$soma_id); manual_d$.r <- mm$r; manual_d$.c <- mm$c
aa <- parse_rc(auto_d$soma_id);   auto_d$.r <- aa$r;   auto_d$.c <- aa$c

pairable <- sum(!is.na(manual_d$.r)) > 0 && sum(!is.na(auto_d$.r)) > 0
paired <- NULL

if (!pairable) {
  say("soma ids do not carry coordinates in one of the files, so cells")
  say("cannot be paired. Everything below is unpaired.")
} else {
  tol_px <- match_um / pixel_size
  pair_rows <- list()
  for (img in intersect(unique(manual_d$image_name), unique(auto_d$image_name))) {
    M <- manual_d[manual_d$image_name == img & !is.na(manual_d$.r), ]
    A <- auto_d[auto_d$image_name == img & !is.na(auto_d$.r), ]
    if (nrow(M) == 0 || nrow(A) == 0) next
    D <- outer(M$.r, A$.r, "-")^2 + outer(M$.c, A$.c, "-")^2
    D <- sqrt(D)
    # Nearest first, each cell used once: a greedy match is enough at this
    # separation, since two somas within 5 um of each other are the same
    # cell and real neighbours sit much further apart.
    while (TRUE) {
      if (all(!is.finite(D)) || min(D, na.rm = TRUE) > tol_px) break
      ij <- which(D == min(D, na.rm = TRUE), arr.ind = TRUE)[1, ]
      pair_rows[[length(pair_rows) + 1]] <- data.frame(
        image_name = img,
        dist_um = D[ij[1], ij[2]] * pixel_size,
        m_row = M$.id[ij[1]], a_row = A$.id[ij[2]],
        stringsAsFactors = FALSE)
      D[ij[1], ] <- Inf; D[, ij[2]] <- Inf
    }
  }
  if (length(pair_rows) == 0) {
    say("no cells matched within %.1f um.", match_um)
  } else {
    pr <- bind_rows(pair_rows)
    say("cells matched within %.1f um: %d", match_um, nrow(pr))
    say("  of %d manual and %d automatic cells (%.0f%% / %.0f%%)",
        nrow(manual_d), nrow(auto_d),
        100 * nrow(pr) / nrow(manual_d), 100 * nrow(pr) / nrow(auto_d))
    say("  median separation %.2f um", median(pr$dist_um))

    Mv <- manual_d[pr$m_row, matched$manual, drop = FALSE]
    Av <- auto_d[pr$a_row, matched$auto, drop = FALSE]
    names(Mv) <- metrics; names(Av) <- metrics

    paired <- bind_rows(lapply(metrics, function(m) {
      x <- suppressWarnings(as.numeric(Mv[[m]]))
      y <- suppressWarnings(as.numeric(Av[[m]]))
      ok <- is.finite(x) & is.finite(y)
      if (sum(ok) < 3) return(NULL)
      x <- x[ok]; y <- y[ok]
      rel <- ifelse(abs(x) > .Machine$double.eps,
                    abs(y - x) / abs(x), NA_real_)
      data.frame(metric = m, n = length(x),
                 r = suppressWarnings(cor(x, y)),
                 mean_manual = mean(x), mean_auto = mean(y),
                 bias = mean(y - x),
                 median_abs_pct = 100 * median(rel, na.rm = TRUE),
                 g = hedges_g(y, x),
                 stringsAsFactors = FALSE)
    }))
    paired <- paired %>% arrange(desc(abs(median_abs_pct)))
    say("\nsame cell, both methods -- largest disagreements first:")
    print(as.data.frame(paired %>%
                          mutate(across(where(is.numeric), ~round(.x, 3)))),
          row.names = FALSE)
    say("\nr is the correlation across paired cells; median_abs_pct is the")
    say("typical disagreement as a percentage of the manual value. A metric")
    say("with r near 1 and a small percentage is measuring the same thing.")
    write.csv(paired, file.path(path.expand(out_dir), "paired_metrics.csv"),
              row.names = FALSE)
  }
}

# =====================================================================
# PART 3: METHOD EFFECT, ANIMAL LEVEL
# =====================================================================

rule("PART 3  DOES THE METHOD MOVE THE NUMBERS?")

animal <- cells %>%
  group_by(method, animal_id, group) %>%
  summarise(across(all_of(metrics), ~mean(.x, na.rm = TRUE)), .groups = "drop")

method_tbl <- bind_rows(lapply(metrics, function(m) {
  d <- animal %>% dplyr::select(method, group, animal_id, value = all_of(m))
  s <- aov1(as.data.frame(d), by = "method")
  mv <- d$value[d$method == "Manual"]; av <- d$value[d$method == "Automatic"]
  data.frame(metric = m, mean_manual = mean(mv, na.rm = TRUE),
             mean_auto = mean(av, na.rm = TRUE),
             pct_diff = 100 * (mean(av, na.rm = TRUE) - mean(mv, na.rm = TRUE)) /
               ifelse(abs(mean(mv, na.rm = TRUE)) > 0,
                      abs(mean(mv, na.rm = TRUE)), NA),
             g = hedges_g(av, mv), F_val = s["F"], p = s["p"],
             stringsAsFactors = FALSE)
})) %>% mutate(star = stars_of(p)) %>% arrange(p)

say("one-way ANOVA of each metric on method, animal means (n=%d animals):",
    length(animals))
print(as.data.frame(method_tbl %>%
                      mutate(across(where(is.numeric), ~round(.x, 4)))),
      row.names = FALSE)
write.csv(method_tbl, file.path(path.expand(out_dir), "method_effect.csv"),
          row.names = FALSE)

n_moved <- sum(method_tbl$p < 0.05, na.rm = TRUE)
say("\n%d of %d metrics differ by method at p<0.05.", n_moved, nrow(method_tbl))
say("This is the weakest of the three questions: a metric can shift and")
say("still leave every treatment comparison where it was.")

# =====================================================================
# PART 4: DO THE TREATMENT CONCLUSIONS AGREE?
# =====================================================================

rule("PART 4  DO THE TREATMENT CONCLUSIONS AGREE?")

comp_levels <- c("Vehicle vs Sham", "NL-1 vs Sham", "NL-1 vs Vehicle")

treat_tbl <- bind_rows(lapply(metrics, function(m) {
  bind_rows(lapply(levels(animal$method), function(meth) {
    d <- animal %>% dplyr::filter(method == meth) %>%
      dplyr::select(group, value = all_of(m))
    s <- aov1(as.data.frame(d), by = "group")
    sh <- d$value[d$group == "Sham"]
    ve <- d$value[d$group == "Vehicle"]
    nl <- d$value[d$group == "NL-1"]
    data.frame(metric = m, method = meth, F_val = s["F"], p = s["p"],
               g_veh_sham = hedges_g(ve, sh),
               g_nl1_sham = hedges_g(nl, sh),
               g_nl1_veh = hedges_g(nl, ve),
               stringsAsFactors = FALSE)
  }))
})) %>% mutate(star = stars_of(p))

agree <- treat_tbl %>%
  dplyr::select(metric, method, p, star, g_veh_sham, g_nl1_sham, g_nl1_veh) %>%
  pivot_wider(names_from = method,
              values_from = c(p, star, g_veh_sham, g_nl1_sham, g_nl1_veh)) %>%
  mutate(
    sig_manual = !is.na(p_Manual) & p_Manual < 0.05,
    sig_auto = !is.na(p_Automatic) & p_Automatic < 0.05,
    call = dplyr::case_when(
      is.na(p_Manual) | is.na(p_Automatic) ~ "not testable",
      sig_manual & sig_auto ~ "both significant",
      !sig_manual & !sig_auto ~ "neither",
      sig_manual & !sig_auto ~ "LOST by automatic",
      TRUE ~ "GAINED by automatic"),
    dg_nl1_veh = g_nl1_veh_Automatic - g_nl1_veh_Manual,
    sign_flip = !is.na(g_nl1_veh_Manual) & !is.na(g_nl1_veh_Automatic) &
      (g_nl1_veh_Manual * g_nl1_veh_Automatic) < 0)

say("one-way ANOVA on treatment, run separately within each method.")
say("The question is whether the CALL agrees, not whether p matches.\n")
print(as.data.frame(agree %>% count(call, name = "metrics")))

say("\nmetrics whose significance call changed:")
changed <- agree %>% dplyr::filter(call %in% c("LOST by automatic",
                                               "GAINED by automatic"))
if (nrow(changed) == 0) {
  say("  none")
} else {
  print(as.data.frame(changed %>%
                        dplyr::select(metric, call, p_Manual, p_Automatic,
                                      g_nl1_veh_Manual, g_nl1_veh_Automatic) %>%
                        mutate(across(where(is.numeric), ~round(.x, 4)))),
        row.names = FALSE)
}

say("\nmetrics where the NL-1 vs Vehicle effect changed sign:")
flips <- agree %>% dplyr::filter(sign_flip)
if (nrow(flips) == 0) say("  none") else
  print(as.data.frame(flips %>%
                        dplyr::select(metric, g_nl1_veh_Manual,
                                      g_nl1_veh_Automatic) %>%
                        mutate(across(where(is.numeric), ~round(.x, 3)))),
        row.names = FALSE)

say("\nagreement of the NL-1 vs Vehicle effect size across methods:")
ok_g <- agree %>% dplyr::filter(!is.na(g_nl1_veh_Manual),
                                !is.na(g_nl1_veh_Automatic))
if (nrow(ok_g) >= 3) {
  say("  Pearson r = %.3f over %d metrics",
      cor(ok_g$g_nl1_veh_Manual, ok_g$g_nl1_veh_Automatic), nrow(ok_g))
  say("  median |change in g| = %.3f",
      median(abs(ok_g$dg_nl1_veh), na.rm = TRUE))
}
write.csv(agree, file.path(path.expand(out_dir), "treatment_agreement.csv"),
          row.names = FALSE)

p_gg <- ggplot(ok_g, aes(x = g_nl1_veh_Manual, y = g_nl1_veh_Automatic)) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed",
              color = "grey50") +
  geom_hline(yintercept = 0, linewidth = 0.3, color = "grey70") +
  geom_vline(xintercept = 0, linewidth = 0.3, color = "grey70") +
  geom_point(size = 2, alpha = 0.7, color = "#2C3E50") +
  labs(x = "Hedges' g, manual", y = "Hedges' g, automatic") +
  theme_classic(base_size = 12)
print(p_gg)

# =====================================================================
# PART 5: THE HEATMAP, BOTH WAYS
# =====================================================================

rule("PART 5  HEATMAP")

hm <- treat_tbl %>%
  dplyr::select(metric, method, g_veh_sham, g_nl1_sham, g_nl1_veh, p) %>%
  pivot_longer(starts_with("g_"), names_to = "comparison", values_to = "fill") %>%
  mutate(comparison = dplyr::recode(comparison,
                                    g_veh_sham = "Vehicle vs Sham",
                                    g_nl1_sham = "NL-1 vs Sham",
                                    g_nl1_veh = "NL-1 vs Vehicle"),
         comparison = factor(comparison, levels = comp_levels),
         method = factor(method, levels = c("Manual", "Automatic")),
         star = stars_of(p),
         fill_clamp = pmax(pmin(fill, 1.5), -1.5)) %>%
  dplyr::filter(!is.na(fill))

ord <- hm %>% dplyr::filter(method == "Manual",
                            comparison == "NL-1 vs Vehicle") %>%
  arrange(fill) %>% pull(metric)
hm$metric <- factor(hm$metric, levels = unique(c(ord, sort(unique(hm$metric)))))

p_hm <- ggplot(hm, aes(x = comparison, y = metric, fill = fill_clamp)) +
  geom_tile(color = "grey85", linewidth = 0.3) +
  geom_text(aes(label = star), fontface = "bold", size = 3) +
  facet_wrap(~method) +
  scale_fill_gradient2(low = "#2166AC", mid = "grey90", high = "#B2182B",
                       midpoint = 0, limits = c(-1.5, 1.5),
                       oob = scales::squish, name = "Hedges' g") +
  labs(x = NULL, y = NULL) +
  theme_classic(base_size = 10) +
  theme(axis.text.x = element_text(angle = 45, hjust = 1, size = 7),
        axis.text.y = element_text(size = 5),
        panel.grid = element_blank())
print(p_hm)

diff_hm <- hm %>%
  dplyr::select(metric, comparison, method, fill) %>%
  pivot_wider(names_from = method, values_from = fill) %>%
  mutate(delta = Automatic - Manual,
         delta_clamp = pmax(pmin(delta, 1), -1))

p_hm_d <- ggplot(diff_hm %>% dplyr::filter(!is.na(delta)),
                 aes(x = comparison, y = metric, fill = delta_clamp)) +
  geom_tile(color = "grey85", linewidth = 0.3) +
  scale_fill_gradient2(low = "#2166AC", mid = "grey95", high = "#B2182B",
                       midpoint = 0, limits = c(-1, 1),
                       oob = scales::squish, name = "g automatic\nminus manual") +
  labs(x = NULL, y = NULL) +
  theme_classic(base_size = 10) +
  theme(axis.text.x = element_text(angle = 45, hjust = 1, size = 7),
        axis.text.y = element_text(size = 5), panel.grid = element_blank())
print(p_hm_d)

say("largest changes in Hedges' g:")
print(as.data.frame(diff_hm %>% dplyr::filter(!is.na(delta)) %>%
                      arrange(desc(abs(delta))) %>% head(15) %>%
                      mutate(across(where(is.numeric), ~round(.x, 3)))),
      row.names = FALSE)

# =====================================================================
# PART 6: MORPHOTYPES
# =====================================================================

rule("PART 6  MORPHOTYPES")

req <- c("soma_area", "mask_area", "roundness", "eccentricity")
have_req <- all(req %in% names(cells))

if (!have_req) {
  say("skipped: the classifier needs %s", paste(req, collapse = ", "))
} else {
  th <- list(am_scr = 0.50, am_rnd = 0.45, re_scr = 0.35,
             rod_rnd = 0.15, rod_ecc = 0.85)
  ph_levels <- c("Ramified", "Reactive", "Amoeboid", "Rod")
  pcells <- cells %>%
    mutate(scr = ifelse(mask_area > 0, soma_area / mask_area, NA),
           phenotype = dplyr::case_when(
             scr > th$am_scr & roundness > th$am_rnd ~ "Amoeboid",
             roundness < th$rod_rnd & eccentricity > th$rod_ecc ~ "Rod",
             scr > th$re_scr ~ "Reactive", TRUE ~ "Ramified"),
           phenotype = factor(phenotype, levels = ph_levels))

  ap <- pcells %>% count(method, animal_id, group, phenotype, name = "n") %>%
    group_by(method, animal_id, group) %>%
    mutate(pct = 100 * n / sum(n)) %>% ungroup() %>%
    complete(nesting(method, animal_id, group), phenotype,
             fill = list(n = 0, pct = 0))

  say("phenotype share, mean %% of cells:")
  print(as.data.frame(ap %>% group_by(method, group, phenotype) %>%
                        summarise(pct = round(mean(pct, na.rm = TRUE), 1),
                                  .groups = "drop") %>%
                        pivot_wider(names_from = method, values_from = pct)))

  say("\nis the phenotype share itself changed by the method?")
  for (ph in ph_levels) {
    s <- aov1(as.data.frame(ap %>% dplyr::filter(phenotype == ph) %>%
                              dplyr::select(method, value = pct)),
              by = "method")
    say("  %-10s F=%6.2f p=%.4f %s", ph, s["F"], s["p"], stars_of(s["p"]))
  }

  say("\nand does the treatment effect on each phenotype agree?")
  for (ph in ph_levels) {
    for (meth in c("Manual", "Automatic")) {
      s <- aov1(as.data.frame(ap %>%
                                dplyr::filter(phenotype == ph,
                                              method == meth) %>%
                                dplyr::select(group, value = pct)),
                by = "group")
      say("  %-10s %-9s F=%6.2f p=%.4f %s", ph, meth, s["F"], s["p"],
          stars_of(s["p"]))
    }
  }

  p_ph <- ggplot(pcells %>% count(method, group, phenotype) %>%
                   group_by(method, group) %>%
                   mutate(pct = 100 * n / sum(n)) %>% ungroup(),
                 aes(x = group, y = pct, fill = phenotype)) +
    geom_col(width = 0.7, alpha = 0.85) +
    facet_wrap(~method) +
    scale_fill_manual(values = c("Ramified" = "#64B5F6",
                                 "Reactive" = "#FFB74D",
                                 "Amoeboid" = "#AB47BC",
                                 "Rod" = "#81C784"), name = NULL) +
    labs(x = NULL, y = "% of cells") +
    theme_classic(base_size = 12) +
    theme(legend.position = "top")
  print(p_ph)
}

# =====================================================================
# PART 7: PCA
# =====================================================================

rule("PART 7  PCA")

fm <- cells %>% dplyr::select(all_of(metrics))
keep <- names(fm)[vapply(fm, function(x) {
  s <- sd(x, na.rm = TRUE)
  is.finite(s) && s > 0 && mean(is.na(x)) < 0.30
}, logical(1))]
cc <- complete.cases(cells[, keep])
say("cells entering PCA: %d of %d, on %d features",
    sum(cc), nrow(cells), length(keep))

if (sum(cc) < 20) {
  say("too few complete cells for a PCA.")
} else {
  Z <- scale(cells[cc, keep])
  pca <- prcomp(Z, center = FALSE, scale. = FALSE)
  ve <- 100 * pca$sdev^2 / sum(pca$sdev^2)
  sc <- cells[cc, c("method", "group", "animal_id")]
  sc$PC1 <- pca$x[, 1]; sc$PC2 <- pca$x[, 2]; sc$PC3 <- pca$x[, 3]

  say("variance explained: PC1 %.1f%%  PC2 %.1f%%  PC3 %.1f%%",
      ve[1], ve[2], ve[3])

  say("\ndoes the method shift where cells sit in PC space?")
  sc_an <- sc %>% group_by(method, animal_id, group) %>%
    summarise(PC1 = mean(PC1), PC2 = mean(PC2), PC3 = mean(PC3),
              .groups = "drop")
  for (pc in c("PC1", "PC2", "PC3")) {
    s <- aov1(as.data.frame(sc_an %>%
                              dplyr::select(method, value = all_of(pc))),
              by = "method")
    say("  %s  F=%6.2f p=%.4f %s", pc, s["F"], s["p"], stars_of(s["p"]))
  }

  say("\nand does the treatment separation survive, within each method?")
  for (meth in c("Manual", "Automatic")) {
    for (pc in c("PC1", "PC2")) {
      s <- aov1(as.data.frame(sc_an %>% dplyr::filter(method == meth) %>%
                                dplyr::select(group, value = all_of(pc))),
                by = "group")
      say("  %-9s %s  F=%6.2f p=%.4f %s", meth, pc, s["F"], s["p"],
          stars_of(s["p"]))
    }
  }

  p_pca <- ggplot(sc, aes(PC1, PC2, color = group)) +
    geom_point(alpha = 0.45, size = 1.1) +
    stat_ellipse(level = 0.95, linewidth = 0.7) +
    facet_wrap(~method) +
    scale_color_manual(values = group_colors, name = NULL) +
    labs(x = sprintf("PC1 (%.1f%%)", ve[1]),
         y = sprintf("PC2 (%.1f%%)", ve[2])) +
    theme_classic(base_size = 12) +
    theme(legend.position = "top")
  print(p_pca)

  p_pca_m <- ggplot(sc, aes(PC1, PC2, color = method)) +
    geom_point(alpha = 0.4, size = 1.1) +
    stat_ellipse(level = 0.95, linewidth = 0.7) +
    scale_color_manual(values = method_colors, name = NULL) +
    labs(x = sprintf("PC1 (%.1f%%)", ve[1]),
         y = sprintf("PC2 (%.1f%%)", ve[2])) +
    theme_classic(base_size = 12) +
    theme(legend.position = "top")
  print(p_pca_m)

  # Separate PCAs, then compare the axes they found. If the automatic run
  # measured the same structure, PC1 should point the same way.
  sep <- lapply(c("Manual", "Automatic"), function(meth) {
    idx <- which(cells$method[cc] == meth)
    if (length(idx) < 10) return(NULL)
    prcomp(scale(cells[cc, keep][idx, ]), center = FALSE, scale. = FALSE)
  })
  names(sep) <- c("Manual", "Automatic")
  if (!is.null(sep$Manual) && !is.null(sep$Automatic)) {
    say("\nloading agreement between separately fitted PCAs:")
    for (i in 1:3) {
      r <- cor(sep$Manual$rotation[, i], sep$Automatic$rotation[, i])
      say("  PC%d  |r| = %.3f %s", i, abs(r),
          ifelse(abs(r) > 0.9, "(same axis)",
                 ifelse(abs(r) > 0.7, "(similar)", "(different)")))
    }
  }
}

# =====================================================================
# PART 8: PERMUTATION NULL ON THE METHOD LABEL
# =====================================================================

rule("PART 8  PERMUTATION NULL")

n_perm <- 2000
set.seed(42)

obs <- method_tbl %>% dplyr::filter(!is.na(p))
obs_n_sig <- sum(obs$p < 0.05)

# Shuffle the method label within animal. Under the null that the method
# changes nothing, the number of metrics reaching p<0.05 should look like
# this null. More than it does means the method really is moving things.
pool <- animal %>% dplyr::select(method, animal_id, group, all_of(metrics))
null_counts <- integer(0)
for (b in seq_len(200)) {
  shuffled <- pool %>% group_by(animal_id) %>%
    mutate(method = sample(method)) %>% ungroup()
  k <- sum(vapply(metrics, function(m) {
    s <- aov1(as.data.frame(shuffled %>%
                              dplyr::select(method, value = all_of(m))),
              by = "method")
    isTRUE(s["p"] < 0.05)
  }, logical(1)))
  null_counts <- c(null_counts, k)
}
p_perm <- (1 + sum(null_counts >= obs_n_sig)) / (1 + length(null_counts))

say("metrics at p<0.05 by method: observed %d of %d", obs_n_sig, nrow(obs))
say("under 200 shuffles of the method label: median %d, 95th centile %d",
    as.integer(round(median(null_counts))),
    as.integer(round(quantile(null_counts, 0.95))))
say("permutation p = %.4f %s", p_perm, stars_of(p_perm))
say(ifelse(p_perm < 0.05,
           "The method moves more metrics than chance would.",
           "The method moves no more metrics than chance would."))

p_null <- ggplot(data.frame(k = null_counts), aes(k)) +
  geom_histogram(bins = 30, fill = "grey80", color = "white") +
  geom_vline(xintercept = obs_n_sig, color = "#B2182B", linewidth = 0.9) +
  labs(x = "Metrics at p<0.05 under shuffled labels", y = "Count") +
  theme_classic(base_size = 11)
print(p_null)

# =====================================================================
# PART 9: VERDICT
# =====================================================================

rule("PART 9  VERDICT")

n_tested <- sum(!is.na(agree$p_Manual) & !is.na(agree$p_Automatic))
n_same <- sum(agree$call %in% c("both significant", "neither"))
n_lost <- sum(agree$call == "LOST by automatic")
n_gained <- sum(agree$call == "GAINED by automatic")
n_flip <- sum(agree$sign_flip, na.rm = TRUE)

say("metrics compared                  %d", nrow(agree))
say("testable in both methods          %d", n_tested)
say("same significance call            %d  (%.0f%%)",
    n_same, 100 * n_same / max(n_tested, 1))
say("significant only by hand          %d", n_lost)
say("significant only automatically    %d", n_gained)
say("effect changed sign               %d", n_flip)
if (!is.null(paired)) {
  say("paired cells compared             %d", paired$n[1])
  say("median typical disagreement       %.1f%%",
      median(paired$median_abs_pct, na.rm = TRUE))
}
say("\nfiles written to %s", path.expand(out_dir))
say("  paired_metrics.csv       the same cell measured both ways")
say("  method_effect.csv        each metric, manual vs automatic")
say("  treatment_agreement.csv  the treatment call under each method")

say("\nHow to read this. The method is a replacement for hand work only if")
say("the treatment calls agree. A metric that shifts but keeps its call is")
say("a different ruler, not a different answer -- it matters only if the")
say("manual and automatic numbers are ever pooled in one analysis, which")
say("they should not be. A metric that LOSES or GAINS significance, or")
say("changes sign, is a real difference in conclusion and is named above.")

rule("DONE")
