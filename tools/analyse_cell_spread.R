########################################################################
# CELL SPREAD: crowding, contact, and whether contact bends the numbers
#
# Reads what MMPS writes into <Output>/RESULTS:
#   cell_spread.csv           one row per cell
#   cell_spread_by_image.csv  one row per image
#   MicrogliaMorphologyResults.csv   joined for the artifact check
#
# Three questions, in order of how much they matter:
#
#   A  Does contact BEND the measurements? A mask grown from one soma can
#      run into its neighbour and keep going. If touching cells measure
#      bigger or more branched than cells of the same kind that touch
#      nothing, some of that is the neighbour, not the cell. This is a
#      methods check and it comes first, because it decides whether the
#      rest of the morphology sheet needs a caveat.
#
#   B  Are the groups equally crowded? Crowding is a property of the
#      field. If one group's fields are denser, every contact-sensitive
#      measurement differs between groups for a reason that is not
#      biology.
#
#   C  How much of the data is contested at all? If almost nothing
#      touches, A and B are academic -- and that is worth knowing too.
#
# Animals, not cells, are the unit for any group test: cells within an
# animal are not independent and the treatment was given to animals.
#
#   Rscript tools/analyse_cell_spread.R "/path/to/Output"
########################################################################

suppressPackageStartupMessages({
  library(dplyr); library(tidyr); library(ggplot2)
})

args <- commandArgs(trailingOnly = TRUE)
OUT <- if (length(args) >= 1) args[1] else
  "~/Desktop/MMPS Test/Output Manual Soma Auto Rest"
OUT <- path.expand(OUT)
FIG <- path.expand("~/Desktop/CellSpread")
dir.create(FIG, showWarnings = FALSE, recursive = TRUE)

say <- function(fmt, ...) cat(sprintf(fmt, ...), "\n", sep = "")
rule <- function(t) cat("\n", strrep("=", 68), "\n", t, "\n",
                        strrep("=", 68), "\n", sep = "")

# RESULTS first, then the folder itself, so a run from before the split
# still opens.
find_one <- function(name) {
  for (p in c(file.path(OUT, "RESULTS", name), file.path(OUT, name))) {
    if (file.exists(p)) return(p)
  }
  NA_character_
}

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
  x <- x[is.finite(x)]; y <- y[is.finite(y)]
  nx <- length(x); ny <- length(y)
  if (nx < 2 || ny < 2) return(NA_real_)
  sp <- sqrt(((nx - 1) * var(x) + (ny - 1) * var(y)) / (nx + ny - 2))
  if (!is.finite(sp) || sp == 0) return(NA_real_)
  ((mean(x) - mean(y)) / sp) * (1 - 3 / (4 * (nx + ny) - 9))
}
anova_p <- function(v, g) {
  ok <- is.finite(v) & !is.na(g); v <- v[ok]; g <- factor(g[ok])
  if (nlevels(g) < 2 || any(table(g) < 2)) return(NA_real_)
  summary(aov(v ~ g))[[1]][["Pr(>F)"]][1]
}
stars <- function(p) dplyr::case_when(
  is.na(p) ~ "", p < .001 ~ "***", p < .01 ~ "**", p < .05 ~ "*",
  TRUE ~ "")

group_colors <- c(Sham = "#A6A6A6", Vehicle = "#C4714A", "NL-1" = "#3D7FA6")

rule("LOADING")

p_cell <- find_one("cell_spread.csv")
p_img  <- find_one("cell_spread_by_image.csv")
p_morph <- find_one("MicrogliaMorphologyResults.csv")

if (is.na(p_morph)) stop("No MicrogliaMorphologyResults.csv under ", OUT)

morph <- read.csv(p_morph, check.names = FALSE, stringsAsFactors = FALSE)
morph$animal_id <- fix_animal(morph$animal_id)
morph$group <- recode_group(
  if ("group" %in% names(morph)) morph$group else morph$treatment)
say("morphology : %s  (%d rows)", sub(paste0(OUT, "/"), "", p_morph),
    nrow(morph))

if (is.na(p_cell)) {
  # The columns lived in the morphology sheet before they were split out.
  if ("spread_touching_cells" %in% names(morph)) {
    say("cell spread: not a separate file yet -- reading the columns from")
    say("             the morphology sheet, which is where a run from")
    say("             before the split put them.")
    cells <- morph %>%
      dplyr::filter(!is.na(spread_touching_cells),
                    spread_touching_cells != "")
  } else {
    stop("No cell_spread.csv under ", OUT, "/RESULTS, and no spread\n",
         "columns in the morphology sheet either. Rebuild MMPS and run\n",
         "Calculate Morphology Results again.")
  }
} else {
  cells <- read.csv(p_cell, check.names = FALSE, stringsAsFactors = FALSE)
  cells$animal_id <- fix_animal(cells$animal_id)
  cells$group <- recode_group(cells$treatment)
  say("cell spread: %s  (%d cells)", basename(p_cell), nrow(cells))
}

num <- function(x) suppressWarnings(as.numeric(as.character(x)))
for (cc in c("spread_touching_cells", "spread_shared_area_um2",
             "spread_shared_fraction", "spread_reach_um",
             "spread_group_cells", "spread_group_span_um")) {
  if (cc %in% names(cells)) cells[[cc]] <- num(cells[[cc]])
}
cells$touching <- cells$spread_touching_cells > 0

# One row per cell, whichever sheet it came from.
if (all(c("image_name", "soma_id") %in% names(cells))) {
  cells <- cells %>% distinct(image_name, soma_id, .keep_all = TRUE)
}

say("cells with a spread measurement: %d", nrow(cells))
say("of those, touching another cell : %d (%.1f%%)",
    sum(cells$touching), 100 * mean(cells$touching))

# =====================================================================
# C  HOW MUCH IS CONTESTED  (first, because it sizes everything else)
# =====================================================================

rule("C  HOW MUCH OF THE DATA IS IN CONTACT")

by_group <- cells %>%
  group_by(group) %>%
  summarise(cells = n(),
            touching = sum(touching),
            pct_touching = round(100 * mean(touching), 1),
            mean_neighbours = round(mean(spread_touching_cells), 2),
            median_shared_frac_touching = round(
              median(spread_shared_fraction[touching], na.rm = TRUE), 4),
            max_shared_frac = round(
              max(spread_shared_fraction, na.rm = TRUE), 4),
            .groups = "drop")
print(as.data.frame(by_group))

n_touch <- sum(cells$touching)
if (n_touch < 10) {
  say("")
  say("Only %d cell(s) touch anything. Everything below is descriptive;", n_touch)
  say("there is not enough contact here to test anything about it.")
}

# =====================================================================
# A  DOES CONTACT BEND THE MEASUREMENTS?
# =====================================================================

rule("A  TOUCHING vs NOT, on the morphology itself")

key <- c("image_name", "soma_id")
if (!all(key %in% names(morph))) {
  say("The morphology sheet has no image_name/soma_id, so it cannot be")
  say("joined. Skipping.")
  joined <- NULL
} else {
  # Largest mask per cell, so "a cell" means one row.
  size_col <- if ("target_area_um2" %in% names(morph)) "target_area_um2" else NA
  m1 <- morph
  if (!is.na(size_col)) {
    m1 <- m1 %>% group_by(image_name, soma_id) %>%
      slice_max(.data[[size_col]], n = 1, with_ties = FALSE) %>% ungroup()
  }
  joined <- m1 %>%
    inner_join(cells %>% dplyr::select(all_of(key), touching,
                                       spread_shared_fraction,
                                       spread_touching_cells),
               by = key)
  say("cells joined to their morphology: %d", nrow(joined))
}

check_metrics <- c("mask_area", "mask_area_um2", "perimeter", "soma_area",
                   "num_branches", "total_skeleton_length_um",
                   "hull_area_um2", "mask_solidity", "roundness",
                   "eccentricity", "avg_centroid_distance")

if (!is.null(joined) && sum(joined$touching) >= 5) {
  have <- intersect(check_metrics, names(joined))
  art <- bind_rows(lapply(have, function(m) {
    v <- num(joined[[m]])
    a <- v[joined$touching]; b <- v[!joined$touching]
    if (sum(is.finite(a)) < 5 || sum(is.finite(b)) < 5) return(NULL)
    data.frame(metric = m,
               n_touching = sum(is.finite(a)),
               n_alone = sum(is.finite(b)),
               mean_touching = round(mean(a, na.rm = TRUE), 3),
               mean_alone = round(mean(b, na.rm = TRUE), 3),
               fold = round(mean(a, na.rm = TRUE) / mean(b, na.rm = TRUE), 3),
               p = round(anova_p(v, joined$touching), 4),
               stringsAsFactors = FALSE)
  }))
  if (!is.null(art) && nrow(art) > 0) {
    art$star <- stars(art$p)
    art <- art %>% arrange(desc(abs(fold - 1)))
    print(as.data.frame(art))
    say("")
    say("fold above 1 means cells in contact measure BIGGER. A mask that")
    say("runs into its neighbour and keeps going would do exactly that,")
    say("and so would crowding genuinely co-occurring with reactive")
    say("cells -- this table cannot tell those apart. What it can do is")
    say("say whether the question is live at all.")
    worst <- art$metric[which.max(abs(art$fold - 1))]
    say("")
    say("Largest gap: %s at %.2fx.", worst,
        art$fold[which.max(abs(art$fold - 1))])
    if (any(art$p < 0.05, na.rm = TRUE)) {
      say("Some of these differ at p<0.05. Open a few touching cells in")
      say("MMPS and look at whether the masks have run together.")
    } else {
      say("None differs at p<0.05, so there is no evidence here that")
      say("contact is inflating the measurements.")
    }
  }
} else {
  say("Fewer than 5 touching cells to compare. Nothing to test.")
}

# =====================================================================
# B  ARE THE GROUPS EQUALLY CROWDED?
# =====================================================================

rule("B  CROWDING, Vehicle vs NL-1, per animal")

per_animal <- cells %>%
  group_by(animal_id, group) %>%
  summarise(cells = n(),
            pct_touching = 100 * mean(touching),
            mean_neighbours = mean(spread_touching_cells, na.rm = TRUE),
            mean_shared_frac = mean(spread_shared_fraction, na.rm = TRUE),
            mean_reach_um = mean(spread_reach_um[touching], na.rm = TRUE),
            .groups = "drop")
print(as.data.frame(per_animal %>%
                      mutate(across(where(is.numeric), ~round(.x, 3)))))

two <- per_animal %>% dplyr::filter(group %in% c("Vehicle", "NL-1"))
if (n_distinct(two$group) == 2 && nrow(two) >= 4) {
  readouts <- c("cells", "pct_touching", "mean_neighbours",
                "mean_shared_frac", "mean_reach_um")
  crowd <- bind_rows(lapply(readouts, function(r) {
    v <- two[[r]]
    data.frame(readout = r,
               mean_veh = round(mean(v[two$group == "Vehicle"],
                                     na.rm = TRUE), 3),
               mean_nl1 = round(mean(v[two$group == "NL-1"],
                                     na.rm = TRUE), 3),
               g = round(hedges_g(v[two$group == "NL-1"],
                                  v[two$group == "Vehicle"]), 3),
               p = round(anova_p(v, two$group), 4),
               stringsAsFactors = FALSE)
  }))
  crowd$star <- stars(crowd$p)
  cat("\n")
  print(as.data.frame(crowd))
  say("")
  if (any(crowd$p < 0.05, na.rm = TRUE)) {
    say("A crowding difference between the groups means any")
    say("contact-sensitive measurement differs for a reason that is not")
    say("the cells themselves. Note it in the methods.")
  } else {
    say("No crowding difference between the groups, so contact is not")
    say("acting as a confound between them here.")
  }
} else {
  say("Need both Vehicle and NL-1, with at least two animals each.")
}

# =====================================================================
# PER-IMAGE SHEET, IF IT IS THERE
# =====================================================================

if (!is.na(p_img)) {
  rule("PER IMAGE")
  img <- read.csv(p_img, check.names = FALSE, stringsAsFactors = FALSE)
  img$animal_id <- fix_animal(img$animal_id)
  img$group <- recode_group(img$treatment)
  for (cc in setdiff(names(img), c("image_name", "animal_id", "treatment",
                                   "region", "timepoint", "group"))) {
    img[[cc]] <- num(img[[cc]])
  }
  print(as.data.frame(img %>% arrange(desc(pct_touching)) %>% head(15)))
  say("")
  say("%d image(s); %.1f%% of cells in contact across all of them.",
      nrow(img), 100 * sum(img$cells_touching) / sum(img$cells))
}

# =====================================================================
# FIGURES
# =====================================================================

rule("FIGURES")

figs <- list()
keep <- function(p) figs[[length(figs) + 1]] <<- p

keep(ggplot(per_animal %>% dplyr::filter(group %in% names(group_colors)),
            aes(group, pct_touching, fill = group)) +
       geom_boxplot(width = 0.6, alpha = 0.5, outlier.shape = NA) +
       geom_jitter(width = 0.12, size = 2.2, alpha = 0.85) +
       scale_fill_manual(values = group_colors, guide = "none") +
       labs(x = NULL, y = "% of cells in contact") +
       theme_classic(base_size = 12))

keep(ggplot(cells, aes(spread_touching_cells)) +
       geom_bar(fill = "#4E9BB9", alpha = 0.85) +
       facet_wrap(~group) +
       labs(x = "Cells touched", y = "Cells") +
       theme_classic(base_size = 12) +
       theme(strip.background = element_rect(fill = "grey90"),
             strip.text = element_text(face = "bold")))

if (!is.null(joined) && sum(joined$touching) >= 5 &&
    "mask_area" %in% names(joined)) {
  jd <- joined
  jd$mask_area <- num(jd$mask_area)
  keep(ggplot(jd, aes(touching, mask_area, fill = touching)) +
         geom_boxplot(width = 0.6, alpha = 0.5, outlier.shape = NA) +
         geom_jitter(width = 0.12, size = 1.4, alpha = 0.5) +
         scale_fill_manual(values = c("FALSE" = "#A6A6A6",
                                      "TRUE" = "#C4714A"),
                           guide = "none") +
         scale_x_discrete(labels = c("FALSE" = "alone",
                                     "TRUE" = "in contact")) +
         labs(x = NULL, y = expression("Mask area ("*mu*m^2*")")) +
         theme_classic(base_size = 12))

  td <- jd %>% dplyr::filter(touching, is.finite(spread_shared_fraction))
  if (nrow(td) >= 5) {
    keep(ggplot(td, aes(spread_shared_fraction, mask_area)) +
           geom_point(size = 2, alpha = 0.7, colour = "#C4714A") +
           geom_smooth(method = "lm", se = FALSE, linewidth = 0.6,
                       colour = "grey30", formula = y ~ x) +
           labs(x = "Fraction of the mask shared with a neighbour",
                y = expression("Mask area ("*mu*m^2*")")) +
           theme_classic(base_size = 12))
  }
}

pdf_path <- file.path(FIG, "CellSpread_figures.pdf")
grDevices::pdf(pdf_path, width = 7, height = 4.6, onefile = TRUE)
for (p in figs) print(p)
invisible(grDevices::dev.off())
say("%d figure(s) written to %s", length(figs), pdf_path)
if (interactive()) for (p in figs) print(p)

rule("DONE")
