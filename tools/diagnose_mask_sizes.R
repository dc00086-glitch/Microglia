########################################################################
# WHY ARE THE AUTOMATIC CELLS SMALLER?
#
# The skeleton and Sholl differences all follow from the automatic masks
# reaching about half as far: longest-shortest-path 0.38x, hull max span
# 0.55x, enclosing radius 0.56x. The measurement code is not the cause --
# it was verified exact against Fiji on these same cells -- so the mask
# is. This asks which part of mask generation.
#
# Three candidates, and they leave different fingerprints:
#
#   1. THE CEILING. If the ladder stopped too low, the chosen sizes pile
#      up at the top rung.
#   2. GROWTH STOPPING EARLY. If the intensity floor or the smoothing
#      halts growth, the ACHIEVED area falls short of the TARGET.
#   3. A SMALLER SIZE BEING CHOSEN. The automatic run keeps one mask per
#      cell -- whatever the QA model picked -- while the manual run keeps
#      several and the comparison takes the largest. Then the two are not
#      the same quantity at all, and the fix is not in mask generation.
#
#   Rscript tools/diagnose_mask_sizes.R
########################################################################

suppressPackageStartupMessages({ library(dplyr); library(tidyr) })

manual_path <- "/Volumes/Expansion/CCI Young Rat NL1 Study Data/Raw Data/MicrogliaMorphology63x.csv"
auto_path   <- "/Users/dc00086/Desktop/MMPS Test/Output/MicrogliaMorphologyResults.csv"
auto_day     <- "1"
auto_anatomy <- "Cortex"
pixel_size   <- 0.104
match_um     <- 5.0

say  <- function(...) cat(sprintf(...), "\n", sep = "")
rule <- function(t) cat("\n", strrep("=", 70), "\n", t, "\n",
                        strrep("=", 70), "\n", sep = "")

fix_animal <- function(x) {
  x <- gsub("^[Yy]r", "YR", trimws(as.character(x)))
  x <- ifelse(!grepl("^YR", x), paste0("YR ", x), x)
  gsub("\\s+", " ", x)
}

load_one <- function(path, label) {
  d <- read.csv(path, check.names = FALSE, stringsAsFactors = FALSE)
  d <- d[, !duplicated(names(d)), drop = FALSE]
  d$animal_id <- fix_animal(d$animal_id)
  d$method <- label
  if (!"anatomy" %in% names(d)) d$anatomy <- auto_anatomy
  if (!"day" %in% names(d)) d$day <- auto_day
  d$day <- as.character(d$day)
  d
}

rule("LOADING")
manual <- load_one(manual_path, "Manual")
auto   <- load_one(auto_path, "Automatic")

animals <- intersect(unique(auto$animal_id), unique(manual$animal_id))
keep <- function(d) {
  d <- d[d$animal_id %in% animals, , drop = FALSE]
  if ("anatomy" %in% names(d)) d <- d[d$anatomy == auto_anatomy, ,
                                      drop = FALSE]
  d[d$day %in% c(auto_day, "Sham"), , drop = FALSE]
}
manual <- keep(manual)
auto <- keep(auto)

# The achieved area. MMPS writes the grown size as mask_area (and
# mask_area_um2 in newer runs); the requested size is target_area_um2.
area_col <- function(d) {
  for (nm in c("mask_area", "mask_area_um2", "area_um2")) {
    if (nm %in% names(d)) return(nm)
  }
  NA_character_
}
ma <- area_col(manual); aa <- area_col(auto)
say("achieved-area column: manual %s, automatic %s", ma, aa)

# =====================================================================
rule("1  HOW MANY MASKS SURVIVED PER CELL")
# =====================================================================
# The comparison takes the largest mask per cell. If one side kept only
# one, "largest" means something different on each side.

per_cell <- function(d, label) {
  n_rows <- nrow(d)
  n_cells <- nrow(dplyr::distinct(d, image_name, soma_id))
  data.frame(method = label, rows = n_rows, cells = n_cells,
             masks_per_cell = round(n_rows / max(n_cells, 1), 2))
}
tb <- dplyr::bind_rows(per_cell(manual, "Manual"), per_cell(auto, "Automatic"))
print(tb, row.names = FALSE)

say("")
say("Masks per cell, as a distribution:")
for (nm in c("Manual", "Automatic")) {
  d <- if (nm == "Manual") manual else auto
  k <- d %>% dplyr::count(image_name, soma_id, name = "n_masks")
  say("  %-9s %s", nm,
      paste(sprintf("%d mask(s): %d cells", sort(unique(k$n_masks)),
                    as.vector(table(k$n_masks))[order(unique(k$n_masks))]),
            collapse = "   "))
}
say("")
say("If one side is at 1.0 and the other is not, the sizes below are the")
say("model's single choice against your largest kept size -- two different")
say("quantities, and no mask-generation setting will reconcile them.")

# =====================================================================
rule("2  THE SIZES THAT SURVIVED TO THE RESULTS FILE")
# =====================================================================
# NOT the ladder that was generated. Only approved masks reach the
# results file, so a side that keeps one mask per cell shows the sizes
# its QA CHOSE. A ladder set to 800 whose top rung is never chosen looks
# here exactly like a ladder that stopped at 450.
for (nm in c("Manual", "Automatic")) {
  d <- if (nm == "Manual") manual else auto
  if (!"target_area_um2" %in% names(d)) { say("%s: no target column", nm); next }
  t <- sort(unique(d$target_area_um2))
  k <- nrow(dplyr::distinct(d, image_name, soma_id))
  say("%s: %d distinct sizes kept, %g to %g (%.1f masks per cell)",
      nm, length(t), min(t), max(t), nrow(d) / max(k, 1))
  say("   %s", paste(t, collapse = ", "))
  if (nrow(d) / max(k, 1) < 1.5) {
    say("   one mask per cell, so this is what QA PICKED, not the ladder.")
    say("   The ladder's upper rungs may exist and simply never be chosen.")
  }
}

# =====================================================================
rule("3  IS THE CEILING BINDING?")
# =====================================================================
# If growth wanted to go further than the ladder allowed, the kept mask
# sits on the top rung for a large share of cells.
biggest <- function(d, label) {
  d %>% dplyr::group_by(image_name, soma_id) %>%
    dplyr::slice_max(target_area_um2, n = 1, with_ties = FALSE) %>%
    dplyr::ungroup() %>% dplyr::mutate(method = label)
}
bm <- biggest(manual, "Manual"); ba <- biggest(auto, "Automatic")
for (x in list(list(bm, "Manual", ma), list(ba, "Automatic", aa))) {
  d <- x[[1]]; nm <- x[[2]]; ac <- x[[3]]
  top <- max(d$target_area_um2, na.rm = TRUE)
  say("%s: top rung %g um2, %.0f%% of cells kept there",
      nm, top, 100 * mean(d$target_area_um2 >= top, na.rm = TRUE))
  say("   chosen target: median %g, mean %.0f, range %g-%g",
      median(d$target_area_um2, na.rm = TRUE),
      mean(d$target_area_um2, na.rm = TRUE),
      min(d$target_area_um2, na.rm = TRUE),
      max(d$target_area_um2, na.rm = TRUE))
  if (!is.na(ac)) {
    say("   achieved area : median %.0f, mean %.0f",
        median(d[[ac]], na.rm = TRUE), mean(d[[ac]], na.rm = TRUE))
    r <- d[[ac]] / d$target_area_um2
    say("   achieved / target: median %.2f  (1.0 = grew to the size asked)",
        median(r, na.rm = TRUE))
    say("   stopped short of the target on %.0f%% of cells",
        100 * mean(r < 0.9, na.rm = TRUE))
  }
  say("")
}
say("Reading this: a high share on the top rung means the ceiling is the")
say("limit. A low achieved/target means growth is stopping early, and the")
say("intensity floor or the smoothing is the setting to look at.")

# =====================================================================
rule("4  THE SAME CELL: WHAT SIZE DID EACH METHOD KEEP?")
# =====================================================================
parse_rc <- function(id) {
  m <- regmatches(id, regexec("^soma_(-?[0-9]+)_(-?[0-9]+)$", id))
  pick <- function(k) vapply(m, function(v)
    if (length(v) == 3) as.numeric(v[k]) else NA_real_, numeric(1))
  list(r = pick(2), c = pick(3))
}
bm <- as.data.frame(bm); ba <- as.data.frame(ba)
pm <- parse_rc(bm$soma_id); bm$.r <- pm$r; bm$.c <- pm$c
pa <- parse_rc(ba$soma_id); ba$.r <- pa$r; ba$.c <- pa$c
bm$.id <- seq_len(nrow(bm)); ba$.id <- seq_len(nrow(ba))

tol <- match_um / pixel_size
rows <- list()
for (img in intersect(unique(bm$image_name), unique(ba$image_name))) {
  M <- bm[bm$image_name == img & !is.na(bm$.r), ]
  A <- ba[ba$image_name == img & !is.na(ba$.r), ]
  if (nrow(M) == 0 || nrow(A) == 0) next
  D <- sqrt(outer(M$.r, A$.r, "-")^2 + outer(M$.c, A$.c, "-")^2)
  repeat {
    if (all(!is.finite(D)) || min(D, na.rm = TRUE) > tol) break
    ij <- which(D == min(D, na.rm = TRUE), arr.ind = TRUE)[1, ]
    rows[[length(rows) + 1]] <- data.frame(m = M$.id[ij[1]], a = A$.id[ij[2]])
    D[ij[1], ] <- Inf; D[, ij[2]] <- Inf
  }
}
if (length(rows) == 0) {
  say("No cells could be paired, so this section has nothing to compare.")
} else {
  pr <- dplyr::bind_rows(rows)
  say("paired cells: %d", nrow(pr))
  tM <- bm$target_area_um2[pr$m]; tA <- ba$target_area_um2[pr$a]
  say("")
  say("size KEPT, on the same cell:")
  say("  manual    median %g um2   mean %.0f", median(tM), mean(tM))
  say("  automatic median %g um2   mean %.0f", median(tA), mean(tA))
  say("  automatic / manual: median %.2f", median(tA / tM, na.rm = TRUE))
  say("  automatic kept a SMALLER size on %.0f%% of paired cells",
      100 * mean(tA < tM, na.rm = TRUE))
  if (!is.na(ma) && !is.na(aa)) {
    say("")
    say("area ACHIEVED, on the same cell:")
    say("  manual    median %.0f   automatic median %.0f",
        median(bm[[ma]][pr$m], na.rm = TRUE),
        median(ba[[aa]][pr$a], na.rm = TRUE))
  }
  say("")
  say("Paired sizes, manual against automatic:")
  print(table(manual = tM, automatic = tA))
}

rule("VERDICT")
say("Read the three fingerprints together:")
say("")
say("  masks per cell 1.0 automatically, several by hand")
say("     -> not a generation problem. The QA model keeps ONE size and the")
say("        comparison takes the largest of yours. Compare like with like")
say("        by taking the model's chosen size on both sides, or by")
say("        re-running QA by hand on the automatic masks.")
say("")
say("  a large share of cells on the top SURVIVING size")
say("     -> only evidence of a low ceiling when several masks per cell")
say("        reach the file. With one per cell it means QA liked the top")
say("        rung, which is a different thing.")
say("")
say("  achieved well under target")
say("     -> growth is halting early. The intensity floor and the mask")
say("        smoothing are the two settings that do that.")
