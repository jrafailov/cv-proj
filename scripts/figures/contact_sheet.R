#!/usr/bin/env Rscript
# What each damage condition does: one real test image under each condition, with a patch of it
# magnified so the damage can be seen. Full width, one column per condition.
#
#   Rscript scripts/figures/contact_sheet.R
#
# A column has the condition's name and recipe, the 256-pixel image in input order with a white
# box on it, and under it that box magnified twice: input order on the left, platform order on
# the right. The number under a damaged patch is the whole image's PSNR against the clean image
# of the same order, in dB (lower is more damage).
#
# The pixels are not redrawn here. The damage is Python's (aigi.degrade), and
# `python -m aigi.contact_sheet` wrote docs/figures/v1_contact_sheet_real.png from one
# CommunityForensics-Eval photo (docs/v1_findings.md). This script cuts that sheet's eight
# 256-pixel tiles out, at the positions aigi/contact_sheet.py lays them at.
# Needs the R package png, beyond theme.R's list.

source("scripts/figures/theme.R")

SHEET <- "docs/figures/v1_contact_sheet_real.png"
# aigi/contact_sheet.py's layout: CROP_SIZE, CELL_PAD, LABEL_HEIGHT, and its column order
# (aigi.degrade.CONDITIONS) and row order.
CROP <- 256; PAD <- 8; LABEL <- 20
SHEET_COLUMNS <- c("clean", "jpeg50", "downscale", "social")
SHEET_ROWS <- c("platform", "input")
# What each condition does to a 256-pixel image (aigi/degrade.py). In input order the social
# condition's 1080-pixel cap never applies, so it is the JPEG pass alone.
RECIPE <- c(clean = "the stored image, unchanged", downscale = "shrunk to half size, then back up",
            social = "resaved as JPEG, quality 80", jpeg50 = "resaved as JPEG, quality 50")
ZOOM <- list(x = 44, y = 112, n = 48)      # the magnified patch: left, top and side, in pixels

sheet <- png::readPNG(SHEET)
expected <- c((CROP + PAD + LABEL) * length(SHEET_ROWS) + PAD, (CROP + PAD) * length(SHEET_COLUMNS) + PAD)
if (!identical(dim(sheet)[1:2], as.integer(expected))) stop(SHEET, " is not laid out as aigi/contact_sheet.py lays a sheet out")

tile <- function(order, condition) {
  row <- match(order, SHEET_ROWS) - 1; col <- match(condition, SHEET_COLUMNS) - 1
  top <- row * (CROP + PAD + LABEL) + PAD + LABEL; left <- col * (CROP + PAD) + PAD
  sheet[top + seq_len(CROP), left + seq_len(CROP), 1:3]
}
patch <- function(image) image[ZOOM$y + seq_len(ZOOM$n), ZOOM$x + seq_len(ZOOM$n), ]
psnr <- function(image, clean) 10 * log10(1 / mean((image - clean)^2))

# Everything is placed by hand, in units of one image side: the image on top, its two magnified
# patches side by side under it, and a line of text under each patch.
GAP <- 0.05; SIDE <- (1 - GAP) / 2; COLUMN <- 1 + 0.09
PATCH_TOP <- -GAP; PATCH_BOTTOM <- PATCH_TOP - SIDE
under_patch <- function(x, label, y = PATCH_BOTTOM - 0.035, colour = INK, face = "plain")
  annotate("text", x = x, y = y, label = label, hjust = 0.5, vjust = 1, size = 6.3 * PT, colour = colour,
           fontface = face, family = FONT)
figure <- ggplot() + coord_fixed(clip = "off") + theme_void(base_family = FONT)
for (i in seq_along(CONDITIONS)) {
  condition <- names(CONDITIONS)[i]
  x0 <- (i - 1) * COLUMN; x_input <- x0; x_platform <- x0 + SIDE + GAP       # left edges
  input <- tile("input", condition); platform <- tile("platform", condition)
  damage <- if (condition == "clean") c("", "") else
    sprintf("%.0f dB", c(psnr(input, tile("input", "clean")), psnr(platform, tile("platform", "clean"))))
  figure <- figure +
    annotation_raster(input, x0, x0 + 1, 0, 1) +
    annotate("rect", xmin = x0 + ZOOM$x / CROP, xmax = x0 + (ZOOM$x + ZOOM$n) / CROP,
             ymin = 1 - (ZOOM$y + ZOOM$n) / CROP, ymax = 1 - ZOOM$y / CROP, fill = NA, colour = "white", linewidth = 0.5) +
    annotation_raster(patch(input), x_input, x_input + SIDE, PATCH_BOTTOM, PATCH_TOP, interpolate = FALSE) +
    annotation_raster(patch(platform), x_platform, x_platform + SIDE, PATCH_BOTTOM, PATCH_TOP, interpolate = FALSE) +
    under_patch(c(x_input, x_platform) + SIDE / 2, c("input order", "platform order"), colour = MUTED) +
    under_patch(c(x_input, x_platform) + SIDE / 2, damage, y = PATCH_BOTTOM - 0.115, face = "bold") +
    annotate("text", x = x0, y = 1.17, label = CONDITIONS[[condition]], hjust = 0, fontface = "bold", size = 9 * PT,
             colour = CONDITION_COLOURS[[condition]], family = FONT) +
    annotate("text", x = x0, y = 1.065, label = RECIPE[[condition]], hjust = 0, size = 6.5 * PT, colour = MUTED, family = FONT)
}
width <- length(CONDITIONS) * COLUMN - 0.09; bottom <- PATCH_BOTTOM - 0.2; top <- 1.24
figure <- figure + scale_x_continuous(limits = c(0, width), expand = c(0, 0)) +
  scale_y_continuous(limits = c(bottom, top), expand = c(0, 0))
save_report_fig(figure, "contact_sheet", height = WIDTH * (top - bottom) / width, width = WIDTH)
