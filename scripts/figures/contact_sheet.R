#!/usr/bin/env Rscript
# The contact sheet: one real test image under each condition, platform order above and input
# order below. One column wide.
#
#   Rscript scripts/figures/contact_sheet.R
#
# The pixels are not redrawn here. The damage is Python's (aigi.degrade), and
# `python -m aigi.contact_sheet` wrote docs/figures/v1_contact_sheet_real.png from one
# CommunityForensics-Eval photo (docs/v1_findings.md). This script cuts that sheet's eight
# 256-pixel tiles out, at the positions aigi/contact_sheet.py lays them at, and sets them in the
# report's look: conditions in the report's order, labelled in their colours, orders named.
# Needs the R package png, beyond theme.R's list.

source("scripts/figures/theme.R")

SHEET <- "docs/figures/v1_contact_sheet_real.png"
# aigi/contact_sheet.py's layout: CROP_SIZE, CELL_PAD, LABEL_HEIGHT, and its column order
# (aigi.degrade.CONDITIONS) and row order.
CROP <- 256; PAD <- 8; LABEL <- 20
SHEET_COLUMNS <- c("clean", "jpeg50", "downscale", "social")
ORDERS <- c(platform = "Platform order", input = "Input order")

sheet <- png::readPNG(SHEET)
expected <- c((CROP + PAD + LABEL) * length(ORDERS) + PAD, (CROP + PAD) * length(SHEET_COLUMNS) + PAD)
if (!identical(dim(sheet)[1:2], as.integer(expected))) stop(SHEET, " is not laid out as aigi/contact_sheet.py lays a sheet out")

tile <- function(order, condition) {
  row <- match(order, names(ORDERS)) - 1; col <- match(condition, SHEET_COLUMNS) - 1
  top <- row * (CROP + PAD + LABEL) + PAD + LABEL; left <- col * (CROP + PAD) + PAD
  sheet[top + seq_len(CROP), left + seq_len(CROP), 1:3]
}

panel <- function(order, condition) {
  first_row <- order == names(ORDERS)[1]; first_col <- condition == names(CONDITIONS)[1]
  ggplot() +
    annotation_raster(tile(order, condition), xmin = 0, xmax = 1, ymin = 0, ymax = 1) +
    scale_x_continuous(limits = c(0, 1), expand = c(0, 0)) +
    scale_y_continuous(limits = c(0, 1), expand = c(0, 0)) +
    coord_fixed() +
    labs(title = if (first_row) CONDITIONS[[condition]],
         y = if (first_col) ORDERS[[order]]) +
    theme_void(base_family = FONT, base_size = 7) +
    theme(plot.title = element_text(face = "bold", hjust = 0.5, size = 7, colour = CONDITION_COLOURS[[condition]],
                                    margin = margin(0, 0, 2, 0)),
          axis.title.y = element_text(angle = 90, face = "bold", colour = INK, size = 6.5,
                                      margin = margin(0, 2, 0, 0)),
          plot.margin = margin(1, 1, 1, 1))
}

panels <- lapply(names(ORDERS), function(o) lapply(names(CONDITIONS), function(c) panel(o, c)))
save_report_fig(wrap_plots(unlist(panels, recursive = FALSE), nrow = 2), "contact_sheet",
                height = 1.86, width = COL_WIDTH)
