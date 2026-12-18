#!/usr/bin/env Rscript
# What training with Open Images changes on clean images: per model, an arrow from its AUROC on
# the plain 500K ladder to its AUROC on the headline ladder, input order. One column wide. The
# damage conditions are in the report's table tab:gap.
#
#   Rscript scripts/figures/figure_ladders.R
#
# Reads aigi.stats's ladder_difference.csv: both AUROCs and their difference. Every arrow is
# drawn alike; which differences rule 4 confirms is in the report's text and table.

source("scripts/figures/theme.R")

GAPS <- "docs/results/statistics/open-images-500k-input/ladder_difference.csv"
SETS <- TEST_SETS[c("commfor_eval", "openfake")]

gaps <- read.csv(GAPS, stringsAsFactors = FALSE) |>
  filter(test_set %in% names(SETS), condition == "clean") |>
  mutate(x = match(model, names(MODELS)), label = sprintf("%+.2f", estimate))
if (nrow(gaps) != length(SETS) * length(MODELS)) stop(GAPS, " does not have every model on both test sets")

panel <- function(test_set, first) {
  d <- filter(gaps, .data$test_set == !!test_set)
  ggplot(d, aes(x = x, colour = model)) +
    geom_segment(aes(xend = x, y = auroc_against, yend = auroc), linewidth = 0.9,
                 arrow = arrow(length = unit(0.07, "in"), type = "closed"), linejoin = "mitre") +
    geom_point(aes(y = auroc_against), size = 1.9) +
    geom_text(aes(y = auroc, label = label, vjust = ifelse(estimate >= 0, -0.9, 1.9)), size = 6.5 * PT,
              family = FONT, fontface = "bold") +
    scale_colour_manual(values = MODEL_COLOURS, guide = "none") +
    scale_x_continuous(breaks = seq_along(MODELS), labels = model_sizes(), limits = c(0.5, 4.5)) +
    scale_y_continuous(limits = c(0.6, 0.92), breaks = seq(0.6, 0.9, 0.1), expand = c(0, 0)) +
    labs(title = SETS[[test_set]], x = NULL, y = if (first) "AUROC, clean images") +
    theme_report(base = 7) + theme(axis.ticks.x = element_blank(), axis.text.x = element_text(lineheight = 0.95)) + if (!first) no_y_axis()
}

key <- ggplot() + theme_void() + xlim(0, 1) + ylim(-1, 1) +
  annotate("point", x = 0.04, y = 0, colour = INK, size = 1.9) +
  annotate("segment", x = 0.04, xend = 0.16, y = 0, yend = 0, colour = INK, linewidth = 0.9,
           arrow = arrow(length = unit(0.07, "in"), type = "closed")) +
  annotate("text", x = 0.19, y = 0, hjust = 0, size = 6.3 * PT, colour = INK, family = FONT,
           label = "from without Open Images to with it")
figure <- wrap_plots(key, wrap_plots(panel("commfor_eval", TRUE), panel("openfake", FALSE), nrow = 1), ncol = 1, heights = c(0.07, 1))
save_report_fig(figure, "figure_ladders", height = 2.3, width = COL_WIDTH)
