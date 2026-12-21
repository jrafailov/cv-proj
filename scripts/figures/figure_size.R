#!/usr/bin/env Rscript
# The headline result: clean AUROC of each model, smallest to largest with its parameter count
# under its name, on Eval and on OpenFake. Headline ladder, input order. One column wide.
# The models are evenly spaced: on a true log axis Pico (8.6M) and Nano (15.0M) sit too close
# to tell apart at this width.
#
#   Rscript scripts/figures/figure_size.R
#
# For each model the three dots are its seeds and the bar is their mean, printed above. The
# dashed line carries Base's mean across the panel, and the bottom row gives each smaller model's
# mean minus Base's, from aigi.stats's clean_size_effect.csv.

source("scripts/figures/theme.R")

GAPS <- "docs/results/statistics/open-images-500k-input/clean_size_effect.csv"
SETS <- TEST_SETS[c("commfor_eval", "openfake")]
GAP_ROW <- 0.555                                        # where the gaps to Base are printed
SEED_AT <- c(-0.13, 0, 0.13)                            # the three seeds sit side by side

ladder <- read_ladder()
runs <- ladder |> filter(test_set %in% names(SETS), condition == "clean") |>
  mutate(x = match(model, names(MODELS)) + SEED_AT[seed + 1])
means <- ladder_means(ladder) |> filter(test_set %in% names(SETS), condition == "clean") |>
  mutate(x = match(model, names(MODELS)), label = sprintf("%.2f", mean))
gaps <- read.csv(GAPS, stringsAsFactors = FALSE) |> filter(test_set %in% names(SETS), against == "base") |>
  mutate(x = match(model, names(MODELS)), claimed = outcome == "difference", label = sub("-", "\u2212", sprintf("%+.2f", estimate)))
if (nrow(gaps) != length(SETS) * (length(MODELS) - 1)) stop(GAPS, " does not compare every smaller model with Base")

XLIM <- c(0.5, 4.5)

panel <- function(test_set, first) {
  here <- function(d) filter(d, .data$test_set == !!test_set)
  base <- filter(here(means), model == "base")$mean
  ggplot(here(means), aes(colour = model)) +
    annotate("segment", x = XLIM[1], xend = XLIM[2], y = base, yend = base, colour = INK, linewidth = 0.3, linetype = "22") +
    geom_segment(aes(x = x - 0.3, xend = x + 0.3, y = mean, yend = mean), linewidth = 0.9) +
    geom_point(data = here(runs), aes(x, auroc, fill = model), shape = 21, colour = "white", size = 1.7, stroke = 0.35) +
    geom_text(aes(x, high, label = label), vjust = -0.9, size = 6.8 * PT, family = FONT, fontface = "bold") +
    geom_text(data = here(gaps), aes(x, GAP_ROW, label = label), size = 6.5 * PT,
              family = FONT, colour = INK) +
    scale_colour_manual(values = MODEL_COLOURS, guide = "none") + scale_fill_manual(values = MODEL_COLOURS, guide = "none") +
    scale_x_continuous(breaks = seq_along(MODELS), labels = model_sizes(), limits = XLIM) +
    scale_y_continuous(limits = c(0.53, 0.93), breaks = seq(0.6, 0.9, 0.1), expand = c(0, 0)) +
    labs(title = SETS[[test_set]], x = "Model and its parameter count", y = if (first) "AUROC, clean images") +
    theme_report(base = 7) + theme(axis.ticks.x = element_blank(), axis.text.x = element_text(lineheight = 0.95)) + if (!first) no_y_axis()
}

key <- ggplot() + theme_void() + xlim(0, 1) + ylim(-1, 1) +
  annotate("point", x = c(0.02, 0.045, 0.07), y = 0, shape = 21, fill = INK, colour = "white", size = 1.7, stroke = 0.35) +
  annotate("text", x = 0.1, y = 0, hjust = 0, size = 6.3 * PT, colour = INK, family = FONT, label = "the three seeds") +
  annotate("segment", x = 0.41, xend = 0.48, y = 0, yend = 0, colour = INK, linewidth = 0.3, linetype = "22") +
  annotate("text", x = 0.5, y = 0, hjust = 0, size = 6.3 * PT, colour = INK, family = FONT, label = "Base;  bottom row: gap to Base")
figure <- wrap_plots(key, wrap_plots(panel("commfor_eval", TRUE), panel("openfake", FALSE), nrow = 1), ncol = 1, heights = c(0.07, 1))
save_report_fig(figure, "figure_size", height = 2.6, width = COL_WIDTH)
