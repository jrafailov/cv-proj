#!/usr/bin/env Rscript
# Figure 2: AUROC of every model on every test set and condition, headline ladder, as a grid of
# cells. Darker is higher, on a scale from 0.5 (chance) to 1. A small down-pointing triangle
# marks a cell more than FAILURE_DROP below the same model's clean AUROC on that test set (the
# roadmap's failure rule). Replaces make_figures.py's figure_2.
#
#   Rscript scripts/figures/figure2.R

source("scripts/figures/theme.R")

FAILURE_DROP <- 0.10
# From near-white to a deep version of the report's blue.
SCALE <- c("#eef5fb", "#9ecae9", BLUE, "#08306b")

means <- ladder_means(read_ladder())
cells <- means |>
  group_by(test_set, model) |>
  mutate(failed = mean[condition == "clean"] - mean > FAILURE_DROP) |>
  ungroup() |>
  mutate(x = match(condition, names(CONDITIONS)), y = match(model, rev(names(MODELS))),
         text = sprintf("%.3f", mean), ink = ifelse(mean > 0.8, "white", INK))

panel <- function(test_set, first) {
  d <- filter(cells, .data$test_set == !!test_set)
  ggplot(d, aes(x, y)) +
    geom_tile(aes(fill = mean), colour = "white", linewidth = 0.9) +
    geom_text(aes(label = text, colour = ink, x = x - ifelse(failed, 0.07, 0)),
              size = 7 * PT, family = FONT) +
    geom_point(data = filter(d, failed), aes(x = x + 0.3, colour = ink), shape = 25, fill = INK,
               size = 1.3, stroke = 0) +
    scale_fill_gradientn(colours = SCALE, limits = c(0.5, 1), guide = "none") +
    scale_colour_identity() +
    scale_x_continuous(breaks = seq_along(CONDITIONS), labels = CONDITIONS, position = "top",
                       expand = c(0, 0)) +
    scale_y_continuous(breaks = seq_along(MODELS), labels = rev(MODELS), expand = c(0, 0)) +
    labs(title = TEST_SETS[[test_set]], subtitle = TEST_SET_NOTES[[test_set]], x = NULL, y = NULL) +
    theme_report() +
    theme(axis.line = element_blank(), axis.ticks = element_blank(), panel.grid.major.y = element_blank(),
          axis.text.x.top = element_text(margin = margin(0, 0, 2, 0))) +
    if (!first) no_y_axis()
}

# The key under the grid: the colour scale, and what the triangle means.
key <- local({
  ramp <- tibble(v = seq(0.5, 1, length.out = 101))
  scale <- ggplot(ramp, aes(v, 1, fill = v)) + geom_raster() +
    scale_fill_gradientn(colours = SCALE, limits = c(0.5, 1), guide = "none") +
    scale_x_continuous(breaks = c(0.5, 0.75, 1), labels = c("0.5 chance", "0.75", "1.0"), expand = c(0, 0)) +
    labs(title = NULL, x = NULL, y = NULL) + theme_void(base_family = FONT) +
    theme(axis.text.x = element_text(size = 6.5, colour = MUTED, margin = margin(2, 0, 0, 0)),
          plot.margin = margin(2, 4, 0, 4))
  note <- ggplot() + theme_void() + xlim(0, 1) + ylim(-1, 1) +
    annotate("point", x = 0.02, y = 0, shape = 25, fill = INK, colour = INK, size = 1.3, stroke = 0) +
    annotate("text", x = 0.045, y = 0, hjust = 0, size = 6.5 * PT, colour = INK, family = FONT,
             label = sprintf("more than %.2f below the same model's clean AUROC on that test set", FAILURE_DROP))
  wrap_plots(plot_spacer(), scale, note, nrow = 1, widths = c(0.15, 1, 2.6))
})

panels <- wrap_plots(panel("practice", TRUE), panel("commfor_eval", FALSE), panel("openfake", FALSE), nrow = 1)
save_report_fig(wrap_plots(panels, key, ncol = 1, heights = c(1, 0.07)), "figure2_full_grid", height = 2.3)
