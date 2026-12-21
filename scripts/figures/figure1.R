#!/usr/bin/env Rscript
# Figure 1: AUROC against model size, one panel per test set, one line per condition.
# Headline ladder; the point is the mean of the seeds and the bar runs from the lowest seed to
# the highest. Replaces make_figures.py's figure_1.
#
#   Rscript scripts/figures/figure1.R

source("scripts/figures/theme.R")

means <- ladder_means(read_ladder()) |>
  mutate(gmacs = GMACS[model], condition = factor(condition, names(CONDITIONS)))
size_labels <- sprintf("%s\n%.2g", MODELS, GMACS)

panel <- function(test_set, first) {
  d <- filter(means, .data$test_set == !!test_set)
  ggplot(d, aes(gmacs, mean, colour = condition)) +
    geom_hline(yintercept = 0.5, colour = MUTED, linewidth = 0.35) +
    { if (first) annotate("text", x = GMACS[["atto"]], y = 0.5, label = "chance", hjust = 0.2, vjust = -0.5,
                          size = 6.5 * PT, colour = MUTED, family = FONT) } +
    geom_errorbar(aes(ymin = low, ymax = high), width = 0.06, linewidth = 0.35) +
    geom_line(linewidth = 0.7) +
    geom_point(aes(shape = condition, size = condition)) +
    scale_colour_manual(values = CONDITION_COLOURS, labels = CONDITIONS, guide = "none") +
    scale_shape_manual(values = CONDITION_SHAPES, labels = CONDITIONS, guide = "none") +
    scale_size_manual(values = CONDITION_SIZES, guide = "none") +
    scale_x_log10(breaks = GMACS, labels = size_labels, expand = expansion(mult = 0.08)) +
    scale_y_continuous(limits = c(0.48, 1), breaks = seq(0.5, 1, 0.1), expand = c(0, 0.005)) +
    labs(title = TEST_SETS[[test_set]], subtitle = TEST_SET_NOTES[[test_set]],
         x = if (test_set == "commfor_eval") "Model size (GMACs, log scale)" else NULL,
         y = if (first) "AUROC" else NULL) +
    theme_report() +
    theme(axis.text.x = element_text(lineheight = 0.9)) +
    if (!first) no_y_axis()
}

panels <- wrap_plots(panel("practice", TRUE), panel("commfor_eval", FALSE), panel("openfake", FALSE), nrow = 1)
figure <- wrap_plots(condition_key(), panels, ncol = 1, heights = c(0.1, 1))
save_report_fig(figure, "figure1_accuracy_per_cost", height = 2.55)
