#!/usr/bin/env Rscript
# Both error rates at one fixed threshold per model, under every condition: the supplement's
# companion to figure_threshold.R, drawn the same way. Headline ladder. Top row: real images
# called fake; bottom row: fake images called real. One panel per condition. In a panel the
# practice split and the two test sets run along the bottom, and within each of them every
# model has its own column: its three seeds, and a bar at their mean.
#
#   Rscript scripts/figures/figure5.R
#
# Each model's threshold calls 5% of the practice split's clean reals fake, so the dashed 5%
# line in the top row is where it was set. The top-left panel is the report's Figure 5.

source("scripts/figures/theme.R")

TARGET_FPR <- 0.05
RATES <- c(fpr = "False positive rate", fnr = "False negative rate")
SETS <- c(practice = "Practice", commfor_eval = "Eval", openfake = "OpenFake")
SPREAD <- 0.19                                          # distance between two models within a test set
HALF_BAR <- 0.075                                       # half the width of a mean bar

at <- function(test_set, model) match(test_set, names(SETS)) + SPREAD * (match(model, names(MODELS)) - 2.5)
ladder <- read_ladder()
runs <- bind_rows(lapply(names(RATES), function(r) transmute(ladder, model, test_set, condition, rate = r, value = .data[[r]]))) |>
  mutate(x = at(test_set, model), model = factor(model, names(MODELS)))
means <- bind_rows(lapply(names(RATES), function(r) mutate(ladder_means(ladder, r), rate = r))) |>
  mutate(x = at(test_set, model), model = factor(model, names(MODELS)))

panel <- function(rate, condition) {
  first <- condition == names(CONDITIONS)[1]; top <- rate == "fpr"
  here <- function(d) filter(d, .data$rate == !!rate, .data$condition == !!condition)
  p <- ggplot(here(means), aes(x, mean, colour = model))
  if (top) p <- p + geom_hline(yintercept = TARGET_FPR, colour = INK, linewidth = 0.3, linetype = "22")
  if (top && first) p <- p + annotate("text", x = 1.45, y = TARGET_FPR, label = "5%: set here", hjust = 0,
                                      vjust = -0.6, size = 5.8 * PT, colour = INK, family = FONT)
  p + geom_segment(aes(x = x - HALF_BAR, xend = x + HALF_BAR, yend = mean), linewidth = 0.7, show.legend = FALSE) +
    geom_point(data = here(runs), aes(x, value, fill = model), shape = 21, colour = "white", size = 1.3, stroke = 0.25) +
    scale_colour_manual(values = MODEL_COLOURS, guide = "none") +
    scale_fill_manual(values = MODEL_COLOURS, labels = model_sizes(" "), name = NULL) +
    scale_x_continuous(breaks = seq_along(SETS), labels = SETS, limits = c(0.5, 3.5)) +
    scale_y_continuous(limits = c(0, 0.85), breaks = seq(0, 0.75, 0.25), labels = scales::percent, expand = c(0, 0)) +
    labs(title = if (top) CONDITIONS[[condition]], x = NULL, y = if (first) RATES[[rate]]) +
    guides(fill = guide_legend(override.aes = list(size = 2.2))) +
    theme_report() +
    theme(axis.ticks.x = element_blank(), axis.text.x = if (top) element_blank() else element_text(size = rel(0.9)),
          plot.title = element_text(hjust = 0.5, face = "plain", size = rel(1.1)),
          plot.margin = margin(if (top) 3 else 8, 5, 3, 3)) +
    if (!first) no_y_axis()
}

panels <- unlist(lapply(names(RATES), function(r) lapply(names(CONDITIONS), function(c) panel(r, c))), recursive = FALSE)
figure <- wrap_plots(panels, nrow = 2, guides = "collect") & theme(legend.position = "bottom", legend.margin = margin(0, 0, 0, 0), legend.box.spacing = unit(2, "pt"))
save_report_fig(figure, "figure5_error_rates", height = 3.6)
