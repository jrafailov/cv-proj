#!/usr/bin/env Rscript
# Figure 5: error rates at one fixed threshold per model, headline ladder. Top row: real images
# called fake; bottom row: fake images called real. Each model's threshold calls 5% of the
# practice split's clean reals fake, so the top row's 5% line is where it was set. Mean of the
# seeds. Replaces make_figures.py's figure_5.
#
#   Rscript scripts/figures/figure5.R

source("scripts/figures/theme.R")

TARGET_FPR <- 0.05
RATES <- c(fpr = "Real images called fake", fnr = "Fake images called real")

runs <- read_ladder()
if (anyNA(runs$fpr) || anyNA(runs$fnr)) stop("the ladder table has rows without fpr or fnr")
rates <- bind_rows(lapply(names(RATES), function(r) mutate(ladder_means(runs, r), rate = r))) |>
  mutate(model = factor(model, names(MODELS)), condition = factor(condition, names(CONDITIONS)))

panel <- function(rate, test_set) {
  first <- test_set == "practice"; top <- rate == "fpr"
  d <- filter(rates, .data$rate == !!rate, .data$test_set == !!test_set)
  p <- ggplot(d, aes(model, mean, fill = condition)) +
    geom_col(position = position_dodge(width = 0.82), width = 0.78)
  if (top) p <- p + geom_hline(yintercept = TARGET_FPR, colour = INK, linewidth = 0.35)
  if (top && first) p <- p +
    # Above the bars, with a leader down the gap between Atto's bars and Pico's.
    annotate("segment", x = 1.5, xend = 1.5, y = 0.5, yend = TARGET_FPR + 0.01, colour = INK, linewidth = 0.3) +
    annotate("text", x = 1.42, y = 0.5, label = "5%: where each threshold was set", hjust = 0,
             vjust = -0.5, size = 6.5 * PT, colour = INK, family = FONT)
  p + scale_fill_manual(values = CONDITION_COLOURS, guide = "none") +
    scale_x_discrete(labels = MODELS) +
    scale_y_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.25), labels = scales::percent,
                       expand = c(0, 0)) +
    labs(title = if (top) TEST_SETS[[test_set]], subtitle = if (top) TEST_SET_NOTES[[test_set]],
         x = NULL, y = if (first) RATES[[rate]]) +
    theme_report() +
    theme(axis.ticks.x = element_blank(), axis.text.x = if (top) element_blank() else element_text(),
          plot.margin = margin(if (top) 3 else 8, 6, 3, 3)) +
    if (!first) no_y_axis()
}

panels <- wrap_plots(lapply(names(RATES), function(r) lapply(names(TEST_SETS), function(t) panel(r, t))) |>
                       unlist(recursive = FALSE), nrow = 2)
save_report_fig(wrap_plots(condition_key(bars = TRUE), panels, ncol = 1, heights = c(0.06, 1)),
                "figure5_error_rates", height = 3.5)
