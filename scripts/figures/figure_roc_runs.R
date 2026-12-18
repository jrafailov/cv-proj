#!/usr/bin/env Rscript
# The ROC curves of both ladders, for the appendix: one figure per ladder, in input order. One
# panel per test set and condition, one curve per model: the mean of its three seeds' curves,
# over a band from the lowest seed to the highest.
#
#   Rscript scripts/figures/figure_roc_runs.R
#
# Reads docs/results/roc/<ladder>_runs.csv, which scripts/roc_curves.py --runs-out writes from
# the per-image scores, and docs/results/ladders/<ladder>.csv for each run's error rates.
#
# The dot on a curve is the model at its runs' own thresholds: the mean of the seeds' false
# positive and true positive rates, which the error-rate figure reports. The dotted vertical
# line is the 5% the threshold was set for, on clean practice images. The AUC beside a model
# is the mean of its seeds.

source("scripts/figures/theme.R")

ORDER <- c("base", "nano", "pico", "atto")              # largest first, in the key and the AUROC list
TARGET <- 0.05
RATE_AXIS <- list(breaks = c(0, 0.5, 1), labels = c("0.00", "0.50", "1.00"), limits = c(0, 1), expand = c(0, 0.02))
ROW_NAMES <- c(practice = "Practice", commfor_eval = "Eval", openfake = "OpenFake")

draw <- function(ladder, name) {
  curves <- read.csv(file.path("docs/results/roc", paste0(ladder, "_runs.csv")), stringsAsFactors = FALSE) |>
    mutate(model = factor(model, ORDER))
  cells <- length(TEST_SETS) * length(CONDITIONS)
  if (n_distinct(curves[c("run_id", "test_set", "condition")]) != 3 * length(ORDER) * cells)
    stop(ladder, " does not have three runs per model, test set and condition")
  points <- read.csv(file.path("docs/results/ladders", paste0(ladder, ".csv")), stringsAsFactors = FALSE) |>
    group_by(model = factor(model, ORDER), test_set, condition) |>
    summarise(x = mean(fpr), y = mean(1 - fnr), .groups = "drop")
  aurocs <- distinct(curves, run_id, model, test_set, condition, auroc) |>
    group_by(model, test_set, condition) |> summarise(auroc = mean(auroc), .groups = "drop") |>
    mutate(y = 0.04 + 0.1 * (length(ORDER) - as.integer(model)), text = sprintf("AUC = %.2f", auroc))
  curves <- curves |> group_by(model, test_set, condition, fpr) |>
    summarise(low = min(tpr), high = max(tpr), tpr = mean(tpr), .groups = "drop")

  panel <- function(test_set, condition) {
    top <- test_set == names(TEST_SETS)[1]; first <- condition == names(CONDITIONS)[1]
    here <- function(d) filter(d, .data$test_set == !!test_set, .data$condition == !!condition)
    ggplot(here(curves), aes(fpr, tpr, colour = model)) +
      annotate("segment", x = 0, y = 0, xend = 1, yend = 1, colour = INK, linewidth = 0.25) +
      geom_vline(xintercept = TARGET, colour = MUTED, linewidth = 0.25, linetype = "11") +
      geom_ribbon(aes(ymin = low, ymax = high, fill = model), colour = NA, alpha = 0.18, show.legend = FALSE) +
      geom_line(linewidth = 0.55) +
      geom_point(data = here(points), aes(x, y, fill = model, shape = "at its threshold"), colour = INK, size = 2.3,
                 stroke = 0.5) +
      geom_text(data = here(aurocs), aes(x = 0.99, y = y, label = text), hjust = 1, size = 6.3 * PT, family = FONT,
                fontface = "bold", show.legend = FALSE) +
      scale_colour_manual(values = MODEL_COLOURS, labels = MODELS[ORDER], name = "Model") +
      scale_fill_manual(values = MODEL_COLOURS, guide = "none") +
      scale_shape_manual(values = c(`at its threshold` = 21), name = "Each model") +
      do.call(scale_x_continuous, RATE_AXIS) + do.call(scale_y_continuous, RATE_AXIS) +
      coord_fixed() +
      labs(title = if (top) CONDITIONS[[condition]], x = NULL,
           y = if (first) paste0(ROW_NAMES[[test_set]], "\nTrue positive rate") else NULL) +
      guides(colour = guide_legend(order = 1, override.aes = list(linewidth = 0.7, shape = NA)),
             shape = guide_legend(order = 2, override.aes = list(fill = "white", linetype = 0))) +
      theme_report() +
      theme(plot.title = element_text(hjust = 0.5, face = "plain", size = rel(1.1)),
            panel.grid.major.y = element_blank(), axis.title.y = element_text(colour = INK),
            legend.title = element_text(colour = INK, size = rel(0.95)), legend.key.width = unit(1.2, "lines"),
            plot.margin = margin(2, 4, 2, 2))
  }

  panels <- unlist(lapply(names(TEST_SETS), function(t) lapply(names(CONDITIONS), function(c) panel(t, c))), recursive = FALSE)
  figure <- wrap_plots(panels, nrow = length(TEST_SETS), guides = "collect") +
    plot_annotation(caption = "False positive rate",
                    theme = theme(plot.caption = element_text(hjust = 0.44, size = BASE, family = FONT, colour = INK,
                                                              margin = margin(2, 0, 0, 0)),
                                  plot.margin = margin(0, 0, 2, 0))) &
    theme(legend.position = "right")
  save_report_fig(figure, name, height = 4.7)
}

draw("open_images_500k_input", "figure_roc_runs_open_images")
draw("plain_500k_input", "figure_roc_runs_plain")
