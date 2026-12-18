#!/usr/bin/env Rscript
# ROC curves of the four models, headline ladder, input order: one panel per test set and
# condition, one curve per model, its AUROC printed in its colour.
#
#   Rscript scripts/figures/figure_roc.R
#
# Reads docs/results/roc/open_images_500k_input.csv, which scripts/roc_curves.py writes from the
# per-image scores. A model's curve is the mean of its three seeds' ROC curves, and the AUROC
# beside it is the mean of the seeds' AUROCs, the number the report's tables give.
#
# In this figure a colour is a model, not a condition, so the condition titles stay black.

source("scripts/figures/theme.R")

CURVES <- "docs/results/roc/open_images_500k_input.csv"
ORDER <- c("base", "nano", "pico", "atto")              # largest first, in the key and the AUROC list
MODEL_COLOURS <- c(base = INK, nano = AQUA, pico = PURPLE, atto = SKY)
SETS <- c(commfor_eval = "Eval", openfake = "OpenFake")

curves <- read.csv(CURVES, stringsAsFactors = FALSE) |>
  filter(test_set %in% names(SETS)) |> mutate(model = factor(model, ORDER))
if (n_distinct(curves[c("model", "test_set", "condition")]) != length(ORDER) * length(SETS) * length(CONDITIONS))
  stop(CURVES, " does not have one curve per model, test set and condition")
aurocs <- distinct(curves, model, test_set, condition, auroc) |>
  mutate(y = 0.04 + 0.1 * (length(ORDER) - as.integer(model)), text = sprintf("AUC = %.2f", auroc))

RATE_AXIS <- list(breaks = c(0, 0.5, 1), labels = c("0.00", "0.50", "1.00"), limits = c(0, 1), expand = c(0, 0.02))

panel <- function(test_set, condition) {
  top <- test_set == names(SETS)[1]; first <- condition == names(CONDITIONS)[1]
  d <- filter(curves, .data$test_set == !!test_set, .data$condition == !!condition)
  a <- filter(aurocs, .data$test_set == !!test_set, .data$condition == !!condition)
  ggplot(d, aes(fpr, tpr, colour = model)) +
    annotate("segment", x = 0, y = 0, xend = 1, yend = 1, colour = INK, linewidth = 0.25) +
    geom_line(linewidth = 0.55) +
    geom_text(data = a, aes(x = 0.99, y = y, label = text), hjust = 1, size = 6.3 * PT, family = FONT,
              fontface = "bold", show.legend = FALSE) +
    scale_colour_manual(values = MODEL_COLOURS, labels = MODELS[ORDER], name = "Model") +
    do.call(scale_x_continuous, RATE_AXIS) + do.call(scale_y_continuous, RATE_AXIS) +
    coord_fixed() +
    labs(title = if (top) CONDITIONS[[condition]], x = NULL,
         y = if (first) paste0(SETS[[test_set]], "\nTrue positive rate") else NULL) +
    theme_report() +
    theme(plot.title = element_text(hjust = 0.5, face = "plain", size = rel(1.1)),
          panel.grid.major.y = element_blank(), axis.title.y = element_text(colour = INK),
          legend.title = element_text(colour = INK, size = rel(0.95)), legend.key.width = unit(1.2, "lines"),
          plot.margin = margin(2, 4, 2, 2))
}

panels <- unlist(lapply(names(SETS), function(t) lapply(names(CONDITIONS), function(c) panel(t, c))), recursive = FALSE)
figure <- wrap_plots(panels, nrow = 2, guides = "collect") +
  plot_annotation(caption = "False positive rate",
                  theme = theme(plot.caption = element_text(hjust = 0.44, size = BASE, family = FONT, colour = INK,
                                                            margin = margin(2, 0, 0, 0)),
                                plot.margin = margin(0, 0, 2, 0))) &
  theme(legend.position = "right")
save_report_fig(figure, "figure_roc", height = 3.2)
