#!/usr/bin/env Rscript
# What training with Open Images changes: AUROC on the headline ladder minus AUROC on the plain
# 500K ladder, per model and condition, input order. One column wide. Draws what the report's
# table tab:gap lists.
#
#   Rscript scripts/figures/figure_ladders.R
#
# Reads aigi.stats's ladder_difference.csv: the difference with its bootstrap interval and
# rule 4's outcome. A bar is faint where the difference is not a confirmed one.

source("scripts/figures/theme.R")

GAPS <- "docs/results/statistics/open-images-500k-input/ladder_difference.csv"
SETS <- TEST_SETS[c("commfor_eval", "openfake")]

gaps <- read.csv(GAPS, stringsAsFactors = FALSE) |>
  filter(test_set %in% names(SETS)) |>
  mutate(model = factor(model, names(MODELS)), condition = factor(condition, names(CONDITIONS)),
         claimed = outcome == "difference")
if (nrow(gaps) != length(SETS) * length(CONDITIONS) * length(MODELS)) stop(GAPS, " does not have every model, test set and condition")
span <- range(c(0, gaps$low, gaps$high)) * 1.08

panel <- function(test_set) {
  last <- test_set == tail(names(SETS), 1)
  d <- filter(gaps, .data$test_set == !!test_set)
  dodge <- position_dodge(width = 0.8)
  ggplot(d, aes(condition, estimate, fill = model, group = model)) +
    geom_col(aes(alpha = claimed), position = dodge, width = 0.74) +
    geom_errorbar(aes(ymin = low, ymax = high), position = dodge, width = 0.25, linewidth = 0.3, colour = GREY) +
    geom_hline(yintercept = 0, colour = INK, linewidth = 0.35) +
    scale_fill_manual(values = MODEL_COLOURS, guide = "none") +
    scale_alpha_manual(values = c(`TRUE` = 1, `FALSE` = 0.3), guide = "none") +
    scale_x_discrete(labels = CONDITIONS) +
    scale_y_continuous(limits = span, breaks = seq(-0.05, 0.1, 0.05), expand = c(0, 0)) +
    labs(title = SETS[[test_set]], x = NULL, y = "AUROC gained with\nOpen Images") +
    theme_report(base = 7) +
    theme(axis.ticks.x = element_blank(), axis.line.x = element_blank(),
          axis.text.x = if (last) element_text() else element_blank())
}

figure <- wrap_plots(model_key(), panel("commfor_eval"), panel("openfake"), ncol = 1, heights = c(0.08, 1, 1))
save_report_fig(figure, "figure_ladders", height = 3.1, width = COL_WIDTH)
