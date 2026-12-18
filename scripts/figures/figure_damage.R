#!/usr/bin/env Rscript
# How much AUROC each model loses under each damage condition, headline ladder, input order.
# One column wide. Draws what the report's tables tab:size (its damage columns) and tab:how list.
#
#   Rscript scripts/figures/figure_damage.R
#
# Reads aigi.stats's damage_drop.csv: the drop from the model's own clean AUROC, with its
# bootstrap interval and rule 4's outcome. The dashed line is the plan's 0.10 limit (rule 6).
# A bar is faint where the drop is not a confirmed difference from zero.

source("scripts/figures/theme.R")

DROPS <- "docs/results/statistics/open-images-500k-input/damage_drop.csv"
LIMIT <- 0.10
SETS <- TEST_SETS[c("commfor_eval", "openfake")]
DAMAGE <- CONDITIONS[c("downscale", "social", "jpeg50")]

drops <- read.csv(DROPS, stringsAsFactors = FALSE, check.names = FALSE) |>
  filter(test_set %in% names(SETS)) |>
  mutate(model = factor(model, names(MODELS)), condition = factor(condition, names(DAMAGE)),
         claimed = outcome == "difference")
if (nrow(drops) != length(SETS) * length(DAMAGE) * length(MODELS)) stop(DROPS, " does not have every model, test set and condition")
top <- max(drops$high, LIMIT) * 1.08

panel <- function(test_set) {
  last <- test_set == tail(names(SETS), 1)
  d <- filter(drops, .data$test_set == !!test_set)
  dodge <- position_dodge(width = 0.8)
  ggplot(d, aes(condition, estimate, fill = model, group = model)) +
    geom_col(aes(alpha = claimed), position = dodge, width = 0.74) +
    geom_errorbar(aes(ymin = low, ymax = high), position = dodge, width = 0.25, linewidth = 0.3, colour = GREY) +
    geom_hline(yintercept = LIMIT, colour = INK, linewidth = 0.3, linetype = "22") +
    { if (!last) annotate("text", x = 0.45, y = LIMIT, label = "0.10 limit", hjust = 0, vjust = -0.5,
                          size = 6 * PT, colour = INK, family = FONT) } +
    scale_fill_manual(values = MODEL_COLOURS, guide = "none") +
    scale_alpha_manual(values = c(`TRUE` = 1, `FALSE` = 0.3), guide = "none") +
    scale_x_discrete(labels = DAMAGE) +
    scale_y_continuous(limits = c(0, top), breaks = seq(0, 0.15, 0.05), expand = c(0, 0)) +
    labs(title = SETS[[test_set]], x = NULL, y = "AUROC lost to damage") +
    theme_report(base = 7) +
    theme(axis.ticks.x = element_blank(), axis.text.x = if (last) element_text() else element_blank())
}

figure <- wrap_plots(model_key(), panel("commfor_eval"), panel("openfake"), ncol = 1, heights = c(0.08, 1, 1))
save_report_fig(figure, "figure_damage", height = 3.1, width = COL_WIDTH)
