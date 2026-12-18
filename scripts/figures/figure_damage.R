#!/usr/bin/env Rscript
# How much AUROC each model loses under each damage condition, headline ladder, input order,
# with the models in order of size so that a slope is the answer to hypothesis 1's second half:
# if smaller models lost more, every line would fall from left to right. One column wide.
# Draws what the report's tables tab:size (its damage columns) and tab:how list.
#
#   Rscript scripts/figures/figure_damage.R
#
# Reads aigi.stats's damage_drop.csv: the drop from the model's own clean AUROC, with its
# bootstrap interval. The dashed line is the plan's 0.10 limit (rule 6).

source("scripts/figures/theme.R")

DROPS <- "docs/results/statistics/open-images-500k-input/damage_drop.csv"
LIMIT <- 0.10
SETS <- TEST_SETS[c("commfor_eval", "openfake")]
DAMAGE <- c("downscale", "social", "jpeg50")

drops <- read.csv(DROPS, stringsAsFactors = FALSE, check.names = FALSE) |>
  filter(test_set %in% names(SETS)) |>
  mutate(x = match(model, names(MODELS)), condition = factor(condition, DAMAGE))
if (nrow(drops) != length(SETS) * length(DAMAGE) * length(MODELS)) stop(DROPS, " does not have every model, test set and condition")
top <- max(drops$high, LIMIT) * 1.06

panel <- function(test_set, first) {
  d <- filter(drops, .data$test_set == !!test_set)
  ggplot(d, aes(x, estimate, colour = condition)) +
    geom_hline(yintercept = LIMIT, colour = INK, linewidth = 0.3, linetype = "22") +
    { if (first) annotate("text", x = 0.7, y = LIMIT, label = "0.10 limit", hjust = 0, vjust = -0.5,
                          size = 6 * PT, colour = INK, family = FONT) } +
    geom_line(linewidth = 0.8) +
    geom_errorbar(aes(ymin = low, ymax = high), width = 0.1, linewidth = 0.35) +
    geom_point(aes(shape = condition, size = condition)) +
    scale_colour_manual(values = CONDITION_COLOURS, guide = "none") +
    scale_shape_manual(values = CONDITION_SHAPES, guide = "none") +
    scale_size_manual(values = CONDITION_SIZES, guide = "none") +
    scale_x_continuous(breaks = seq_along(MODELS), labels = model_sizes(), limits = c(0.7, length(MODELS) + 0.3)) +
    scale_y_continuous(limits = c(0, top), breaks = seq(0, 0.15, 0.05), expand = c(0, 0)) +
    labs(title = SETS[[test_set]], x = NULL, y = if (first) "AUROC lost to damage") +
    theme_report(base = 7) + theme(axis.ticks.x = element_blank(), axis.text.x = element_text(lineheight = 0.95)) +
    if (!first) no_y_axis()
}

panels <- wrap_plots(panel("commfor_eval", TRUE), panel("openfake", FALSE), nrow = 1) +
  plot_annotation(caption = "Model, smallest to largest",
                  theme = theme(plot.caption = element_text(hjust = 0.58, size = 6.5, family = FONT, colour = INK,
                                                            margin = margin(0, 0, 0, 0)), plot.margin = margin(0, 0, 1, 0)))
figure <- wrap_plots(condition_key(conditions = DAMAGE), wrap_elements(full = panels), ncol = 1, heights = c(0.09, 1))
save_report_fig(figure, "figure_damage", height = 2.35, width = COL_WIDTH)
