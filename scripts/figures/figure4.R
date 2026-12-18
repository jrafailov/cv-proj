#!/usr/bin/env Rscript
# Figure 4: the gain from distillation (taught minus control AUROC) for Atto and Pico under each
# condition, on Eval and on OpenFake, from aigi.distill_stats's gain.csv. One column wide.
# Replaces make_figure4.py.
#
#   Rscript scripts/figures/figure4.R                       # the runs of record, input order
#   Rscript scripts/figures/figure4.R path/to/gain.csv      # another table, e.g. the repeat
#
# One panel per test set, the conditions along it, one point per student with its interval.
# Every point is drawn alike; which gains rule 4 counts as differences is in the report's text
# and table.

source("scripts/figures/theme.R")

args <- commandArgs(trailingOnly = TRUE)
GAIN <- if (length(args)) args[[1]] else "docs/results/statistics/distillation-record-input/gain.csv"
STUDENTS <- c(atto = "Atto", pico = "Pico")
SETS <- TEST_SETS[c("commfor_eval", "openfake")]
CLAIMED <- "difference"

gain <- read.csv(GAIN, stringsAsFactors = FALSE)
wanted <- expand.grid(test_set = names(SETS), condition = names(CONDITIONS), model = names(STUDENTS),
                      stringsAsFactors = FALSE)
missing <- anti_join(wanted, gain, by = c("test_set", "condition", "model"))
if (nrow(missing)) stop(GAIN, " is missing ", nrow(missing), " cells, the first being ", paste(missing[1, ], collapse = " / "))
gain <- semi_join(gain, wanted, by = c("test_set", "condition", "model")) |>
  mutate(condition = factor(condition, names(CONDITIONS)), claimed = outcome == CLAIMED)

STUDENT_COLOURS <- MODEL_COLOURS[names(STUDENTS)]
span <- range(c(0, gain$low, gain$high))
pad <- 0.1 * diff(span)

panel <- function(test_set) {
  first <- test_set == names(SETS)[1]
  d <- filter(gain, .data$test_set == !!test_set)
  dodge <- position_dodge(width = 0.45)
  ggplot(d, aes(condition, estimate, colour = model, group = model)) +
    geom_hline(yintercept = 0, colour = INK, linewidth = 0.3) +
    geom_errorbar(aes(ymin = low, ymax = high), width = 0.18, linewidth = 0.45, position = dodge) +
    geom_point(size = 1.8, position = dodge) +
    scale_colour_manual(values = STUDENT_COLOURS, labels = model_sizes(" ", names(STUDENTS)), name = NULL) +
    scale_x_discrete(labels = CONDITIONS) +
    scale_y_continuous(limits = span + c(-pad, pad), breaks = scales::breaks_extended(5),
                       labels = function(v) sprintf("%+.2f", v), expand = c(0, 0)) +
    labs(title = SETS[[test_set]], x = NULL, y = if (first) "AUROC, taught minus control") +
    theme_report(base = 7) +
    theme(axis.ticks.x = element_blank(), axis.line.x = element_blank(),
          axis.text.x = element_text(angle = 35, hjust = 1), legend.position = "top",
          legend.margin = margin(0, 0, 0, 0), legend.box.spacing = unit(2, "pt")) +
    if (!first) no_y_axis()
}

figure <- wrap_plots(lapply(names(SETS), panel), nrow = 1, guides = "collect") &
  theme(legend.position = "top")
save_report_fig(figure, "figure4_distillation", height = 2.3, width = COL_WIDTH)
