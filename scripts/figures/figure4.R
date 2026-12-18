#!/usr/bin/env Rscript
# Figure 4: the gain from distillation (taught minus control AUROC) for Atto and Pico under each
# condition, on Eval and on OpenFake, from aigi.distill_stats's gain.csv. One column wide.
# Replaces make_figure4.py.
#
#   Rscript scripts/figures/figure4.R                       # the runs of record, input order
#   Rscript scripts/figures/figure4.R path/to/gain.csv      # another table, e.g. the repeat
#
# Rule 4 lets a gain be claimed only where the comparison's outcome is "difference". A claimed
# bar is solid with a diamond beyond its interval; any other bar ("no meaningful difference" or
# "open") is drawn faint with no mark, so the figure never shows a gain the text would not claim.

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

panel <- function(test_set, model) {
  first <- model == "atto"
  rows <- filter(gain, .data$test_set == !!test_set)
  d <- filter(rows, .data$model == !!model)
  span <- range(c(0, rows$low, rows$high))          # both students of a test set share one scale
  pad <- 0.12 * diff(span)
  ggplot(d, aes(condition, estimate, fill = condition)) +
    geom_hline(yintercept = 0, colour = MUTED, linewidth = 0.35) +
    geom_col(aes(alpha = claimed), width = 0.72) +
    geom_errorbar(aes(ymin = low, ymax = high, alpha = claimed), width = 0.25, linewidth = 0.35, colour = INK) +
    geom_point(data = filter(d, claimed), aes(y = ifelse(estimate >= 0, high, low) + sign(estimate) * 0.45 * pad),
               shape = 18, size = 1.8, colour = INK) +
    scale_fill_manual(values = CONDITION_COLOURS, guide = "none") +
    scale_alpha_manual(values = c(`TRUE` = 1, `FALSE` = 0.3), guide = "none") +
    scale_x_discrete(labels = CONDITIONS) +
    scale_y_continuous(limits = span + c(-pad, pad), breaks = scales::breaks_extended(4), expand = c(0, 0)) +
    labs(title = if (test_set == "commfor_eval") STUDENTS[[model]], subtitle = NULL, x = NULL,
         y = if (first) paste0(SETS[[test_set]], "\nAUROC gain") else NULL) +
    theme_report(base = 7) +
    theme(axis.ticks.x = element_blank(), axis.line.x = element_blank(),
          axis.text.x = if (test_set == "openfake") element_text(angle = 35, hjust = 1, size = rel(0.85))
                        else element_blank(),
          plot.title = element_text(hjust = 0.5)) +
    if (!first) no_y_axis()
}

key <- ggplot() + theme_void() + xlim(0, 1) + ylim(-1, 1) +
  annotate("point", x = 0.03, y = 0, shape = 18, size = 1.8, colour = INK) +
  annotate("text", x = 0.06, y = 0, hjust = 0, size = 6 * PT, colour = INK, family = FONT,
           label = "a difference by rule 4;  faint: not claimed as one")

panels <- wrap_plots(panel("commfor_eval", "atto"), panel("commfor_eval", "pico"),
                     panel("openfake", "atto"), panel("openfake", "pico"), nrow = 2)
save_report_fig(wrap_plots(panels, key, ncol = 1, heights = c(1, 0.05)), "figure4_distillation",
                height = 3.4, width = COL_WIDTH)
