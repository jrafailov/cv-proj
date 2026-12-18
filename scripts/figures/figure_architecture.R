#!/usr/bin/env Rscript
# Clean AUROC on each architecture group's fakes, Eval, headline ladder, input order: one dot
# per model, with its bootstrap interval. One column wide. Draws the headline half of the
# report's table tab:architecture.
#
#   Rscript scripts/figures/figure_architecture.R
#
# Reads aigi.stats's by_architecture.csv. A group's fakes are scored against every real image
# in Eval. The number under a group is how many of Eval's generators are in it.

source("scripts/figures/theme.R")

GROUPS <- "docs/results/statistics/open-images-500k-input/by_architecture.csv"

groups <- read.csv(GROUPS, stringsAsFactors = FALSE) |>
  filter(test_set == "commfor_eval", condition == "clean") |>
  mutate(model = factor(model, names(MODELS)))
# Groups run from the one Base scores highest on to the one it scores lowest on.
ranked <- groups |> filter(model == "base") |> arrange(desc(auroc))
groups <- mutate(groups, architecture = factor(architecture, ranked$architecture))
NAMES <- c(Commercial = "commercial", GAN = "GAN", LatDiff = "latent\ndiffusion", PixDiff = "pixel\ndiffusion", Other = "other")
if (length(setdiff(ranked$architecture, names(NAMES)))) stop("an architecture group has no name here")
labels <- setNames(sprintf("%s\n(%d)", NAMES[ranked$architecture], ranked$n_generators), ranked$architecture)

dodge <- position_dodge(width = 0.6)
panel <- ggplot(groups, aes(architecture, auroc, colour = model)) +
  geom_hline(yintercept = 0.5, colour = MUTED, linewidth = 0.35) +
  annotate("text", x = 0.45, y = 0.5, label = "chance", hjust = 0, vjust = -0.5, size = 6 * PT, colour = MUTED, family = FONT) +
  geom_errorbar(aes(ymin = low, ymax = high), position = dodge, width = 0.22, linewidth = 0.3) +
  geom_point(position = dodge, size = 1.6) +
  scale_colour_manual(values = MODEL_COLOURS, guide = "none") +
  scale_x_discrete(labels = labels) +
  scale_y_continuous(limits = c(0.47, 1), breaks = seq(0.5, 1, 0.1), expand = c(0, 0)) +
  labs(x = "Generator architecture (number of generators)", y = "AUROC, clean images") +
  theme_report(base = 7) +
  theme(axis.ticks.x = element_blank(), axis.text.x = element_text(lineheight = 0.95, vjust = 1))

save_report_fig(wrap_plots(model_key(), panel, ncol = 1, heights = c(0.08, 1)), "figure_architecture",
                height = 2.4, width = COL_WIDTH)
