#!/usr/bin/env Rscript
# Clean AUROC on each architecture group's fakes, Eval, headline ladder, input order. The models
# run smallest to largest, one line per group with its bootstrap intervals, named at its right
# end with how many of Eval's generators it has. GAN is the coloured line: it is the group that
# moves most between the three small models and Base. One column wide. Draws the headline half
# of the report's table tab:architecture.
#
#   Rscript scripts/figures/figure_architecture.R
#
# Reads aigi.stats's by_architecture.csv. A group's fakes are scored against every real image
# in Eval.

source("scripts/figures/theme.R")

GROUPS <- "docs/results/statistics/open-images-500k-input/by_architecture.csv"
NAMES <- c(Commercial = "commercial", GAN = "GAN", LatDiff = "latent diffusion", PixDiff = "pixel diffusion", Other = "other")
LABEL_GAP <- 0.04                                       # least AUROC between two names at the right

groups <- read.csv(GROUPS, stringsAsFactors = FALSE) |>
  filter(test_set == "commfor_eval", condition == "clean") |>
  mutate(x = match(model, names(MODELS)), gan = architecture == "GAN")
if (nrow(groups) != length(NAMES) * length(MODELS)) stop(GROUPS, " does not have every group and model")

# Names sit at the lines' right ends, pushed apart where the ends are close.
ends <- groups |> filter(model == "base") |> arrange(desc(auroc)) |>
  mutate(label = sprintf("%s (%d)", NAMES[architecture], n_generators), at = auroc)
ends$at[1] <- min(ends$at[1] + LABEL_GAP, 0.985)
for (i in seq_len(nrow(ends))[-1]) ends$at[i] <- min(ends$at[i], ends$at[i - 1] - LABEL_GAP)

figure <- ggplot(groups, aes(x, auroc, group = architecture, colour = gan)) +
  geom_hline(yintercept = 0.5, colour = INK, linewidth = 0.3) +
  annotate("text", x = 0.75, y = 0.5, label = "chance", hjust = 0, vjust = -0.5, size = 6 * PT, colour = INK, family = FONT) +
  geom_line(aes(linewidth = gan)) + geom_errorbar(aes(ymin = low, ymax = high), width = 0.08, linewidth = 0.3) +
  geom_point(size = 1.5) +
  geom_segment(data = ends, aes(x = 4.06, xend = 4.16, y = auroc, yend = at), linewidth = 0.25) +
  geom_text(data = ends, aes(x = 4.2, y = at, label = label, fontface = ifelse(gan, "bold", "plain")), hjust = 0,
            size = 6.5 * PT, family = FONT) +
  scale_colour_manual(values = c(`TRUE` = VERMILION, `FALSE` = GREY), guide = "none") +
  scale_linewidth_manual(values = c(`TRUE` = 1, `FALSE` = 0.6), guide = "none") +
  scale_x_continuous(breaks = seq_along(MODELS), labels = model_sizes(), limits = c(0.75, 6.2)) +
  scale_y_continuous(limits = c(0.47, 1), breaks = seq(0.5, 1, 0.1), expand = c(0, 0)) +
  labs(x = NULL, y = "AUROC, clean images") + theme_report(base = 7) + theme(axis.ticks.x = element_blank(), axis.text.x = element_text(lineheight = 0.95))
save_report_fig(figure, "figure_architecture", height = 2.3, width = COL_WIDTH)
