#!/usr/bin/env Rscript
# The threshold does not transfer: the share of clean real images each model calls fake, on the
# practice split where its threshold was set and on the two test sets. Headline ladder. Each model
# has its own column in each test set: its three seeds and a bar at their mean. One column wide. The six-panel figure5.R, now in the
# report's supplement, adds the damage conditions and the fakes called real.
#
#   Rscript scripts/figures/figure_threshold.R
#
# Each model's threshold calls 5% of the practice split's clean reals fake, so every model sits on
# the dashed 5% line there.

source("scripts/figures/theme.R")

TARGET_FPR <- 0.05
SETS <- c(practice = "Practice\nsplit", commfor_eval = "Eval", openfake = "OpenFake")
SPREAD <- 0.17                                          # distance between two models within a test set
HALF_BAR <- 0.06                                        # half the width of a mean bar

at <- function(test_set, model) match(test_set, names(SETS)) + SPREAD * (match(model, names(MODELS)) - 2.5)
runs <- read_ladder() |> filter(condition == "clean") |>
  mutate(model = factor(model, names(MODELS)), x = at(test_set, model))
rates <- ladder_means(read_ladder(), "fpr") |> filter(condition == "clean") |>
  mutate(model = factor(model, names(MODELS)), x = at(test_set, model), label = sprintf("%.0f%%", 100 * mean))

# The test sets are separate categories, so nothing is joined. Within a test set each model has
# its own column: its three seeds one above another, so their spread can be seen, and a bar at
# their mean.
figure <- ggplot(rates, aes(x, mean, colour = model)) +
  geom_hline(yintercept = TARGET_FPR, colour = INK, linewidth = 0.3, linetype = "22") +
  annotate("text", x = 1.45, y = TARGET_FPR, label = "5%: where each threshold was set", hjust = 0, vjust = -0.6,
           size = 6.3 * PT, colour = INK, family = FONT) +
  geom_segment(aes(x = x - HALF_BAR, xend = x + HALF_BAR, yend = mean), linewidth = 0.8, show.legend = FALSE) +
  geom_point(data = runs, aes(x, fpr, fill = model), shape = 21, colour = "white", size = 1.7, stroke = 0.35) +
  geom_text(data = filter(rates, test_set != "practice"), aes(y = high, label = label), vjust = -0.8, size = 5.5 * PT,
            family = FONT, fontface = "bold", show.legend = FALSE) +
  scale_colour_manual(values = MODEL_COLOURS, guide = "none") +
  scale_fill_manual(values = MODEL_COLOURS, labels = model_sizes(" "), name = NULL) +
  scale_x_continuous(breaks = seq_along(SETS), labels = SETS, limits = c(0.55, 3.45)) +
  scale_y_continuous(limits = c(0, 0.52), breaks = seq(0, 0.5, 0.1), labels = scales::percent, expand = c(0, 0)) +
  labs(x = NULL, y = "False positive rate") +
  guides(fill = guide_legend(override.aes = list(size = 2.2))) +
  theme_report(base = 7) +
  theme(axis.ticks.x = element_blank(), axis.text.x = element_text(lineheight = 0.9), legend.position = "top",
        legend.margin = margin(0, 0, 0, 0), legend.box.spacing = unit(2, "pt"), legend.key.width = unit(0.6, "lines"))
save_report_fig(figure, "figure_threshold", height = 2.2, width = COL_WIDTH)
