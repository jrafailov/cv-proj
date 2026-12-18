#!/usr/bin/env Rscript
# Figure 6: Base against the three small models on every OpenFake generator, along the
# generators' release dates. Headline ladder, clean condition. For each generator a black dot
# is Base's AUROC and a blue dot is the mean of Atto's, Pico's and Nano's, each a mean of the
# seeds in the errors table, joined by a line and named above. Full width and short, so the scatter from one generator to the
# next can be seen along the timeline.
#
#   Rscript scripts/figures/figure6.R
#
# A generator with a release date in docs/generator_dates.csv sits on the timeline; one with
# none sits past a dashed break. Two generators released within days of each other are nudged
# apart so both can be seen. The trend slope the report quotes comes from make_figure6.py.

source("scripts/figures/theme.R")

ERRORS <- "docs/results/errors_by_group_open_images.csv"
DATES <- "docs/generator_dates.csv"
SMALL <- c("atto", "pico", "nano")
NUDGE <- 0.045                                          # years: least distance between two generators drawn

errors <- read.csv(ERRORS, stringsAsFactors = FALSE) |>
  filter(test_set == "openfake", condition == "clean", kind == "generator") |>
  mutate(model = sub("^[^-]+-([a-z]+)-.*$", "\\1", run_id))
if (!setequal(unique(errors$model), names(MODELS))) stop(ERRORS, " does not have exactly the four models")
auroc <- errors |> mutate(size = ifelse(model %in% SMALL, "small", "base")) |>
  group_by(generator = group, size) |> summarise(auroc = mean(auroc), .groups = "drop") |>
  pivot_wider(names_from = size, values_from = auroc)
dates <- read.csv(DATES, stringsAsFactors = FALSE) |> filter(dataset == "openfake")
unknown <- setdiff(auroc$generator, dates$generator)
if (length(unknown)) stop(DATES, " has no row for ", length(unknown), " generators scored, the first being ", unknown[1])

year <- function(date) { d <- as.Date(date); as.numeric(format(d, "%Y")) + (as.numeric(format(d, "%j")) - 1) / 365.25 }
points <- inner_join(auroc, dates, by = "generator") |>
  mutate(dated = !is.na(release_date) & release_date != "", x = ifelse(dated, year(release_date), NA_real_)) |> arrange(x)
for (i in seq_len(nrow(points))[-1]) if (isTRUE(points$x[i] - points$x[i - 1] < NUDGE)) points$x[i] <- points$x[i - 1] + NUDGE
last <- max(points$x, na.rm = TRUE)
BREAK <- last + 0.09                                    # the dashed line between dated and undated
undated <- which(!points$dated)
points$x[undated] <- BREAK + 0.1 + 0.1 * (seq_along(undated) - 1)
first_year <- floor(min(points$x))
message(sprintf("Base is above the small models' mean on %d of %d generators", sum(points$base > points$small), nrow(points)))

YLIM <- c(0.45, 1)
NAMES_AT <- 1.03                                        # the generator names start on one line, above the data
TEXT_FONT <- "Latin Modern Roman"                       # the report's body font, for the generator names
left <- first_year + 0.5
figure <- ggplot(points) +
  geom_vline(xintercept = BREAK, colour = GREY, linewidth = 0.3, linetype = "22") +
  geom_segment(aes(x = x, xend = x, y = small, yend = base), colour = GREY, linewidth = 0.45) +
  geom_point(aes(x, small), colour = SKY, size = 1.7) +
  geom_point(aes(x, base), colour = INK, size = 1.7) +
  geom_text(aes(x, NAMES_AT, label = generator), angle = 90, hjust = 0, vjust = 0.5, size = 7 * PT,
            family = TEXT_FONT, colour = INK) +
  # The x axis is time, so it is drawn as an arrow that stops where the dated generators do.
  annotate("segment", x = left, xend = BREAK - 0.02, y = YLIM[1], yend = YLIM[1], colour = INK, linewidth = 0.5,
           arrow = arrow(length = unit(0.07, "in"), type = "closed")) +
  annotate("point", x = left + 0.03, y = 1.56, colour = INK, size = 1.7) +
  annotate("text", x = left + 0.05, y = 1.56, label = "Base", hjust = 0, size = 6.5 * PT, family = FONT, fontface = "bold", colour = INK) +
  annotate("point", x = left + 0.2, y = 1.56, colour = SKY, size = 1.7) +
  annotate("text", x = left + 0.22, y = 1.56, label = "mean of Atto, Pico and Nano", hjust = 0, size = 6.5 * PT, family = FONT, colour = INK) +
  scale_x_continuous(breaks = c(seq(first_year + 1, floor(last)), mean(points$x[undated])),
                     labels = c(seq(first_year + 1, floor(last)), "no date"),
                     limits = c(left, max(points$x) + 0.06), expand = c(0, 0)) +
  scale_y_continuous(limits = c(YLIM[1], 1.6), breaks = seq(0.5, 1, 0.1), expand = c(0, 0)) +
  coord_cartesian(clip = "off") +
  labs(x = "Generator release date, older to newer", y = "AUROC, clean images") +
  theme_report() + theme(axis.line.x = element_blank(), axis.title.y = element_text(hjust = 0.1))
save_report_fig(figure, "figure6_release_date", height = 2.15)
