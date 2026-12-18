#!/usr/bin/env Rscript
# Figure 6: AUROC against generator release date on OpenFake, headline ladder, clean condition.
# Each point is one generator's AUROC, the mean over every model and seed in the errors table.
# One column wide. Replaces the drawing in make_figure6.py; the trend slope and interval the
# caption quotes still come from that script's printout, which this does not repeat.
#
#   Rscript scripts/figures/figure6.R
#
# A generator's date_status in docs/generator_dates.csv decides how it is drawn:
#   verified                 filled, on the timeline
#   family_only              hollow, on the timeline: it has a date, but not a verified one
#   unverified, conflict     hollow, past a break in the timeline, as no usable date exists
# Hollow points are named, since there are few of them and each is an exception.

source("scripts/figures/theme.R")

ERRORS <- "docs/results/errors_by_group_open_images.csv"
DATES <- "docs/generator_dates.csv"

errors <- read.csv(ERRORS, stringsAsFactors = FALSE)
auroc <- errors |> filter(test_set == "openfake", condition == "clean", kind == "generator") |>
  group_by(generator = group) |> summarise(auroc = mean(auroc), .groups = "drop")
dates <- read.csv(DATES, stringsAsFactors = FALSE) |> filter(dataset == "openfake")
unknown <- setdiff(auroc$generator, dates$generator)
if (length(unknown)) stop(DATES, " has no row for ", length(unknown), " generators scored, the first being ", unknown[1])

year <- function(date) { d <- as.Date(date); as.numeric(format(d, "%Y")) + (as.numeric(format(d, "%j")) - 1) / 365.25 }
points <- inner_join(auroc, dates, by = "generator") |>
  mutate(dated = !is.na(release_date) & release_date != "", verified = date_status == "verified",
         x = ifelse(dated, year(release_date), NA_real_))
last <- max(points$x, na.rm = TRUE)
BREAK <- last + 0.1                                   # the dashed line between dated and undated
undated <- which(!points$dated)
points$x[undated] <- BREAK + 0.14 + 0.16 * (seq_along(undated) - 1)
no_date_at <- mean(points$x[undated])

first_year <- floor(min(points$x))
figure <- ggplot(points, aes(x, auroc)) +
  geom_vline(xintercept = BREAK, colour = GREY, linewidth = 0.35, linetype = "22") +
  geom_point(data = filter(points, verified), shape = 21, fill = BLUE, colour = "white", size = 1.9, stroke = 0.3) +
  geom_point(data = filter(points, !verified), shape = 21, fill = "white", colour = BLUE, size = 1.7, stroke = 0.7) +
  geom_text_repel(data = filter(points, !verified), aes(label = generator), size = 6 * PT, colour = INK,
                  family = FONT, min.segment.length = 0.2, segment.size = 0.25, segment.colour = GREY,
                  box.padding = 0.3, nudge_y = 0.03, seed = 1) +
  scale_x_continuous(breaks = c(seq(first_year, floor(last)), no_date_at),
                     labels = c(seq(first_year, floor(last)), "no\ndate"),
                     limits = c(first_year - 0.05, max(points$x) + 0.12), expand = c(0, 0)) +
  scale_y_continuous(limits = c(0.45, 1), breaks = seq(0.5, 1, 0.1), expand = c(0, 0)) +
  labs(x = "Release date", y = "AUROC, clean images") +
  theme_report(base = 7) +
  theme(axis.text.x = element_text(lineheight = 0.9))

save_report_fig(figure, "figure6_release_date", height = 2.5, width = COL_WIDTH)
