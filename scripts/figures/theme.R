# Shared look for the report figures, after the CML term report's scripts/report_plots.R:
# ggpubr theme, Okabe-Ito colours, Noto Sans, sized for the printed page.
#
# Every figure script sources this file and is run from the repo root:
#
#   Rscript scripts/figures/figure1.R
#   scripts/figures/all.sh            # every figure
#
# Needs R with ggplot2, ggpubr, ggrepel, patchwork, dplyr, tidyr, ragg and, for the contact sheet,
# png (the `cml-plots` conda env has them all). Reads only files committed under docs/, so it
# needs no GPU and no Drive data.
#
# Each figure is written twice to report/figures/: a PNG at 600 dpi under the name the report
# already uses, and a vector PDF beside it, which \scriptfigure in main.tex prefers when present.

suppressPackageStartupMessages({
  library(ggplot2); library(ggpubr); library(ggrepel); library(patchwork); library(dplyr); library(tidyr)
})

# Building a legend measures text on the current device, and under Rscript the default device is
# pdf(), which knows only R's PostScript fonts. Make the default a ragg device, which reads the
# system fonts as the saved figures do. (It also stops Rscript writing an Rplots.pdf.)
options(device = function(...) ragg::agg_png(tempfile(fileext = ".png"), ...))

# ---- size ------------------------------------------------------------------------------------
OUT <- "report/figures"
BASE <- 8                           # base font size in points at the printed size
WIDTH <- 7                          # inches: the text block at 0.75 in margins on letter paper
COL_WIDTH <- (WIDTH - 0.3) / 2      # one column, with main.tex's 0.3 in gutter
PT <- 1 / ggplot2::.pt              # geom_text sizes are in mm; multiply points by this
FONT <- "Noto Sans"

# ---- colour ----------------------------------------------------------------------------------
INK <- "#191919"; MUTED <- "#5c5c5c"; GRID <- "#e3e3e3"; GREY <- "#8a8f98"
# Okabe-Ito. One colour means one thing within a figure: a condition, or a model (below).
BLUE <- "#0072B2"; AQUA <- "#009E73"; YELLOW <- "#E69F00"; VERMILION <- "#D55E00"
SKY <- "#56B4E9"; PURPLE <- "#CC79A7"

# ---- the study's names -----------------------------------------------------------------------
MODELS <- c(atto = "Atto", pico = "Pico", nano = "Nano", base = "Base")   # smallest to largest
# Model size in GMACs at 224x224, as aigi.cost counts them (the ladder CSVs leave gmacs empty).
GMACS <- c(atto = 0.55173408, pico = 1.37409792, nano = 2.45495872, base = 15.382612992)
TEST_SETS <- c(practice = "Practice split", commfor_eval = "CommunityForensics-Eval", openfake = "OpenFake sample")
TEST_SET_NOTES <- c(practice = "held out from training data", commfor_eval = "21 generators", openfake = "20 generators")
CONDITIONS <- c(clean = "clean", downscale = "downscale", social = "social", jpeg50 = "JPEG 50")
CONDITION_COLOURS <- c(clean = BLUE, downscale = AQUA, social = YELLOW, jpeg50 = VERMILION)
# In a figure that compares the models, a colour is a model. Base is the reference, so it is ink.
MODEL_COLOURS <- c(atto = SKY, pico = PURPLE, nano = AQUA, base = INK)
CONDITION_SHAPES <- c(clean = 16, downscale = 15, social = 18, jpeg50 = 17)
# The diamond draws smaller than the others at the same size.
CONDITION_SIZES <- c(clean = 1.6, downscale = 1.5, social = 2.2, jpeg50 = 1.5)

# ---- theme -----------------------------------------------------------------------------------
theme_report <- function(base = BASE) {
  theme_pubr(base_size = base, base_family = FONT) +
    theme(plot.title = element_text(face = "bold", size = rel(1), hjust = 0, colour = INK,
                                    margin = margin(0, 0, 1, 0)),
          plot.subtitle = element_text(size = rel(0.85), colour = MUTED, hjust = 0, margin = margin(0, 0, 3, 0)),
          plot.title.position = "panel",
          panel.grid.major.y = element_line(colour = GRID, linewidth = 0.3),
          axis.line = element_line(linewidth = 0.3, colour = INK), axis.ticks = element_line(linewidth = 0.3, colour = INK),
          axis.text = element_text(colour = INK, size = rel(0.9)),
          axis.title = element_text(colour = INK, size = rel(0.9)),
          legend.title = element_blank(), legend.position = "top", legend.justification = "left",
          legend.key.size = unit(0.9, "lines"), legend.margin = margin(0, 0, 0, 0),
          legend.text = element_text(size = rel(0.9), colour = INK),
          plot.margin = margin(3, 6, 3, 3))
}

# The legend for the conditions, as its own strip above a figure's panels. `conditions` picks them.
condition_key <- function(bars = FALSE, conditions = names(CONDITIONS)) {
  d <- tibble(x = rep(1:2, length(conditions)), y = 1,
              condition = factor(rep(conditions, each = 2), conditions))
  p <- ggplot(d, aes(x, y, colour = condition, fill = condition)) +
    scale_colour_manual(values = CONDITION_COLOURS, labels = CONDITIONS) +
    scale_fill_manual(values = CONDITION_COLOURS, labels = CONDITIONS) +
    theme_report() + theme(legend.position = "top", legend.justification = "center")
  p <- if (bars) p + geom_col() + guides(colour = "none") + theme(legend.key.size = unit(0.7, "lines")) else
    p + geom_line(linewidth = 0.7) + geom_point(aes(shape = condition, size = condition)) +
      scale_shape_manual(values = CONDITION_SHAPES, labels = CONDITIONS) +
      scale_size_manual(values = CONDITION_SIZES, labels = CONDITIONS)
  legend_strip(p)
}

# The legend for the models, as its own strip above a figure's panels. `models` picks and orders them.
model_key <- function(models = names(MODELS)) {
  d <- tibble(x = seq_along(models), y = 1, model = factor(models, models))
  legend_strip(ggplot(d, aes(x, y, fill = model)) + geom_col() +
    scale_fill_manual(values = MODEL_COLOURS, labels = MODELS) + theme_report() +
    theme(legend.position = "top", legend.justification = "center", legend.key.size = unit(0.7, "lines")))
}

# A plot's legend alone, ready to stack above panels with patchwork. (ggpubr's get_legend opens
# a pdf() device to measure text, which knows only R's PostScript fonts; this uses the default.)
legend_strip <- function(p) {
  g <- ggplotGrob(p)
  wrap_elements(full = g$grobs[[which(grepl("^guide-box", g$layout$name) & !vapply(g$grobs, inherits, TRUE, "zeroGrob"))[1]]])
}

# Drop the y axis of a panel that sits to the right of another with the same scale.
no_y_axis <- function() theme(axis.text.y = element_blank(), axis.ticks.y = element_blank(), axis.line.y = element_blank())

# ---- writing ---------------------------------------------------------------------------------
save_report_fig <- function(plot, name, height, width = WIDTH) {
  dir.create(OUT, recursive = TRUE, showWarnings = FALSE)
  png <- file.path(OUT, paste0(name, ".png"))
  ggsave(png, plot, width = width, height = height, dpi = 600, bg = "white", device = ragg::agg_png)
  pdf <- file.path(OUT, paste0(name, ".pdf"))
  # cairo_pdf finds Noto Sans through fontconfig and embeds it, but grid still asks R's
  # PostScript font list about the name and warns once per string. That warning alone is muffled.
  withCallingHandlers(
    ggsave(pdf, plot, width = width, height = height, bg = "white", device = grDevices::cairo_pdf, family = FONT),
    warning = function(w) if (grepl("PostScript font database", conditionMessage(w))) invokeRestart("muffleWarning"))
  message("wrote ", png, " and ", pdf)
}

# ---- reading ---------------------------------------------------------------------------------
# The headline ladder: 500K with Open Images, input order, untaught runs.
HEADLINE <- "docs/results/ladders/open_images_500k_input.csv"

read_ladder <- function(path = HEADLINE) {
  runs <- read.csv(path, stringsAsFactors = FALSE)
  runs <- runs[!as.logical(runs$taught), ]
  if (anyDuplicated(runs[c("run_id", "test_set", "condition")])) stop(path, " scores a run twice")
  runs
}

# One row per test set, condition and model: mean, lowest and highest over the seeds of `column`.
ladder_means <- function(runs, column = "auroc") {
  out <- runs |> group_by(test_set, condition, model) |>
    summarise(mean = mean(.data[[column]]), low = min(.data[[column]]), high = max(.data[[column]]),
              seeds = n(), .groups = "drop")
  wanted <- expand.grid(test_set = names(TEST_SETS), condition = names(CONDITIONS), model = names(MODELS),
                        stringsAsFactors = FALSE)
  missing <- anti_join(wanted, out, by = c("test_set", "condition", "model"))
  if (nrow(missing)) stop("no run for ", nrow(missing), " cells, the first being ",
                          paste(missing[1, ], collapse = " / "))
  out
}

# Each model's parameter count, read from the ladder's results table, in MODELS' order.
model_params <- function(path = HEADLINE) {
  counts <- distinct(read_ladder(path), model, params)
  if (nrow(counts) != length(MODELS) || !setequal(counts$model, names(MODELS)))
    stop(path, " does not give one parameter count per model")
  setNames(counts$params, counts$model)[names(MODELS)]
}

# "Atto 3.4M": a model's name with its parameter count. `sep` is "\n" under an axis tick.
model_sizes <- function(sep = "\n", models = names(MODELS)) {
  setNames(sprintf("%s%s%.1fM", MODELS, sep, model_params() / 1e6), names(MODELS))[models]
}
