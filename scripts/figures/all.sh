#!/usr/bin/env bash
# Draw every report figure that has an R script here. Run from the repo root.
# Uses the Rscript on PATH, or the `cml-plots` conda env's if there is none.
set -euo pipefail
RSCRIPT=$(command -v Rscript || echo "$HOME/miniforge3/envs/cml-plots/bin/Rscript")
for script in scripts/figures/*.R; do
  [[ $script == */theme.R ]] && continue
  "$RSCRIPT" "$script"
done
