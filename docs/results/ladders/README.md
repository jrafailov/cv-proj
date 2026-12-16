# The two 500K ladders, one results table each

`results.parquet` of the twelve runs of a ladder (Atto, Pico and Nano at learning rate 1e-4, Base at 5e-5, seeds 0 to 2), saved as CSV because the repo does not track parquet files. One row per run, test set and condition: AUROC with its interval, the run's threshold, and `fpr` and `fnr` at that threshold.

| File | From |
| --- | --- |
| `open_images_500k_input.csv` | `experiment_results/results_openimages_500k_input_order` |
| `open_images_500k_platform.csv` | `experiment_results/results_v2_oi` |
| `plain_500k_input.csv` | `experiment_results/results_v2_input` and `results_v2_basefix_input` |
| `plain_500k_platform.csv` | `experiment_results/results_v2_pilot` and `results_v2_basefix` |

The input-order tables had empty `threshold`, `fpr` and `fnr` columns. `scripts/fill_thresholds.py` filled them, on a copy of each folder. A run's threshold comes from its clean practice scores, which are the same in both orders, and the two orders of each ladder do have equal thresholds.

`scripts/make_figures.py` reads these files. The report's Figures 1, 2 and 5:

    uv run python scripts/make_figures.py --rebuilt --out report/figures \
        --results docs/results/ladders/open_images_500k_input.csv \
        --prefix big500koi-atto- big500koi-pico- big500koi-nano- big500koi-base-

`../errors_by_group_open_images.csv` is the table `scripts/make_figure6.py` needs: AUROC, `fpr` and `fnr` per real source and per generator, for the twelve runs of the Open Images ladder in platform order.

    uv run python -m aigi.errors_by_group --scores experiment_results/results_v2_oi/scores.parquet \
        --manifest commfor_eval=data/v2/commfor_eval/manifest_clean.parquet \
        --manifest openfake=data/v2/openfake/manifest_clean.parquet --out docs/results/errors_by_group_open_images.csv
