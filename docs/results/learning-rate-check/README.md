# The learning-rate check

Atto, Pico and Nano trained on the plain 500K set at learning rate 5e-5, seeds 0 to 2, with nothing else changed from the 1e-4 ladder runs (run ids `500k-<model>-lr5e5-s<seed>`). Base is beside them at both rates: `big500k-base-s<seed>` at 1e-4 and `fix-big500k-base-s<seed>-lr5e5` at 5e-5.

`lr_check.csv` has one row per damage order, model, test set and condition: the mean AUROC over the three seeds at each rate, the difference, and in how many seeds the 5e-5 run is the higher one.

    uv run python scripts/lr_check_table.py --out docs/results/learning-rate-check

The script also writes `lr_check_clean.md` and `lr_check_per_seed_clean.csv`, which are not kept here. It reads `experiment_results/results_v2_pilot`, `results_v2_input`, `results_v2_basefix`, `results_v2_basefix_input`, `results_500k_small_models_lr5e5` and `results_500k_small_models_lr5e5_input_order`. The 5e-5 scores of the small models are in the release under `cv-proj-results-dec8/results/`.

`scripts/report_numbers.py` reads `lr_check.csv` for the `LrCheck` macros.
