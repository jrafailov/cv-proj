# The statistics of rules 4 to 7 on the final scores

The tables that `python -m aigi.stats` and `python -m aigi.distill_stats` wrote. `scripts/report_numbers.py` reads them and writes `report/numbers.tex` and `report/tables/`.

```
Run Mon Dec 14 2026 from a clean checkout of main
at db66366 (pull requests 42 and 43). 1,000 resamples, seed 0.

Rules 4 to 6 (python -m aigi.stats), one folder per ladder and damage order, seven tables each:
  open-images-500k-input      --scores experiment_results/results_openimages_500k_input_order
  open-images-500k-platform   --scores experiment_results/results_v2_oi
      both with --runs '^big500koi-(atto|pico|nano)-s\d$|^big500koi-base-s\d-lr5e5$'
  plain-500k-input            --scores experiment_results/results_v2_input experiment_results/results_v2_basefix_input
  plain-500k-platform         --scores experiment_results/results_v2_pilot experiment_results/results_v2_basefix
      both with --runs '^big500k-(atto|pico|nano)-s\d$|^fix-big500k-base-s\d-lr5e5$'
  all four with --name <ladder> --manifests data/v2 --generators docs/generator_dates.csv
Each is 12 runs: Atto, Pico and Nano at learning rate 1e-4 and Base at 5e-5, seeds 0 to 2.
results_v2_pilot and results_v2_input give the same AUROCs as the Drive's cv-proj-results-dec5/results/500k
and input_order (144 and 288 rows, largest difference 0).

Rule 7 (python -m aigi.distill_stats), five tables each, teacher big500koi-base-s0-lr5e5:
  distillation-record-input      --scores data/cv-proj-results-dec9-k3/results/k3_input_order experiment_results/results_openimages_500k_input_order
  distillation-record-platform   --scores data/cv-proj-results-dec9-k3/results/k3_platform_order experiment_results/results_v2_oi
      Johnathan's twelve runs, the runs of record. --test-sets commfor_eval openfake
      --runs '^k3-(atto|pico)-|^big500koi-(atto|pico)-s\d$|^big500koi-base-s0-lr5e5$'
      His score files are from the Drive folder cv-proj-results-dec9-k3, unpacked without the weights into
      data/cv-proj-results-dec9-k3 and checked against its SHA256SUMS.
  distillation-input             --scores experiment_results/results_distillation_input_order experiment_results/results_openimages_500k_input_order
  distillation-platform          --scores experiment_results/results_distillation experiment_results/results_v2_oi
      The repeat of the same twelve runs on Will's desktop (Dec 9). --runs '^big500koi-(atto|pico)-|^big500koi-base-s0-lr5e5$'

The two sets of twelve runs share the code, the seeds and the data and differ in the machine. In input
order, on Eval and OpenFake, the gain has the same sign in 14 of 16 cells and the same rule 4 outcome in
10 of 16. All six cells where the outcome differs are Pico cells. The gain differs between the two sets
by up to 0.028 (median 0.004). The bootstrap resamples test images, so it does not measure this.

Not included: the 50K ladder, and the confirmation sample, which has not been scored.
```
