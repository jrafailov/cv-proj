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

## The confirmation sample (task L4)

```
L4: the hypothesis 1 tables on the two OpenFake samples, on the 15 generators they share.
Run Mon Dec 14 2026 from a clean checkout of main at the tag gate-b-freeze (9d8cc50).

The confirmation sample was scored once, Mon Dec 14 16:19 to 16:58, after the freeze was tagged:
24 runs (both 500K ladders), four conditions, both damage orders, 6,959 images.
  platform order: scripts/score_v2.py <run> --data data/openfake_confirmation/data/v2 --test-sets openfake
                  -> experiment_results/results_openfake_confirmation
  input order:    scripts/score_input_order.py <24 runs> --data data/openfake_confirmation/data/v2 --test-sets openfake
                  -> experiment_results/results_openfake_confirmation_input_order
Before that pass, both commands were run for big500koi-atto-s0 on the first sample into a scratch
folder and gave the saved AUROCs exactly.

Tables (python -m aigi.stats, 1,000 resamples, seed 0), one folder per ladder and order:
  l4-confirmation-<ladder>-<order>/   the scores above. --test-sets openfake --manifests data/openfake_confirmation/data/v2
  l4-first-shared-<ladder>-<order>/   the first sample's saved scores (the --scores folders above),
                                   --test-sets openfake --manifests data/v2
                                   --only-generators-in data/openfake_confirmation/data/v2/openfake/manifest_clean.parquet
                                   which leaves out 1,286 fakes of the 5 generators the confirmation sample has none of.
  both with --generators docs/generator_dates.csv and the --runs above.

What the two samples show, side by side:
  - Seed-mean AUROC is higher on the confirmation sample in all 64 cells, by 0.001 to 0.013 (mean 0.007).
    The two intervals overlap in all 64.
  - Clean, input order: Base is ahead of every smaller model, a difference in all 6 comparisons on the
    confirmation sample (5 of 6 on the first, the sixth open). All 12 size comparisons: same outcome in 10.
  - A smaller model's damage drop minus Base's, input order: same sign in 18 of 18, same outcome in 16 of 18.
    Platform order: same sign in 17 of 18, same outcome in 17.
  - Rule 6: same verdict in 23 of 24 cells in input order and 24 of 24 in platform order. The one that moves
    is Base under JPEG 50 on the Open Images ladder, over on the first sample and open on the confirmation sample.
  - Rule 8: no red flag in input order in either sample, and 2 in platform order in each.
```

## Error rates, architecture groups and the two ladders (added Dec 16)

Three more tables from `python -m aigi.stats`, in the four ladder folders:

- `error_rates.csv`: reals called fake and fakes called real at each run's own threshold, the score that 5% of its clean practice reals exceed.
- `by_architecture.csv`: AUROC on the fakes of each architecture group of the Eval manifest, against every real. OpenFake has no architecture labels.
- `ladder_difference.csv`, in the two `open-images-500k-*` folders: the Open Images ladder minus the plain 500K ladder on the same images and the same resamples, for AUROC (with rule 4's outcome) and for both error rates.

```
The commands are the ones above. The two open-images-500k folders add
  input order:     --against-scores experiment_results/results_v2_input experiment_results/results_v2_basefix_input
  platform order:  --against-scores experiment_results/results_v2_pilot experiment_results/results_v2_basefix
  both:            --against-runs '^big500k-(atto|pico|nano)-s\d$|^fix-big500k-base-s\d-lr5e5$' --against-name plain-500k

Rerun this way, the 28 tables written on Dec 14 come out byte for byte the same.
On the platform-order scores, where scripts/fill_thresholds.py had already filled fpr and fnr, the
seed means of error_rates.csv match the filled values within 0.00005.
```

