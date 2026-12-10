# F3 and K3: the reproduction run and the twelve distillation runs

Dec 9, 2026 · Johnathan · every number here is in `docs/results/` as a CSV, one row per run, test set and condition.

These are raw AUROC values and seed means. None of it has been through the statistics of rules 4 to 7 yet (L3 and K4), so nothing here is a claim.

## Where it ran, and why that differs from the plan

The plan has both tasks on the cluster. They ran on my desktop instead, an RTX 4070 Ti SUPER, the same class of card as the desktop RTX 4070 Ti the ladder was trained on. The cluster was not set up and the runs are short, so this was faster and keeps K3 like for like with the ladder. F3 was also meant to prove the cluster setup for K3. It does not do that, and K3 no longer needs it.

- Code: `main` at `1d030f5`, clean tree, for every run. `git_dirty` is false in every `config.yaml`.
- Data: Will's archives from the Drive (`cv-proj-weights-and-crops`, `cv-proj-results-dec8`), each checked against its `SHA256SUMS`. The unpacked manifests are byte-identical to the ones on the Drive.

## F3: Atto seed 0 on the rebuilt 50K set

    uv run python -m aigi.train configs/rebuilt_atto.yaml run_id=f3-v2-atto-s0
    uv run python scripts/score_input_order.py runs/f3-v2-atto-s0 --results-dir results_f3_input
    uv run python scripts/score_v2.py runs/f3-v2-atto-s0 --results-dir results_f3_platform --test-sets commfor_eval openfake

Training took 7.5 minutes and ended at loss 0.0242 (Will's seed 0 ended at 0.0256).

The plan's check is that all 12 cells land inside Will's three-seed range widened by 0.01. The result is 11 of 12 in input order and 8 of 8 scoreable in platform order.

**Not fully met, for two reasons.**

1. In input order, OpenFake JPEG 50 is 0.5381 and the widened range starts at 0.5387. It misses by 0.0006. The run's own 95% interval on that cell is about ±0.011.
2. In platform order the three damaged practice cells could not be scored. The damaged practice crops (`data/v2/commfor_small/images/{jpeg50,downscale,social}`, about 7,500 files) are not on the Drive. Practice clean is the same number in both orders and is inside the range.

Input order, against `cv-proj-results-dec5/results/input_order`:

| Test set | Condition | Will's three seeds | This run | Inside, widened by 0.01 |
| --- | --- | --- | --- | --- |
| commfor_eval | clean | 0.6811 to 0.6935 | 0.6968 | yes |
| commfor_eval | downscale | 0.6489 to 0.6635 | 0.6541 | yes |
| commfor_eval | jpeg50 | 0.6571 to 0.6725 | 0.6671 | yes |
| commfor_eval | social | 0.6595 to 0.6701 | 0.6722 | yes |
| openfake | clean | 0.5906 to 0.6055 | 0.5881 | yes |
| openfake | downscale | 0.5377 to 0.5691 | 0.5356 | yes |
| openfake | jpeg50 | 0.5487 to 0.5619 | 0.5381 | no |
| openfake | social | 0.5471 to 0.5641 | 0.5424 | yes |
| practice | clean | 0.9720 to 0.9731 | 0.9740 | yes |
| practice | downscale | 0.9543 to 0.9587 | 0.9577 | yes |
| practice | jpeg50 | 0.9604 to 0.9651 | 0.9632 | yes |
| practice | social | 0.9561 to 0.9616 | 0.9589 | yes |

Platform order, against `cv-proj-results-dec5/results/50k`:

| Test set | Condition | Will's three seeds | This run | Inside, widened by 0.01 |
| --- | --- | --- | --- | --- |
| commfor_eval | clean | 0.6811 to 0.6935 | 0.6968 | yes |
| commfor_eval | downscale | 0.6711 to 0.6828 | 0.6823 | yes |
| commfor_eval | jpeg50 | 0.6954 to 0.7078 | 0.7118 | yes |
| commfor_eval | social | 0.6751 to 0.6881 | 0.6904 | yes |
| openfake | clean | 0.5906 to 0.6055 | 0.5881 | yes |
| openfake | downscale | 0.5703 to 0.5919 | 0.5657 | yes |
| openfake | jpeg50 | 0.5836 to 0.5978 | 0.5833 | yes |
| openfake | social | 0.5832 to 0.5972 | 0.5810 | yes |

No cell is further than 0.016 from Will's seed 0. The run is not bit-identical to his, which is expected on another card and commit.

## K3: twelve distillation runs

Atto and Pico, taught (α = 0.5, T = 2) and control (α = 0), seeds 0 to 2, on the 500K set with Open Images (`data/v2_500k_oi/manifest_clean.parquet`, the Dec 8 manifest with relative paths). The teacher is `big500koi-base-s0-lr5e5`, as D6 settled. Everything else is `configs/big500k_{atto,pico}.yaml`, which matches the recipe recorded in the `big500koi-*` runs' own `config.yaml`.

    bash scripts/k3_queue.sh > runs/k3_queue.log 2>&1

The script trains each run, scores it in both orders, and skips finished steps when rerun. Run ids are `k3-<model>-<taught|control>-s<seed>`.

- All twelve finished. Training took 457 to 460 seconds for Atto and 706 to 707 for Pico.
- All twelve pass D5. Clean practice AUROC is 0.9931 to 0.9949 against the 0.90 line.
- The teacher's logits cover all 477,502 images of the manifest, and every manifest path resolved to a file.

Each row below is the mean of three seeds. "Difference" is taught minus control, paired by seed.

Input order (the primary order, D1):

| Model | Test set | Condition | Taught | Control | Difference | Per-seed range | Seeds where taught is higher |
| --- | --- | --- | --- | --- | --- | --- | --- |
| atto | commfor_eval | clean | 0.784 | 0.769 | +0.014 | +0.010 to +0.017 | 3 of 3 |
| atto | commfor_eval | downscale | 0.757 | 0.739 | +0.018 | +0.011 to +0.021 | 3 of 3 |
| atto | commfor_eval | jpeg50 | 0.761 | 0.752 | +0.009 | +0.004 to +0.018 | 3 of 3 |
| atto | commfor_eval | social | 0.760 | 0.748 | +0.013 | +0.009 to +0.018 | 3 of 3 |
| atto | openfake | clean | 0.684 | 0.706 | -0.022 | -0.026 to -0.018 | 0 of 3 |
| atto | openfake | downscale | 0.633 | 0.653 | -0.019 | -0.026 to -0.013 | 0 of 3 |
| atto | openfake | jpeg50 | 0.655 | 0.647 | +0.008 | -0.001 to +0.025 | 2 of 3 |
| atto | openfake | social | 0.582 | 0.573 | +0.010 | +0.006 to +0.015 | 3 of 3 |
| pico | commfor_eval | clean | 0.758 | 0.745 | +0.014 | +0.007 to +0.021 | 3 of 3 |
| pico | commfor_eval | downscale | 0.729 | 0.712 | +0.017 | +0.009 to +0.028 | 3 of 3 |
| pico | commfor_eval | jpeg50 | 0.752 | 0.732 | +0.020 | +0.017 to +0.022 | 3 of 3 |
| pico | commfor_eval | social | 0.730 | 0.702 | +0.028 | +0.025 to +0.031 | 3 of 3 |
| pico | openfake | clean | 0.682 | 0.695 | -0.014 | -0.016 to -0.010 | 0 of 3 |
| pico | openfake | downscale | 0.621 | 0.638 | -0.016 | -0.028 to -0.009 | 0 of 3 |
| pico | openfake | jpeg50 | 0.648 | 0.653 | -0.006 | -0.013 to +0.007 | 1 of 3 |
| pico | openfake | social | 0.536 | 0.516 | +0.020 | +0.004 to +0.047 | 3 of 3 |

Platform order (Eval and OpenFake only, for the reason given under F3):

| Model | Test set | Condition | Taught | Control | Difference | Per-seed range | Seeds where taught is higher |
| --- | --- | --- | --- | --- | --- | --- | --- |
| atto | commfor_eval | clean | 0.784 | 0.769 | +0.014 | +0.010 to +0.017 | 3 of 3 |
| atto | commfor_eval | downscale | 0.772 | 0.752 | +0.020 | +0.015 to +0.024 | 3 of 3 |
| atto | commfor_eval | jpeg50 | 0.799 | 0.789 | +0.011 | +0.005 to +0.015 | 3 of 3 |
| atto | commfor_eval | social | 0.777 | 0.765 | +0.012 | +0.008 to +0.016 | 3 of 3 |
| atto | openfake | clean | 0.684 | 0.706 | -0.022 | -0.026 to -0.018 | 0 of 3 |
| atto | openfake | downscale | 0.632 | 0.650 | -0.018 | -0.023 to -0.012 | 0 of 3 |
| atto | openfake | jpeg50 | 0.711 | 0.736 | -0.025 | -0.031 to -0.021 | 0 of 3 |
| atto | openfake | social | 0.688 | 0.717 | -0.029 | -0.033 to -0.025 | 0 of 3 |
| pico | commfor_eval | clean | 0.758 | 0.745 | +0.014 | +0.007 to +0.021 | 3 of 3 |
| pico | commfor_eval | downscale | 0.753 | 0.733 | +0.021 | +0.015 to +0.030 | 3 of 3 |
| pico | commfor_eval | jpeg50 | 0.782 | 0.768 | +0.013 | +0.010 to +0.019 | 3 of 3 |
| pico | commfor_eval | social | 0.753 | 0.744 | +0.009 | +0.004 to +0.016 | 3 of 3 |
| pico | openfake | clean | 0.682 | 0.695 | -0.014 | -0.016 to -0.010 | 0 of 3 |
| pico | openfake | downscale | 0.642 | 0.649 | -0.008 | -0.010 to -0.007 | 0 of 3 |
| pico | openfake | jpeg50 | 0.713 | 0.732 | -0.019 | -0.029 to -0.014 | 0 of 3 |
| pico | openfake | social | 0.678 | 0.703 | -0.025 | -0.030 to -0.021 | 0 of 3 |

What the tables show, before any test:

- On Eval the taught run is higher than its control in every cell and on every seed, in both orders, by 0.009 to 0.028.
- On OpenFake the taught run is lower on clean and downscale on every seed, in both orders. In platform order it is lower in all four conditions on every seed. In input order JPEG 50 is mixed and `social` is higher.
- So the two orders disagree on OpenFake under JPEG 50 and `social`. The next section is a first look at why.

## Why the two orders disagree on OpenFake: a first look

This is a description of mean scores, not a test. Scores are logits, positive is toward fake, and each number is taught minus control, mean of three seeds, from the `scores.parquet` files on the Drive.

| Order | Condition | Atto: fakes | Atto: ImageNet reals | Atto: DOCCI reals | Pico: fakes | Pico: ImageNet reals | Pico: DOCCI reals |
| --- | --- | --- | --- | --- | --- | --- | --- |
| both | clean | +0.37 | +0.49 | +0.43 | +0.27 | +0.28 | +0.42 |
| platform | downscale | +0.46 | +0.66 | +0.43 | +0.37 | +0.33 | +0.42 |
| platform | jpeg50 | +0.24 | +0.45 | +0.42 | +0.19 | +0.28 | +0.47 |
| platform | social | +0.38 | +0.62 | +0.50 | +0.30 | +0.43 | +0.52 |
| input | downscale | +0.35 | +0.47 | +0.43 | +0.18 | +0.18 | +0.32 |
| input | jpeg50 | +0.12 | -0.21 | -0.66 | +0.13 | -0.18 | -0.44 |
| input | social | +0.28 | +0.27 | -0.21 | +0.21 | +0.13 | -0.28 |

- On clean images the taught model scores everything on OpenFake as more fake than its control does, and the real photos move further than the fakes. That is the drop in AUROC.
- In platform order every damaged condition looks like clean. That fits V1, which found the damage is 2 to 6 times weaker in that order because the resize removes most of it.
- In input order under JPEG 50 the sign flips for the reals: the taught model calls damaged real photos fake less than the control does, while the fakes barely move. That is the gain. `social` in input order is JPEG 80 and sits in between.
- It is not one real source. AUROC against the ImageNet reals alone and against the DOCCI reals alone both show the same split between the orders.

So the orders do not contradict each other. The teacher costs accuracy on OpenFake's undamaged and lightly damaged images, and helps where the JPEG damage is strong. Whether either effect clears the seed noise is K4's question.

## What is not done, and where the files are

- No statistics. K4 runs rule 7 once L3 exists.
- The control set has not been put beside the original `big500koi-*` ladder yet, which is K4's measure of what five fixed crops cost.
- Weights for the thirteen runs and every `scores.parquet` are on the team Drive in `cv-proj-results-dec9-k3`, with a readme and checksums.
- These runs were made before the freeze. By the plan they count only if Gate B leaves the training data and the recipe unchanged.
