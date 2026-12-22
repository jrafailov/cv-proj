# AIGI detector scaling

How small can an AI-generated-image detector get before it stops holding up on damaged images and unseen generators, and how much of the lost robustness does distillation from a larger teacher recover?

CSCI-GA 2271 Computer Vision, NYU, Fall 2026. Johnathan Rafailov, Will Kim, Maryam Ahmed, Pranaav Iyer.

**Status, Dec 22.** The experiments are finished and the pipeline is frozen at the tag `gate-b-freeze`. The report is in `report/`, and everything it uses is on `main`.

## Demo

One image, scored by all four model sizes under each damage condition. From a fresh clone, download `weights_500k.tar` from the [Weights and results](https://github.com/jrafailov/cv-proj/releases/tag/weights-and-results-v1) release into the repository root, then:

```sh
tar -xf weights_500k.tar    # creates runs/
uv run python -m aigi.demo path/to/image.jpg
```

![One image scored by all four models under each damage condition](docs/figures/p4_demo.gif)

## Where to read

| File | What it holds |
| --- | --- |
| `report/` | The final report. `report/README.md` says how to build it and where its numbers come from |
| `docs/plan.md` | The plan from Dec 6 to the end: what the review found, the rules of evidence, every task and gate |
| `docs/project-roadmap.md` | The original design (Oct 1, re-scoped Nov 6). Kept for the record. `docs/plan.md` overrides it where they differ |
| `docs/results/` | The results tables the report is built from. Each folder's README names the command that wrote it |
| `docs/*.md` | One write-up per check: V1, V3, V4, V6, V7, the generator dates (V8), the F3 and K3 runs |

## Hypotheses (fixed before any result)

1. Clean AUROC changes little from Base down to Atto, but AUROC on damaged images and unseen generators falls off much faster as models shrink.
2. Distillation with a clean-image teacher and a damaged-image student closes more of the gap on damaged images than on clean ones.
3. The smallest students gain the most from distillation.

A null result on any of these is still a finding.

## What we ran

| Piece | Final choice |
| --- | --- |
| Models | ConvNeXt V2 Atto, Pico, Nano and Base from `timm`, one output logit, seeds 0 to 2 |
| Learning rate | 1e-4 for Atto, Pico and Nano, 5e-5 for Base |
| Training data | 500K images of CommunityForensics-Small, one pass, rebuilt from the originals so every image has the same last compression. Two versions: the plain set, and one with Open Images photos in place of some of the real images. The Open Images ladder is the main result |
| Test sets | CommunityForensics-Eval and an OpenFake sample, plus a second OpenFake sample scored once after the freeze to confirm the claims (task L4) |
| Damage | Clean, JPEG 50, downscale 0.5 and social upload, each in two orders: applied to the full-size image before the resize (platform order), or to the stored 256 crop (input order) |
| Distillation | Base seed 0 teaches Atto and Pico on five fixed crops. Taught (alpha 0.5) against control (alpha 0), seeds 0 to 2, twelve runs |
| Statistics | Rules 4 to 7 of `docs/plan.md`, by bootstrap over test images (`aigi.stats`, `aigi.distill_stats`) |

What changed from the Nov 6 plan, and why, is in the report's Limitations and Deviations section.

## What we found

The results supported none of the three hypotheses. The numbers below are for damage applied in input order, the report's primary measure.

Hypothesis 1 predicted that clean AUROC would change little from Base down to Atto. On the Open Images ladder (the four sizes trained with Open Images photos), Base had the highest AUROC on clean images on both test sets, and all six of its leads over a smaller model are confirmed differences. A difference is confirmed when the 95% bootstrap interval excludes zero, the mean difference is at least 0.02 AUROC and the sign is the same in each of the three seeds (rule 4 of `docs/plan.md`). The three smaller models did not rank by size.

Hypothesis 1 also predicted that smaller models would lose more AUROC under damage. They did not consistently lose more than Base. JPEG 50 cost Base the most of the four sizes: it lost more AUROC than the smaller model in 12 of 12 comparisons (three smaller models, two test sets, both versions of the training set), 9 of them confirmed. We split the comparisons by damage condition only after seeing the results. On the Open Images ladder Base still had the higher AUROC in 17 of 18 comparisons under damage. The exception is Atto on OpenFake under JPEG 50, where a clean lead of 0.764 to 0.682 became a tie at 0.656.

The third part of hypothesis 1, on unseen generators, could not be tested as planned. The plan was to compare generators the models saw in training with unseen ones, but no test generator is in the training set.

Distillation gave both students small gains on CommunityForensics-Eval, most of them below the 0.02 AUROC we count as meaningful, and lowered Atto's score on clean OpenFake images. It showed no consistent advantage on damaged images (hypothesis 2), and we found no evidence that Atto gained more from it than Pico (hypothesis 3).

Sections V and VII of the report give the details.

## Setup

```sh
git clone https://github.com/jrafailov/cv-proj.git && cd cv-proj
uv sync          # creates .venv/ with Python 3.12 and every package, exact versions from uv.lock
uv run pytest    # the tests need no data
```

[uv](https://docs.astral.sh/uv/) is the package manager. Install it once with `curl -LsSf https://astral.sh/uv/install.sh | sh`. It replaces `pip`, `venv` and `requirements.txt`.

Data, weights and scores are not in git. The model weights of the three ladders (36 runs) and the per-image scores are attached to the [Weights and results](https://github.com/jrafailov/cv-proj/releases/tag/weights-and-results-v1) release, with a `SHA256SUMS` file. Unpack a weights archive in the repository root, where it creates `runs/`. The image crops are not published. They are built from the original datasets by the steps below.

## From data to report

Each script's docstring has its full usage. In order:

1. **Build the data.** `scripts/make_commfor_500k.py`, `scripts/make_commfor_500k_open_images.py`, `scripts/make_commfor_eval.py` and `scripts/make_openfake.py` select the images. `scripts/rebuild_from_originals.py` rebuilds them from the original files. `scripts/verify_build.py` checks that a dataset on disk matches the code that builds it.
2. **Train.** `uv run python -m aigi.train configs/big500k_<size>.yaml run_id=<id> seed=<seed>`. Every run writes its resolved config, commit and seed next to its checkpoint, and resumes if rerun.
3. **Distill.** `scripts/teacher_logits.py` saves the teacher's logits. `scripts/k3_queue.sh` trains and scores the twelve distillation runs and skips finished steps.
4. **Score.** `scripts/score_v2.py` (platform order) and `scripts/score_input_order.py` (input order) write `scores.parquet` and `results.parquet`.
5. **Statistics.** `python -m aigi.stats` and `python -m aigi.distill_stats`. The commands of record are in `docs/results/statistics/README.md`.
6. **Report.** `scripts/report_numbers.py` writes `report/numbers.tex` and `report/tables/`. `scripts/figures/all.sh` draws the figures with the R scripts beside it. Then `cd report && latexmk -pdf main.tex`.

## What the files are

- **`src/aigi/`** is the library: data, models, training, damage, metrics, evaluation, distillation, statistics and cost. `uv sync` installs it in editable mode, so `from aigi.metrics import auroc` works anywhere.
- **`scripts/`** holds everything you run that is not a library module: data builds, scoring, checks and figures.
- **`configs/`** has one YAML per training setup. `big500k_*` are the final runs, `ladder_*` and `rebuilt_*` the earlier 50K runs, and `skeleton.yaml` the 1K walking skeleton.
- **`tests/`** is pytest, on synthetic data.
- **`pyproject.toml`** names the package and its dependencies. Add one with `uv add <package>`, never by hand. **`uv.lock`** pins every version. Commit it, never edit it.
- **`.gitignore`** keeps `data/`, `checkpoints/`, `.venv/` and every `*.parquet` out of git. Results tables kept in the repo are saved as CSV.

## Rules

- Anything that trains or evaluates is a script. Notebooks only read results.
- Branch, pull request, one review, then merge. Pull requests small enough to review in 10 minutes.
- Every run saves its resolved config, git commit hash and seed next to its checkpoint. A run from uncommitted code doesn't count.
- Data, checkpoints and scores never enter git.
- No number is typed into the report by hand. It comes from a script, through `report/numbers.tex`.
