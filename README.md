# AIGI detector scaling

How small can an AI-generated-image detector get before it stops holding up on social-media-damaged images and unseen generators, and how much of the lost robustness does distillation from a larger teacher recover?

CSCI-GA 2271 Computer Vision, NYU, Fall 2026. Johnathan Rafailov, Will Kim, Maryam Ahmed, Pranaav Iyer.

**Draft for the Nov 6 meeting.** The agreed version replaces this. The full plan is in `docs/project-roadmap.md`.

## Hypotheses (fixed before any result)

1. Clean AUROC changes little from Base down to Atto, but AUROC on damaged images and unseen generators falls off much faster as models shrink.
2. Distillation with a clean-image teacher and a damaged-image student closes more of the gap on damaged images than on clean ones.
3. The smallest students gain the most from distillation.

A null result on any of these is still a finding.

## Scope (Nov 6)

| Piece | Choice |
| --- | --- |
| Ladder | ConvNeXt V2 Atto, Pico, Nano, Base from `timm`, identical training |
| Training data | 50K-image subset of CommunityForensics-Small, streamed, 256 crops re-encoded as JPEG 95 |
| Test sets | CommunityForensics-Eval (familiar generators), OpenFake subsample (newest generators) |
| Conditions | clean, JPEG 50, downscale 0.5, social upload |
| Teacher | Base from the ladder; students Atto and Pico |
| Deliverable | Figure 1: AUROC against model size, one line per condition, on both test sets |

## Weekly targets

| Week | Target | Exit check |
| --- | --- | --- |
| Nov 6–13 | Walking skeleton, Maryam and Will, due Fri Nov 13 | One command trains Atto on Will's 1K-image subset and prints AUROC on the practice split and Eval, clean and JPEG 50 |
| Nov 13–20 | Untaught ladder on 50K, both test sets, four conditions | Figure 1 drawn from `results.parquet` |
| Nov 20–27 | Distillation: Base teaches Atto and Pico | Figure 4, or a written reason it was cut |
| Nov 27–Dec 4 | Error analysis, report draft 1 | Draft shared |
| Dec 4–10 | Slides, cleanup, walkthrough prep | Dry run. Each person explains one script they did not write |
| Dec 10 | Presentation | |
| Dec 22, 11:59 pm ET | Final report and code | |

## First milestone: model and data run together by Fri Nov 13

Maryam and Will own the walking skeleton. Done means one command takes Will's data through an Atto model and Maryam's evaluation and prints AUROC.

| Piece | Owner | Hand-off |
| --- | --- | --- |
| 1K-image subset (500 real, 500 fake), 256 crops at JPEG 95, practice split | Will | `data/` plus a manifest parquet with at least `id`, `split`, `label`, `path` |
| Atto, 1 epoch | `train.py` (Johnathan) | Checkpoint plus resolved config, commit hash and seed |
| `degrade.py` (clean, JPEG 50), `metrics.py` (AUROC), `evaluate.py` | Maryam | Prints AUROC per condition and appends rows to `results.parquet` |

Agree on the manifest columns early in the week so the data and evaluation code can be built in parallel. Eval depends on Pranaav's download. If it is not ready by Friday, the skeleton still passes on the practice split, and Eval follows.

Agent track, research format: a 4–9 page LaTeX report with roles stated, and a code walkthrough at the presentation where anyone may be asked about any part.

## Who owns what

| Person | Owns | Reviews |
| --- | --- | --- |
| Will | Training subset, preprocessing, manifest, metadata-only shortcut check, teacher logits, distillation, error analysis | Johnathan |
| Johnathan | Repo, environment, `train.py`, timing run, untaught ladder runs | Maryam |
| Pranaav | Test-set downloads and manifests, harness check against the released `OwensLab/commfor-model-224`, `cost.py`, release-date plot | Will |
| Maryam | `degrade.py`, `metrics.py`, `evaluate.py`, figure notebooks, demo | Pranaav |

## Setup

```sh
git clone git@github.com:jrafailov/cv-proj.git && cd cv-proj
uv sync          # creates .venv/ with Python 3.12 and every package, exact versions from uv.lock
uv run python    # runs anything inside that environment; or `source .venv/bin/activate` once
```

[uv](https://docs.astral.sh/uv/) is the package manager. Install it once with `curl -LsSf https://astral.sh/uv/install.sh | sh`. It replaces `pip`, `venv` and `requirements.txt`.

## What the files are

- **`pyproject.toml`** is the one config file. It names the package (`aigi`), the Python version, and the packages we depend on, loosely ("timm, at least 1.0.31"). To add a dependency run `uv add <package>`; never edit the dependency list by hand.
- **`uv.lock`** is the exact result of resolving that list: every package, every version, every checksum, 88 of them including the CUDA libraries under torch. `uv sync` reads it, so everyone gets the same environment. Commit it, never edit it. `uv add` rewrites it, and that change goes in the same pull request as the code that needed the package.
- **`src/aigi/`** is the Python package, the code we import. `uv sync` installs it in editable mode, so `from aigi.metrics import auroc` works from any script or notebook, and edits take effect without reinstalling. The `__init__.py` is empty; it only marks the folder as a package.
- **`.gitignore`** keeps `data/`, `checkpoints/`, `.venv/` and every `*.parquet` out of git.

Planned layout: `src/aigi/` for library code, `scripts/` for things you run, `configs/` for one file per experiment, `tests/` for pytest, `notebooks/` for figures only, `docs/` for the plan.

## Rules

- Anything that trains or evaluates is a script. Notebooks only read `results.parquet` or manifests.
- Branch, pull request, one review, merge the same day. Pull requests small enough to review in 10 minutes.
- Every run saves its resolved config, git commit hash and seed next to its checkpoint. A run from uncommitted code doesn't count.
- Data, checkpoints and scores never enter git.
- One 30-minute sync a week. The only agenda item: what is in `results.parquet` now, and what blocks the next row. Post one line in the chat when you open or merge a pull request.
