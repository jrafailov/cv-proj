# AIGI detector scaling

How small can an AI-generated-image detector get before it stops holding up on social-media-damaged images and unseen generators, and how much of the lost robustness does distillation from a larger teacher recover?

CSCI-GA 2271 Computer Vision, NYU, Fall 2026. Johnathan Rafailov, Will Kim, Maryam Ahmed, Pranaav Iyer.

**Draft for the Nov 6 meeting.** Will cut the Oct 1 plan down to five weeks, with Claude's help, so we have something concrete to argue with. Everything below is up for change at the meeting; the agreed version replaces this and the full plan goes in `docs/project-roadmap.md`.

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
| Nov 6–13 | Walking skeleton | One command trains Atto on 1K images and prints AUROC on Eval, clean and JPEG 50 |
| Nov 13–20 | Untaught ladder on 50K, both test sets, four conditions | Figure 1 drawn from `results.parquet` |
| Nov 20–27 | Distillation: Base teaches Atto and Pico | Figure 4, or a written reason it was cut |
| Nov 27–Dec 4 | Error analysis, report draft 1 | Draft shared |
| Dec 4–10 | Slides, cleanup, walkthrough prep | Dry run. Each person explains one script they did not write |
| Dec 10 | Presentation | |
| Dec 22, 11:59 pm ET | Final report, code, Agent Log | |

Agent track, research format: a 4–9 page LaTeX report with roles stated, an Agent Log appendix (`docs/agent-log.md`, kept as we go), and a code walkthrough at the presentation where anyone may be asked about any part.

## Who owns what

| Person | Owns | Reviews |
| --- | --- | --- |
| Will | Training subset, preprocessing, manifest, metadata-only shortcut check, teacher logits, distillation, error analysis, Agent Log | Johnathan |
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
- **`uv.lock`** is the exact result of resolving that list: every package, every version, every checksum, 88 of them including the CUDA libraries under torch. It is what makes `uv sync` give all four of us the same environment. Commit it, never edit it. `uv add` rewrites it for you, and that change goes in the same pull request as the code that needed the package.
- **`src/aigi/`** is the Python package, the code we import. `uv sync` installs it in editable mode, so after it exists you can write `from aigi.metrics import auroc` from any script or notebook, and edits take effect without reinstalling. The `__init__.py` is empty; it only marks the folder as a package.
- **`.gitignore`** keeps `data/`, `checkpoints/`, `.venv/` and every `*.parquet` out of git. Big files never enter the repo.

Folders get created when the first real file needs them. The planned layout: `src/aigi/` for library code, `scripts/` for things you run, `configs/` for one file per experiment, `tests/` for pytest, `notebooks/` for figures only, `docs/` for the plan.

## Rules

- Anything that trains or evaluates is a script. Notebooks only read `results.parquet` or manifests.
- Branch, pull request, one review, merge the same day. Pull requests small enough to review in 10 minutes.
- Every run saves its resolved config, git commit hash and seed next to its checkpoint. A run from uncommitted code doesn't count.
- Data, checkpoints and scores never enter git.
- One 30-minute sync a week. The only agenda item: what is in `results.parquet` now, and what blocks the next row. Post one line in the chat when you open or merge a pull request.
