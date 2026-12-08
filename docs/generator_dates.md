# Generator release dates (D4) and seen-or-unseen labels (V8)

`generator_dates.csv` has one row per fake generator in the two test sets: 20 from OpenFake and 21 from Eval. Figure 6 (L5) reads its dates. V7 and the novelty drop (rule 5) read its V8 labels.

Everything below was checked against the Drive manifests in `cv-proj-results-dec5/manifests/data/`:

| File | sha256 |
| --- | --- |
| `v2/openfake/manifest_clean.parquet` | `c0d6d3a1…` |
| `v2/commfor_eval/manifest_clean.parquet` | `b1038484…` |
| `v2_500k/manifest_clean.parquet` | `c917de16…` |

## Columns

| Column | Meaning |
| --- | --- |
| `dataset` | `openfake` or `commfor_eval` |
| `generator` | The exact value of the manifest's `generator` column |
| `model_family`, `developer` | What the label refers to |
| `release_date` | The first public release, as `YYYY-MM-DD` or `YYYY-MM`. Left blank when no source settles it |
| `date_precision` | `day` or `month` |
| `date_event` | What the date marks: a release, an announcement, an alpha, or a codename reveal |
| `date_status` | `verified`: a primary source or two independent sources agree. `family_only`: the date is for the model family because the label does not say which checkpoint was used. `conflict`: sources disagree, so the date is left blank. `unverified`: we cannot confirm which model it is, so the date is left blank. `not_in_scope`: an Eval row; D4 dates only OpenFake |
| `source_url`, `second_source_url` | Where the date comes from |
| `v8_training_status` | `in_training`, `same_family` or `absent` |
| `v8_training_model_name` | The training `generator` names the label rests on, separated by `; ` |
| `v8_reason` | Why the label was given |

Only `verified` rows go on the Figure 6 trend line. All other rows are drawn apart from it, as decision D4 requires.

## How V8 was labelled

- **The training set is the 500K manifest:** 4,782 fake generator names, almost all of them Hugging Face diffusers repos, plus 19 named GANs and early diffusion models.
- **`in_training`** means the test generator's own model appears in training.
- **`same_family`** means a base model that the test generator was fine-tuned, distilled or LoRA-adapted from appears in training. The test generator's own weights do not.
- **`absent`** means no model of that name, developer or base appears in training.
- **Method.** A script searched all 4,782 names for each test generator's name, developer and base-model keywords. Every hit was read by hand, and name collisions are noted in `v8_reason` (for example, `Yntec/Aurora` is not xAI's Aurora).
- **Test.** `tests/test_generator_dates.py` checks every `same_family` name against the training manifest when `CV_MANIFESTS` points at the manifests folder.

## Results that affect the plan

- **No test generator is `in_training`, in either test set.** This holds by exact name (no shared `generator` value) and by model. Read strictly, rule 5's novelty drop (seen minus absent) cannot be computed. Under rule 5 it is left blank unless the team agrees to use `same_family` as "seen".
- **Same family:**
  - Eval has 4 of 21: the three LCM-LoRA generators and `kvikontent_midjourney_v6` (an SD 1.5 LoRA).
  - OpenFake has 1 of 20: `illustrious` (an SDXL fine-tune).
  - A same-family versus absent comparison is therefore possible inside Eval (4,000 fakes against 21,918). It is too thin to mean much inside OpenFake (300 fakes).
- **The 50K training set is a subset of the 500K one.** The 500K manifest has no column marking which rows belong to the 50K set. A `same_family` label for the 50K runs needs those base models to be in the 50K rows too. This has not been checked.

## Things to know about the dates

- **Four OpenFake labels carry dates that are not release dates.** `aurora-20-1-25`, `frames-23-1-25`, `halfmoon-4-4-25` and `lumina-17-2-25` follow the naming of Rapidata's human-preference datasets. The suffix looks like the day the images were collected. Reading it as a release date would put Frames two months late.
- **The manifest's own `release_date` column is a per-image date, not a model release date.** It varies within a generator by month, and it is `unknown` for every image from the four labels above and from `ideogram-2.0` and `recraft-v2`. Two generators carry a single exact day: `flux.2-klein-9b` has 287 images dated 2026-01-14, one day before the announcement, and `z-image-turbo` has 166 dated 2025-11-25.
- **`sora-2` needs a look before Figure 6.** 148 of its 300 images are dated before the month Sora 2 launched (earliest 2025-04). Either the column is not an image date for this generator, or some of these images come from the original Sora (released 2024-12).
- **`seedream-v5.0` is the Lite version.** Every image is dated 2026-02 to 2026-04, before Pro came out in July 2026.
- **Three generators are video models** (`veo-3`, `sora-2`, `wan-video-2.5`). Their frames are scored as still images.
