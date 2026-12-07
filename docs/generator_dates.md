# Generator release dates (D4) and seen-or-unseen labels (V8)

`generator_dates.csv` gives one row per test-set generator. Figure 6 (L5) draws from it. The V8 columns are filled in once the training and test manifests are on the Drive.

## Columns

| Column | Meaning |
| --- | --- |
| `dataset` | `openfake` for now. Eval rows are added with V8 |
| `generator` | The exact value of the manifest's `generator` column, which is the dataset's `model` |
| `model_family`, `developer` | What the label refers to |
| `release_date` | The first public release, as `YYYY-MM-DD` or `YYYY-MM`. Left blank when no source settles it |
| `date_precision` | `day` or `month` |
| `date_event` | What the date marks: a release, an announcement, an alpha, or a codename reveal |
| `date_status` | `verified`: a primary or two independent sources agree. `family_only`: the date is for the model family because the label does not say which checkpoint was used. `variant_unclear`: the date is for the first variant of a family whose label could be more than one. `conflict`: sources disagree, so the date is left blank. `unverified`: we cannot confirm which model it is, so the date is left blank |
| `source_url`, `second_source_url` | Where the date comes from |
| `v8_training_status` | `pending`, `in_training`, `same_family` or `absent` |
| `v8_training_model_name`, `v8_reason` | The matching training `model_name`, or the reason for `absent` |

Only `verified` and `variant_unclear` rows go on the Figure 6 trend line. All other rows are drawn apart from it, as decision D4 requires.

## Things to know

- **The generator list is provisional.** The 20 names come from the Hugging Face dataset viewer's statistics for `core/test`, and the viewer marks those statistics as partial. They match the "20 generators" in `scripts/make_openfake.py`, but should be checked against `manifest.parquet` when it is on the Drive.
- **Four labels carry dates that are not release dates.** `aurora-20-1-25`, `frames-23-1-25`, `halfmoon-4-4-25` and `lumina-17-2-25` follow the naming of Rapidata's human-preference datasets. The suffix looks like the day Rapidata collected the images, not the day the model was released. Reading the suffix as a release date would put Frames two months late and Halfmoon two weeks late.
- **The dataset has its own `release_date` column.** Once the manifest is up, it should be compared with this file and every disagreement explained here. In the partial statistics, `2026-01-14` appears 609 times, which is close to flux.2-klein-9b's 636 rows. We date klein to 2026-01-15, so the two sources are probably a day apart.
- **Three generators are video models** (`veo-3`, `sora-2`, `wan-video-2.5`). Their frames are scored as still images.
