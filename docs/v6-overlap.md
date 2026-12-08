# V6: train and test overlap

Plan task V6, owned by Pranaav and checked by Maryam. The inputs are the `cv-proj-results-dec5` Drive manifests and saved scores, plus the two hash files Will put in `cv-proj-results-dec8` for the 500K sets (`originals/commfor_small_originals.parquet`, `open_images_training_set/open_images_sha256.parquet`). Command:

```
uv run python scripts/overlap_check.py --drive <unzipped cv-proj-results-dec5> --hashes <folder with the two dec8 hash files>
```

The hash files are checked first against the hashes the 50K and pilot manifests already carry. They agree on every shared id (50,000 and 50,000).

## Result

**No exact overlap between training and test.** `sha256` of the original file matches 0 test images in Eval or OpenFake against any of the four training sets: 50K, the Open Images pilot, 500K, and 500K with Open Images. Eval and OpenFake share no originals either.

**Each test set repeats some of its own originals.** None of these repeats has both labels.

| Test set | Repeat copies | Where |
| --- | --- | --- |
| Eval | 233 of 51,601 | DFGAN 88, Firefly Image 2 44, LAION reals 33, Firefly Image 3 20, 7 other generators 48 |
| OpenFake | 58 of 11,383 | seedream-v5.0 45, veo-3 5, gpt-image-2 3, nano-banana-pro 3, ernie-image 2 |

In Eval, 12 repeated originals sit under more than one generator name. 11 are LAION reals, which Eval files under each generator they are paired with. V7 scores every generator against one shared pool of reals, so these don't affect it. 1 is a fake filed under two generators, so which generator loses the copy depends on row order. OpenFake has none.

**Repeats inside the training sets.**

| Training set | Repeat copies | Of them, among train rows | Practice rows that repeat a train row |
| --- | --- | --- | --- |
| 50K | 3 | 3 | 0 |
| Pilot | 2 | 2 | 0 |
| 500K | 315 | 310 | 5 |
| 500K with Open Images | 285 | 280 | 5 |

The 5 practice rows are 4 StyleSANXL fakes and 1 LandscapesHQ real. Dropping them changes the 500K runs' practice AUROC by at most 0.0001 (48 cells), so the practice thresholds stand.

**Removing the repeats barely moves the numbers.** Each test set was rescored keeping only the first copy of each original, for every run (50K, 500K and the input-order scores from V1) and all four conditions.

| | Cells | Largest change in AUROC |
| --- | --- | --- |
| Eval | 192 | 0.0014 |
| OpenFake | 192 | 0.0042 |

Every change is under half a point, so no reported number changes at two decimals. The "before" AUROCs match `results.parquet` exactly in all 384 cells, so the comparison starts from the published numbers. The per-run table is in `auroc_deduplicated.csv`.

## What this does not cover

- **The same photo saved differently.** `sha256` only catches byte-identical files. Eval's COCO and FFHQ reals are also training sources, and the same COCO photo re-encoded by a different pipeline would not match. Catching that needs a perceptual hash on the originals or crops, which Will's pass over the originals could add.

## Files

Will's independent run of the 500K join gives the same results: no train-test overlap, 310 repeats among train rows, and 5 practice rows.

Written to `--out` (default `results_v6/`): `duplicates.csv` (counts per test set, label and source or generator) and `auroc_deduplicated.csv` (before, after and change, per run, test set and condition).
