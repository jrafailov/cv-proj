# V6: train and test overlap

Plan task V6, owned by Pranaav and checked by Maryam. The inputs are the `cv-proj-results-dec5` Drive manifests and the saved scores. Command:

```
uv run python scripts/overlap_check.py --drive <unzipped cv-proj-results-dec5>
```

## Result

**No exact overlap between training and test.** `sha256` of the original file matches 0 test images against the 50K training set and 0 against the Open Images pilot, for both Eval and OpenFake. Eval and OpenFake share no originals either.

**Each test set repeats some of its own originals.** None of these repeats has both labels.

| Test set | Repeat copies | Where |
| --- | --- | --- |
| Eval | 233 of 51,601 | DFGAN 88, Firefly Image 2 44, LAION reals 33, Firefly Image 3 20, 7 other generators 48 |
| OpenFake | 58 of 11,383 | seedream-v5.0 45, veo-3 5, gpt-image-2 3, nano-banana-pro 3, ernie-image 2 |

The training manifests have 3 repeats (50K) and 2 (pilot). Both include the same StyleSANXL pair.

**Removing the repeats barely moves the numbers.** Each test set was rescored keeping only the first copy of each original, for every run (50K, 500K and the input-order scores from V1) and all four conditions.

| | Cells | Largest change in AUROC |
| --- | --- | --- |
| Eval | 192 | 0.0014 |
| OpenFake | 192 | 0.0042 |

Every change is under half a point, so no reported number changes at two decimals. The "before" AUROCs match `results.parquet` exactly in all 384 cells, so the comparison starts from the published numbers. The per-run table is in `auroc_deduplicated.csv`.

## What this does not cover

- **The 500K training set.** Its manifest has no `sha256`, because it drops the original-file columns (plan R7, fixed by F5). The 500K set uses about 90% of CommunityForensics-Small, so it is where overlap is most likely. Once F5 carries `sha256` into it, the same script checks it with one more line in `TRAINING`.
- **The same photo saved differently.** `sha256` only catches byte-identical files. Eval's COCO and FFHQ reals are also training sources, and the same COCO photo re-encoded by a different pipeline would not match. Catching that needs a perceptual hash on the originals or crops, which Will's pass over the originals could add.

## Files

Written to `--out` (default `results_v6/`): `duplicates.csv` (counts per test set, label and source or generator) and `auroc_deduplicated.csv` (before, after and change, per run, test set and condition).
