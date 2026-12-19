# V4 check: reproducing and testing the JPEG 50 anomaly

Plan task V4, check (Pranaav). Read Will's answer in `docs/v4-jpeg50-anomaly.md` and try to break it.

Inputs are the Drive folder `cv-proj-results-dec5` only. The Dec 7 folder, which holds Base at learning rate 5e-5, was not available to me, so everything below uses the ladder with Base at 1e-4. That is the ladder of the doc's last section, "With Base at 1e-4".

## 1. Reproduction

```
uv run python scripts/jpeg50_shift.py \
    --platform <dec5>/results/50k <dec5>/results/500k \
    --input <dec5>/results/input_order --data <dec5>/manifests/data
```

Against the doc's own numbers for Base at 1e-4:

| Claim | Doc | This run |
| --- | --- | --- |
| Eval and OpenFake cells at or above clean, platform order | 11 of 16 | 11 of 16 |
| Small-model cells at or above clean | 10 of 12 | 10 of 12 |
| Input order: AUROC falls in every cell | 24 of 24, by 0.010 to 0.111 | 24 of 24, by 0.010 to 0.111 |
| AUROC change has the sign of the class gap | 16 of 16 | 16 of 16 |
| Eval reals, 500K, shrink 1.5 to 2 | -0.87 | -0.87 |

All match. The correlation between AUROC change and the gap is 0.94 here, against 0.98 in the doc. The doc's figure uses Base at 5e-5, which I could not run.

## 2. Is point 4 a shrink-factor effect or a source effect?

The doc leaves this open, because the shrink bins are nearly separate sources. `scripts/v4_check.py` splits Eval's reals by source and shrink bin at once, using the platform-order 500K runs and each image's shift averaged over the ladder:

```
uv run python scripts/v4_check.py --platform <dec5>/results/500k --data <dec5>/manifests/data
```

| Source | Shrink 1.5 to 2 | 2 to 3 | 3 to 6 | 6 and over |
| --- | --- | --- | --- | --- |
| LAION | -0.95 (3,691) | -0.46 (2,911) | -0.23 (1,436) | -0.11 (201) |
| RAISE | | | | -0.01 (8,000) |
| COCO | -0.55 (770) | | | |
| ImageNet | -0.77 (241) | | | |
| FFHQ | | | -0.04 (1,000) | |

Mean shift in logits, number of reals in brackets. Cells with under 100 images are left out.

**Inside LAION alone, the shift shrinks toward zero at every step from 1.5 upward,** over the same range the doc reports for all sources pooled. A linear fit of shift on log2(shrink factor), from 1.5 upward, gives:

| Fit | Slope per doubling of the shrink factor |
| --- | --- |
| All sources pooled | +0.27 (s.e. 0.003) |
| One intercept per source | +0.53 (s.e. 0.011) |
| LAION only | +0.56 (s.e. 0.016) |
| COCO only | +0.32 (s.e. 0.16) |
| ImageNet only | +0.33 (s.e. 0.12) |
| RAISE only | +0.10 (s.e. 0.013) |

Giving each source its own baseline makes the slope larger, not smaller. So the trend in point 4 is not the bins standing in for sources: it holds within the sources that span more than one bin. RAISE is nearly flat because every RAISE photo is shrunk 6 times or more, where the shift has already reached about zero. The 50K runs give the same picture: LAION +0.52, and +0.50 with one intercept per source (`--platform <dec5>/results/50k`).

**Answer to the open item:** point 4 is an effect of the shrink factor. That fits the doc's own account: the more an original is shrunk after the JPEG 50 pass, the less of the compression survives into the 256 crop.

## 3. What I could not break, and what stays open

- **Below a shrink factor of 1.5 the pattern changes inside sources too.** LAION is -0.44 there against -0.95 at 1.5 to 2, and COCO is +0.13 against -0.55. So point 5's break below 1.5 is not only about the three fake generators it names. I have not explained it. One guess I did not test is that these originals are close to 256 already, so the resize changes them very little in either condition.
- **Why the surviving damage moves reals toward real, and why Base's fakes move further.** I did not test either, so both are still open, as the doc says.
- **Base at 5e-5.** Every number here uses Base at 1e-4. The small models, which carry the anomaly, are the same in both ladders.
