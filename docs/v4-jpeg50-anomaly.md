# V4: the JPEG 50 anomaly

Task V4 of the plan, finding R2. In platform order (damage on the full-size original, then the resize to 256) JPEG 50 scores at or above clean in most cells. Damage should not help.

Every number below comes from one command. Its inputs are the Drive folders `cv-proj-results-dec5` and `cv-proj-results-dec7`, with no images and no weights:

```
uv run python scripts/jpeg50_shift.py \
    --platform <dec5>/results/50k <dec5>/results/500k <dec7>/results/base_lr5e5 \
    --input <dec5>/results/input_order <dec7>/results/base_lr5e5_input_order \
    --data <dec5>/manifests/data
```

It writes five files into `outputs/jpeg50-shift/`. Every count and range below is a row of `summary.csv`, and the make-up of the shrink bins is in `bin_sources.csv`. The other three are the tables behind them: `cells.csv`, `shift_by_class.csv` and `shift_by_bin.csv`.

The Drive folders hold two Bases for each training size: Base at learning rate 1e-4 (model `base`) and Base at 5e-5 (`base-lr5e5`). So `cells.csv` has 30 cells per order (5 models, 2 training sizes, 3 test sets), and a ladder is 24 of them: Atto, Pico and Nano with one Base. `summary.csv` has one block of rows per Base.

Terms. A shift is an image's JPEG 50 score minus its clean score, in logits. Positive is toward fake. A cell is one model, one training size and one test set, mean of three seeds. Shrink factor is the short side of the original divided by 256. The ladder is the one decision D5 settled: Atto, Pico and Nano at learning rate 1e-4, Base at 5e-5 (model `base-lr5e5` in the tables). The last section gives the counts with Base at 1e-4.

## What the cells show

1. **The effect is small on practice and larger on the test sets.** In platform order JPEG 50 is at or above clean in 15 of the 24 cells. On practice all eight cells move by less than 0.004. On Eval and OpenFake the change runs from -0.067 to +0.018, and 9 of the 16 cells move by 0.010 or more.
2. **It splits by model size.** JPEG 50 is at or above clean in 10 of the 12 small-model cells on Eval and OpenFake, and in none of the 4 Base cells.
3. **The sign follows how far each class moves.** In platform order the reals move toward real in 14 of the 16 cells (-0.50 to +0.17; the two exceptions are Base on OpenFake). The fakes move by -0.91 to +0.14. In all 16 cells the AUROC change has the sign of the gap between the two shifts (fakes minus reals), and the two are correlated at 0.98. JPEG 50 comes out above clean where the fakes moved toward real less than the reals did, and below clean where they moved more.
4. **From a shrink factor of 1.5 upward, the shift gets smaller as the original was shrunk more.** Eval reals, 500K models: -0.87 at 1.5 to 2, -0.51 at 2 to 3, -0.17 at 3 to 6, -0.01 at 6 and over.
5. **Under a shrink factor of 1.5 the pattern is different.** Eval reals move by -0.35. Eval fakes move toward fake, by +0.70 at 500K and +2.00 at 50K. Those fakes are 3,000 images from three generators (DFGAN, GALIP, Hourglass).
6. **Input order does not show it.** With the damage on the 256 crop, AUROC falls in all 24 cells, by 0.007 to 0.143. The reals move toward fake in every test cell (+1.22 to +2.64).

## Answer

The anomaly belongs to platform order and to the small models. What lifts JPEG 50 above clean there is that the damage left after the resize moves the real images' scores toward real, and moves the fakes' scores less. The two classes end up slightly further apart. In Base the fakes move more than the reals and AUROC falls.

Input order does not have the anomaly, which is consistent with decision D1.

## Not resolved

- Why the damage that survives the resize moves reals toward real. Not tested.
- Why Base's fakes move further than the small models' fakes. Not tested.
- Whether point 4 is an effect of the shrink factor or of the source. The bins are nearly separate sources: 8,000 of the 8,206 Eval reals at 6 and over are RAISE photos, and 6,471 of the 7,335 under 1.5 are LAION.

## With Base at 1e-4

With the ladder's first Base, as in R2: 16 of 24 cells at or above clean, 11 of 16 on Eval and OpenFake, range -0.029 to +0.018, and 10 of the 12 cells of the 50K ladder. In input order AUROC falls in all 24 cells, by 0.010 to 0.111.
