# V3, first part: shrink factor from the Drive files alone

Pranaav's reproduction of the first half of V3 (plan, task V3). The only inputs are the `cv-proj-results-dec5` Drive folder (manifests and `results/{50k,500k}`), with no originals or crops. Command:

```
uv run python scripts/shrink_factor_check.py --drive <unzipped cv-proj-results-dec5>
```

Shrink factor is the short side of the original divided by 256. Scores are the clean condition, and "called fake" uses each run's practice threshold from `results.parquet`. Both ladders, 24 runs.

## Verdict against the plan's acceptance line

| Check | Line | Result |
| --- | --- | --- |
| Label from shrink factor alone, 50K training set | under 0.6 AUROC | **Fails: 0.852** [0.840, 0.864] |
| Share called fake across shrink factors, within class | moves under 5 points | **Fails** on both test sets. Passes for practice reals (0 of 24 runs) |

Under the plan, this makes it a finding, and it goes to D3. What each failure means is narrower than the headline numbers, though.

## 1. The label signal is exact image size, not how much the image is shrunk

- Used directly as a score, shrink factor carries almost nothing: AUROC 0.512 on the training set. Medians are the same, 2.00 for reals and 2.00 for fakes.
- A tree on the same single column reaches 0.852. The difference comes from whole numbers. Every fake in the 50K training set has a short side of 256, 512 or 1024, so its shrink factor is a whole number. Only 55% of the reals do. "Fractional shrink, so real" is right for 45% of the reals and never wrong.
- Test sets: whole-number share is 5% for Eval reals and 96% for Eval fakes. In OpenFake it is 26% for reals and 46% for fakes.
- Why this could matter for the CNN: with resize before crop, a 2x or 4x downscale may leave a different resampling texture from a 2.37x one. That is a possible cue. It is not shown to be used (see section 3).

## 2. Most of the score-against-shrink effect on test sets is source, not shrink

Pooled Eval reals go from 73% called fake below 1.5x to 19% at 4.5x and above. The 4.5x-and-above bin is almost all RAISE (8,000 camera photos, all at 12.75x), and RAISE is mostly called real.

Within one source the effect is much smaller:

| Eval reals, LAION only | <1.5 | 1.5-2.5 | 2.5-4.5 | >=4.5 |
| --- | --- | --- | --- | --- |
| n | 6,471 | 5,349 | 2,420 | 470 |
| share called fake, mean over runs | 0.782 | 0.708 | 0.736 | 0.718 |

The median spread per run is 7.5 points (range 2.8 to 19.7). That is still over the 5-point line in 14 of 24 runs, so a residual effect remains: the least-shrunk reals are called fake a little more often. It is a fraction of the pooled 54 points.

OpenFake reals behave the same way. DOCCI photos are large (6x median) and 30% are called fake. ImageNet photos are small (1.5x) and 63% are called fake. Within ImageNet alone, the spread is 3.2 points median, and 2 of 24 runs are over 5.

On the fake side, nearly every generator produces one image size. Inside a generator there is no spread in shrink factor to measure, so for fakes, shrink and generator cannot be separated from scores alone. The intervention in the second half of V3 (Will's 2,000 Eval originals rescored at four shrink factors) is the only way to settle it.

## 3. No consistent sign the models use whole-number shrink

Share called fake, whole-number against fractional, within one class and source:

| Slice | fractional | whole | difference |
| --- | --- | --- | --- |
| practice reals | 0.077 | 0.029 | -4.8 points |
| OpenFake DOCCI reals | 0.343 | 0.297 | -4.6 |
| Eval LAION reals | 0.745 | 0.757 | +1.1 |
| OpenFake fakes | 0.680 | 0.690 | +1.0 |
| Eval fakes paired with RAISE | 0.614 | 0.883 | +26.9, but the fractional ones are one generator (GALIP, 224 px), so this is a generator difference |

If the models had learned "fractional means real", whole-number reals would be called fake more often. In the two clean real slices they are called fake less often. So from scores alone, there's no evidence the models use it.

## Suggested next step for D3

Add one pair to the intervention: the same originals at a whole-number factor and at a nearby fractional one (for example 2.0x and 2.37x). That tests the whole-number cue directly, at little extra cost.

## Files

Written to `--out` (default `results_v3/`): `share_by_bin.csv`, `spread.csv`, `share_by_whole.csv`. The printed tables are in `output.txt` when it is run as above.

## What went wrong on the way (for the Agent Log)

- The first version cut each class into quartiles. Fakes pile up at exactly 2.0x and 4.0x, so quartile edges split those ties in manifest order. That order is by id, and id follows the source file, which follows generator. The quartile differences were partly a generator effect. Fixed bins that keep 2.0 and 4.0 inside one bin replaced them.
- The quartile version also reported 0.85 as "shrink factor predicts the label". Only comparing it with the raw-column AUROC (0.51) showed the signal was whole-number size, not shrink magnitude.
- `real_source` in the Eval manifest is set on fakes as well as reals. It names the real source each generator is paired with. The first within-source table read it as a property of the image.
