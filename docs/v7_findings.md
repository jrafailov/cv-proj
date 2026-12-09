# V7 findings: errors by group

Dec 7, 2026 · Maryam · from `aigi.errors_by_group` (#15) run against the Dec 7 Drive drop
(`cv-proj-results-dec7`): `base_lr5e5_input_order` (Base, both ladders, 6 seeds, input-order
damage) and `open_images` (all four sizes, 500K-with-Open-Images ladder, 12 seeds). Manifests
from `cv-proj-results-dec5/manifests/data/`.

These are preliminary. They're raw means of point-estimate AUROC/FPR/FNR, not run through the
paired-bootstrap statistics L3 will build, and the same-family comparison depends on V8's
labels from an unmerged PR (#14). Treat this as a strong early read, not the final numbers.

## 1. Which reals get called fake: not spread evenly

Real-source false-positive rate at the practice threshold, clean condition, mean over all 6
Base seeds (both ladders agree within a few points):

| Real source | Eval FPR | OpenFake FPR |
| --- | --- | --- |
| LAION | ~78–82% | — |
| imagenet | ~47–63% | ~72–85% |
| RAISE | ~16–21% | — |
| COCO | ~5–7% | — |
| FFHQ | ~3–6% | — |
| docci | — | ~36–38% |

R11 ("about half of Eval's reals are called fake") is really just LAION and imagenet. COCO and
FFHQ sit right around the threshold's own 5% target, i.e. working as intended.

**This holds at every model size**, not just Base — checked against the `open_images` ladder's
four sizes:

| Real source | Atto | Pico | Nano | Base |
| --- | --- | --- | --- | --- |
| LAION | 0.687 | 0.633 | 0.669 | 0.691 |
| imagenet (Eval) | 0.323 | 0.265 | 0.280 | 0.283 |
| imagenet (OpenFake) | 0.518 | 0.415 | 0.447 | 0.480 |
| RAISE | 0.081 | 0.067 | 0.080 | 0.088 |
| COCO | 0.063 | 0.078 | 0.078 | 0.053 |
| FFHQ | 0.037 | 0.031 | 0.039 | 0.056 |

Conclusion: this is structural to the data/pipeline, not something that improves with scale.

## 2. Generator-level errors: one red flag

Worst and best generators by AUROC, OpenFake, clean condition, mean over 6 Base seeds:

| Generator | FNR | AUROC |
| --- | --- | --- |
| **flux.2-klein-9b** | 41% missed | **0.478** |
| gpt-image-2 | 31% | 0.532 |
| midjourney-7 | 28% | 0.535 |
| illustrious | 2% | 0.906 |
| lumina-17-2-25 | 3% | 0.895 |

**`flux.2-klein-9b` at 0.478 AUROC is below random guessing.** Rule 8 names this exactly: a
generator below 0.5 AUROC against the shared pool of reals needs an explanation before the
number is used. Raised separately on PR #8.

**Resolved.** Will checked the saved scores directly: not flipped labels, not a build problem.
The pooled number is an artifact of OpenFake's real pool, which is two-thirds small ImageNet
photos (median short side 375) that get called fake regardless of generator — the shrink-factor
shortcut, V3. Split by real source (now in `generator_vs_source_table` /
`build_source_breakdown`, added after his suggestion): `flux.2-klein-9b` scores a normal 0.663
against docci and a poor 0.384 against imagenet. Confirmed independently against the real data,
matching his reported ~0.63-0.71 / ~0.33-0.45 almost exactly. The pooled 0.478 mixes a
generator effect with a real-source effect that have nothing to do with each other — the
per-source breakdown is what the report should cite, not the pooled number.

On Eval, `Hourglass` is worth a second look: 0.552 AUROC (near coin-flip) with 2,000 fakes,
exactly double every other Eval generator's ~1,000. The doubled count alongside near-random
AUROC is suspicious enough to check whether two generators were merged under one name.

## 3. Seen vs. unseen (same-family vs. absent)

No test generator is an exact match for anything in training (Pranaav's V8 finding, #14), so
this uses his proposed same-family vs. absent substitute instead. Mean AUROC/FNR over Base's 6
seeds, clean condition:

| Test set | Status | Mean AUROC | Mean FNR | # generators |
| --- | --- | --- | --- | --- |
| Eval | same-family | 0.850 | 3.5% | 4 |
| Eval | absent | 0.797 | 8.2% | 17 |
| OpenFake | same-family | 0.906 | 2.3% | 1 (`illustrious` only) |
| OpenFake | absent | 0.653 | 19.4% | 19 |

Direction is consistent both places: generators closer to training are easier to catch.
OpenFake's same-family side is a single generator, so weight that comparison less than Eval's.

## 4. Model-size comparison (generator AUROC, mean across all generators, clean)

| Atto | Pico | Nano | Base |
| --- | --- | --- | --- |
| 0.748 | 0.705 | 0.735 | 0.831 |

Base is clearly ahead of the other three. Atto/Pico/Nano aren't cleanly ordered among
themselves (Pico dips slightly) — plausibly seed noise at this single-seed-mean level, needs
L3's bootstrap to say for sure.

One run note: `big500koi-pico-s0` trained with a higher loss than its sibling seeds (per the
Dec 7 README), but its practice AUROC (0.974) clears D5's 0.90 convergence bar, so it's kept in
these means rather than excluded.

## Open questions this leaves for the team

- `Hourglass`'s doubled generator count on Eval is worth a data-integrity check.
- The same-family comparison depends on V8 (#14) getting merged as-is, or revised.
- Not yet run on `base_lr5e5` (platform-order damage) or under damaged conditions beyond clean
  — only clean is written up here; the full table (all 4 conditions) is in
  `results_real/errors_by_group.csv` and `errors_by_group_open_images.csv` locally (not
  committed; real scores never enter git per repo convention).
