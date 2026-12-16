# V2 findings: the released reference model on our exact test images

Dec 15, 2026 · Maryam · task V2 from issue #12, originally Pranaav's (due Fri Dec 11). Picked
up after it sat untouched: no branch, no PR, no commits since Dec 9. `scripts/harness_check.py`
already existed (Will, Dec 5) and needed only the rebuilt test crops to run, which weren't on
this machine — see the PR for how that was sourced. Run from a clean checkout of `main`,
input order (the primary measure, D1), 1,000-resample bootstrap intervals, seed 0.

## The numbers

| Test set | Condition | AUROC [95% CI] | mAP | Accuracy |
| --- | --- | --- | --- | --- |
| CommunityForensics-Eval | clean | 0.938 [0.936, 0.940] | 0.952 | 0.826 |
| CommunityForensics-Eval | JPEG 50 | 0.889 [0.886, 0.892] | 0.911 | 0.771 |
| CommunityForensics-Eval | downscale | 0.914 [0.912, 0.917] | 0.939 | 0.804 |
| CommunityForensics-Eval | social | 0.927 [0.925, 0.929] | 0.942 | 0.829 |
| OpenFake | clean | 0.793 [0.784, 0.802] | — | — |
| OpenFake | JPEG 50 | 0.758 [0.749, 0.767] | — | — |
| OpenFake | downscale | 0.822 [0.814, 0.830] | — | — |
| OpenFake | social | 0.751 [0.741, 0.760] | — | — |

mAP and accuracy are blank on OpenFake because the paper's two metrics need every generator's
fakes paired with its own reals, which only Eval has (`harness_check.py`'s own `is_paired`
check) — this is expected, not a bug, and the script's docstring says so.

51,601 Eval images and 11,383 OpenFake images, each test image scored once per condition
(input order: damage applied to the stored clean 256 crop, the same path our own runs use).

## Against the paper

The paper (Park and Owens, Table 2, row "Ours", on Eval) reports mAP 0.971 and accuracy 0.861
on clean images. We get 0.952 and 0.826 — a real but modest gap (0.019 mAP, 0.035 accuracy).
`harness_check.py`'s own docstring names one known difference (the authors resize the whole
image to a 256 short side before a center 224 crop; our evaluation code does not resize before
cropping) as a plausible partial explanation, though our test images here are already the
rebuilt 256 crops, not native-resolution originals, so that difference may not fully apply to
this run specifically — worth someone checking the exact preprocessing path if the gap matters
later. Close enough to the paper's numbers that the harness itself is not the explanation for
the gap we see elsewhere between the released model and our own smaller ladder.

## What it shows

- **The harness is sound.** Landing within two to three points of a published, external
  number on a model we did not train is the sanity check V2 exists for: our evaluation code,
  labels, and image handling are not the reason our own models score what they score.
- **Eval is far easier than OpenFake for this model too.** Clean AUROC drops from 0.938 on
  Eval to 0.793 on OpenFake. OpenFake's newer, unseen-to-this-model generators are harder even
  for a strong, well-resourced published detector, not just for our own small ladder — useful
  context for reading our own models' Eval/OpenFake gap.
- **Damage mostly costs a little, except one reversal worth flagging.** On Eval, every damaged
  condition scores below clean, as expected (0.889 to 0.927 against 0.938). On OpenFake,
  downscale (0.822) scores *above* clean (0.793) — damage apparently helping this model on
  this test set, the pattern the plan's rule 8 calls a red flag. Not investigated further here;
  noted for whoever writes this into the report, since the cost-reference section (06,
  Pranaav's) is where this result belongs.
- **Per-generator (Eval only, since OpenFake isn't paired):** Hourglass is the weakest
  generator for this model (AUROC 0.791, accuracy 0.616), consistent with V7's finding that
  Hourglass stood out in our own models' error analysis too. The strongest are a run of
  LCM-LoRA and `kvikontent_midjourney_v6` cells at 0.995 and up.

## Not run here

Platform order (damage on the full-size original, then resize) needs per-condition image sets
for both test sets; only the clean crops were brought onto this machine for this check, since
input order is the primary measure. The downscale/jpeg50/social crops for OpenFake are staged
on the external drive already (`data/v2/openfake/images/{downscale,jpeg50,social}`) if someone
wants to finish the platform-order half; commfor_eval's equivalents were never pulled down.
