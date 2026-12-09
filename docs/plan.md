# Plan from Dec 6 to the final report

Dec 6, 2026 · Johnathan · written after merging pull requests #5, #6 and #7, revised the same day after review

**Draft for the Dec 7 sync.** Nothing here is settled until the four of us have gone through it. The agreed version replaces this.

This plan picks up where `docs/project-roadmap.md` stops. The roadmap still holds the design. This file holds what is left, who does it, what each task waits on, and the checks a result has to pass before we say it out loud. The presentation is Thursday Dec 10. The report is due Tuesday Dec 22 at 11:59 pm ET. We aim to submit on Thursday Dec 17, five days early. "How the schedule was shortened" below says what makes that possible.

Short on time? Read "Who is doing what" for your tasks and dates, then "Where we stand". The rest is the reasoning behind them.

## Words this plan uses

| Term | Meaning |
| --- | --- |
| Rebuilt data, or v2 | The three datasets as rebuilt on Dec 5. Every image gets one JPEG quality 75 history and is resized to 256 before the crop. Run ids start with `v2-` |
| First version | The data and runs from before the rebuild. Run ids start with `ladder-` |
| 500K ladder | The four models trained for one pass over 475,000 images. Run ids start with `big500k-` |
| Headline ladder | Whichever ladder the report's Figure 1 is drawn from. Decision D2 picks it |
| Practice split | The 5% of the training subset held out from training. Same sources as the training images |
| Platform order | Damage applied to the full-size image, before the resize to 256. What the rebuilt data stores today |
| Input order | Damage applied to the 256 image, after the resize. What training does |
| Shrink factor | The short side of the original divided by 256 |
| Control | A student trained through the distillation code with the teacher switched off (α = 0) |
| Confirmation sample | A second draw from OpenFake that nobody scores until the pipeline is frozen |
| Gate | A date with a list of checks. Work after it builds on what it confirmed |
| Freeze | Gate B. After it the preprocessing, the conditions and the recipe do not change |

## The question, and what a robust answer needs

How small can an AI-image detector get before it stops holding up on damaged images and unseen generators, and how much of the lost robustness does distillation recover?

An answer holds only if four things are true, in this order. Each later one is meaningless without the earlier ones.

1. **The detectors learn the task and not a shortcut.** We already caught one shortcut. We have not shown there are no others.
2. **The tests measure what we say they measure.** Damage has to actually damage. Unseen generators have to be unseen. Test images must not be in the training set.
3. **Differences between model sizes are larger than noise.** That means seeds, paired bootstrap intervals, and rules written before the final numbers exist.
4. **Someone other than the author can regenerate every number from `main`.**

Right now we are partway through the first. The tasks below are ordered to close them one at a time.

## Where we stand

All three of Will's pull requests are on `main`. The code was read end to end and the pure functions were exercised on synthetic data. The numbers below are means of three seeds on the rebuilt 50K data, read from Figure 2 in the Drive folder `cv-proj-results-dec5`. They match the summary in Will's Dec 5 email.

| Model | Practice clean | downscale | social | JPEG 50 | Eval clean | downscale | social | JPEG 50 | OpenFake clean | downscale | social | JPEG 50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Atto | 0.973 | 0.961 | 0.971 | 0.976 | 0.688 | 0.676 | 0.682 | 0.703 | 0.596 | 0.579 | 0.588 | 0.592 |
| Pico | 0.970 | 0.953 | 0.968 | 0.973 | 0.685 | 0.671 | 0.677 | 0.699 | 0.603 | 0.593 | 0.592 | 0.608 |
| Nano | 0.969 | 0.945 | 0.966 | 0.971 | 0.670 | 0.662 | 0.661 | 0.688 | 0.596 | 0.590 | 0.581 | 0.609 |
| Base | 0.985 | 0.967 | 0.983 | 0.985 | 0.717 | 0.706 | 0.705 | 0.724 | 0.583 | 0.573 | 0.561 | 0.573 |

Other numbers we are working from, with where they come from.

| Result | Value | Source | Second check |
| --- | --- | --- | --- |
| First-version ladder, Eval clean, Atto to Base | 0.79, 0.79, 0.80, 0.86 | Will's email | Not yet |
| 500K one-pass ladder, Eval clean, one seed | 0.74, 0.72, 0.72, 0.81 | Will's email, not on Drive yet | Not yet |
| 500K one-pass ladder, OpenFake clean, one seed | 0.68, 0.68, 0.69, 0.69 | Will's email, not on Drive yet | Not yet |
| Released model on Eval, authors' preprocessing | 0.965 against the paper's 0.971 (per-generator mAP) | PR #7 | Not yet |
| Released model on Eval, our first native crops | 0.912 | PR #7 | Not yet |
| Metadata-only classifier | 0.998 on originals, 0.609 on first crops, 0.562 on rebuilt crops | PR #5 thread | Not yet |
| Reals called fake on Eval at the practice threshold | About half | Will's email | Not yet |

What the table shows. On the rebuilt 50K data the four sizes sit close together (Eval spans 0.670 to 0.717, OpenFake 0.583 to 0.603) and the damage drops are small (the largest is 0.024). That is worth presenting as an observation under the current preprocessing. It is not yet a test of hypothesis 1, and it is too early to call it a null, because the damage order is undecided and none of these differences has a paired interval. The 50K results stay provisional until Gate C.

## What the review found

Each finding names the task that settles it. None of these blocked the merge, and several come straight from the limits Will listed himself in #7. They are about what we can claim so far. They are not about the quality of the work, which is what caught the shortcut in the first place.

**R1. The damage conditions do almost nothing, and unevenly.** The rebuilt data damages the full-size image and then shrinks it to 256. A 4000 px photo loses nearly all of its damage in the shrink and a 512 px fake keeps most of it. So the strength of each condition depends on image size, and image size differs by label and by dataset. Training damages the stored 256 crop, so the test path and the training path also disagree. Settled by V1 and decision D1.

**R2. JPEG 50 scores at or above clean in 10 of 12 cells, including all four models on Eval.** Damage should not help. One reading is that a strong recompression wipes out a compression cue that is still present in the clean images, which would mean the shortcut is reduced and not gone. That is a guess until tested, and the test is allowed to end with the cause unresolved. Addressed by V4.

**R3. The rebuild changed three things at once.** It gave every image one compression history, moved the resize before the crop, and moved the damage to full size. The 0.10 drop on Eval cannot be assigned to the shortcut alone. The resize also reverses a decision the roadmap pinned ("never resized"). The harness check supports resizing for the released model, which was trained with resizing. It says nothing about models trained on native crops. Settled by V5, or by softening the sentence in the report.

**R4. The 50K models may be too weak for a size comparison to mean anything.** They score 0.97 on the practice split and 0.69 on Eval. The released model reached 0.965 on Eval's originals, though that figure is mAP and ours is AUROC, which is the gap V2 closes. If every size is starved of data, a flat ladder says nothing about size. The one-seed 500K runs point this way, since Base pulls ahead on Eval (0.81 against 0.72 to 0.74) once there is more data. Settled by V2, L1 and decision D2.

**R5. Shrink factor is an untested shortcut.** How much an image is shrunk differs between reals and fakes, in opposite directions for the training set and OpenFake. Will flagged this in #7. Settled by V3.

**R6. The test sets have steered design three times.** The leak was found on the test sets, the resize was chosen from an Eval score, and the 500K ladder is favored because of test numbers. The roadmap says no design choice may look at a test set. We cannot undo this. We can freeze the pipeline and confirm the final claims on images nobody has scored. Settled by the freeze at Gate B and by L4.

**R7. Train and test overlap has never been checked.** Eval's reals include COCO and FFHQ, which are also training sources. The roadmap called overlap small at 50K. The 500K set uses about 90% of the dataset, so that no longer holds. The 500K manifest also drops `sha256` and the other columns that describe the original, so neither the overlap check nor the metadata classifier can run on it. Settled by V6 and F5.

**R8. One run did not converge.** Will's email says Base seed 0 on 50K failed and is being rerun, yet the Drive folder already reports three Base seeds. We need to know which runs are in the means, and we need a rule for dropping a run that is written before anyone looks at that run's test scores. Settled by F6 and decision D5.

**R9. Provenance has gaps.** The data was built by scripts that were not yet committed. `train.py` ignores untracked files when it decides a tree is dirty, so those runs still look clean. Nothing ties a dataset on disk to the commit that built it. Every checkpoint and every original lives on one machine. Settled by F1 and F4.

**R10. Distillation has no fair comparison yet.** Taught students draw from five fixed crops. The untaught ladder used random crops and flips. A gain measured against the existing ladder would mix the teacher's effect with the change in augmentation. The roadmap also leaves "gap closed" blank when the teacher leads by less than 0.02, which is the case on 50K. Settled by K1 to K4.

**R11. Half of Eval's reals are called fake.** The threshold is set on practice reals. Eval's reals include LAION, RAISE and ImageNet, which the models never saw. This may be the most important result we have, and it needs a breakdown by source before we describe it. Settled by V7.

**R12. The twelve new scripts have no tests.** Three helpers are copy-pasted across scripts. `score_v2.py` writes `taught: False` for every run. `make_figures.py` cannot draw the 500K runs. `jpeg_history_test.py` and `harness_check.py` are hard-wired to the first-version data. Settled by F5.

**R13. The gap between Eval and OpenFake is not a generator effect on its own.** Moving from Eval to OpenFake changes the generators and the real-image sources together. Eval's reals come from LAION, RAISE, COCO, ImageNet and FFHQ. OpenFake's come from ImageNet and DOCCI. With half of Eval's reals already crossing the threshold (R11), the reals may explain as much of the gap as the fakes do. To say anything about unseen generators we have to compare seen and unseen generators inside one test set, against the same reals. Settled by V7 and V8.

## Rules of evidence

These are fixed now, before the final numbers. The thresholds are the ones the roadmap already set (0.02, 0.01, 0.10, 0.6), so nothing here was tuned to a result.

1. **Design choices use the practice split or a stated principle.** Test sets are for reporting. Where we have already looked, we say so in the report.
2. **The pipeline freezes at Gate B.** Preprocessing, conditions and the training recipe get written into the roadmap and tagged in git. Any later change is reported as a deviation.
3. **Every seed is reported.** A run is replaced only under the convergence rule in D5, and the replaced run still appears in an appendix table.
4. **A comparison has three possible outcomes.** The paired bootstrap resamples test images 1,000 times, uses the same resample for every model and condition being compared, and works on seed-mean AUROC.
   - *A difference.* The 95% interval excludes zero, the mean difference is at least 0.02 AUROC, and the sign is the same in each of the three seeds.
   - *No meaningful difference.* The whole interval lies inside ±0.02.
   - *Open.* Anything else. A wide interval that crosses zero leaves the question open. It is not a null, and we say so.
5. **Hypothesis 1 is tested on all four sizes.** Every table and figure shows Atto, Pico, Nano and Base for each test set and condition, since Pico or Nano may be where robustness first slips. Three quantities carry the test.
   - *Clean size effect.* Each smaller model's clean AUROC against Base's. "Changes little" is supported only when rule 4 returns no meaningful difference.
   - *Damage drop.* A model's clean AUROC minus its AUROC under a condition, on the same images. The hypothesis is about the difference between two models' damage drops, so that difference is bootstrapped directly, with each image paired across both sizes and both conditions.
   - *Novelty drop.* Inside one test set, a model's AUROC on generators seen in training minus its AUROC on generators absent from training. Each generator's fakes are scored against the same pool of reals, which is every real in that test set. V8 says which generators are which. If neither test set holds both kinds, this quantity is left blank.

   Eval minus OpenFake is reported as a cross-dataset drop. The reals change along with the generators, so it is never called a generator effect.
6. **The answer to "how small" is a named model.** For each test set and damaged condition we name the smallest tested model whose damage drop stays inside the roadmap's 0.10 limit, meaning the upper end of its paired interval is under 0.10. A model fails when the lower end is over 0.10. In between is open. If Atto stays inside, the answer is "at least as small as Atto, the smallest we tested".
7. **Hypotheses 2 and 3 are tested on the gain.** Gain is taught minus control, same seeds, same code path. Hypothesis 2 predicts a larger gain on damaged conditions than on clean. Hypothesis 3 predicts a larger gain for Atto than for Pico. Both are judged by rule 4. "Gap closed" is reported only where the teacher leads the control by 0.02 or more.
8. **Red flags stop the presses.** A damaged condition scoring above clean with a paired interval that excludes zero. A metadata-only classifier above 0.6. A generator below 0.5 AUROC against the shared pool of reals. A reported number that cannot be regenerated from `scores.parquet`. Any of these gets an explanation before the number is used, or is reported as unexplained.
9. **Every number in the slides and the report comes from a script.** It reads `results.parquet` or `scores.parquet` and runs from a commit on `main` with a clean tree. No hand-typed numbers.
10. **Checks are done by someone other than the author.** That covers analyses as well as pull requests. "Who is doing what" below says who checks whom.
11. **A null result is a result.** It is declared by the second outcome of rule 4, never by a difference that merely looks small. We planned for it on Nov 6 and we report it plainly.

## Decisions for the Monday sync (Dec 7)

Each has a recommendation so the call can be short. The four of us make each call at the sync. If we cannot agree, the option that claims less wins. A recommendation stands if nobody objects by the end of Monday, so no task waits on a meeting.

| ID | Decision | Recommendation | Needs first |
| --- | --- | --- | --- |
| D1 | Which damage order is primary | Damage the 256 input (resize, then damage, then crop) as the primary measure for hypothesis 1, because every image then gets the same severity and it matches training. Keep full-size damage as a second row, labelled platform order. The 1080 px cap of `social` only exists in platform order | V1. V2 confirms it later in the week |
| D2 | Which ladder is the headline | 500K one pass, with 50K kept as the data-starved comparison. The rationale is the matched training budget, the same number of steps over ten times as many distinct images. We saw the one-seed 500K test scores before making this choice, and the report says so in those words (R6). Only if all three seeds converge and practice AUROC is no worse | L1, F6 |
| D3 | Keep resize before crop | Yes, frozen, recorded as a deviation from the roadmap with the reason | V3, V4 |
| D4 | Figure 6 release dates | One CSV in the repo with a date and a source link per generator. A generator with no verifiable date is drawn apart from the trend line, never guessed | None |
| D5 | Convergence rule | A run is replaced when its clean practice AUROC is under 0.90. It is rerun once with the same seed and both runs are listed | F6 |
| D6 | Which run is the teacher | Base seed 0 from the headline ladder, chosen now. If it fails D5, the Base seed with the best mean practice AUROC over the damaged conditions | L1 |

## Tasks

The first name in the owner column owns the task. Anyone else named there runs or checks one part of it. "Needs" lists what must exist first. "Done when" is the acceptance check, and the reviewer signs it off.

### Foundation: make the work checkable

| ID | Task | Owner | Needs | Done when |
| --- | --- | --- | --- | --- |
| F1 | In two steps. Today, every manifest and `index.parquet` on the Drive. They are a few megabytes and they unblock V6, V7, V8 and Pranaav's half of V3. By Monday night, on cluster scratch, the weights and `config.yaml` of every v2 and 500K run, the rebuilt test crops for all four conditions, and the 500K crops | Will | Nothing | A teammate scores one run from a fresh clone and gets that run's `results.parquet` rows to three decimals |
| F2 | Recompute all 144 rows of `results.parquet` from `scores.parquet` with `aigi.metrics`, and check every row's `git_commit` is on `main` | Johnathan | Nothing | Zero rows differ by more than 1e-6, or the differences are listed and explained |
| F3 | By Dec 8, retrain Atto seed 0 on the rebuilt 50K data on the cluster from `main` and score it | Johnathan | F1 | All 12 cells land inside Will's seed range widened by 0.01. This also proves the cluster setup for K3 |
| F4 | Write a `BUILD.json` beside each dataset (script, commit, arguments, row counts, checksum of the manifest). Rebuild 200 random images per dataset from `main` and compare bytes with the stored files | Johnathan writes it as one command, Will runs it | Nothing | The files are byte-identical, or each difference is explained |
| F5 | Tests for the pure functions in the scripts. Shared helpers moved into `src/aigi/`. `taught` read from the run's config. A `--prefix` option in `make_figures.py`. Data paths as options in `jpeg_history_test.py` and `harness_check.py`. Original-file columns carried into the 500K manifest. `safetensors` declared | Johnathan, reviewed by Will since most of it is his code | Nothing | `pytest` passes on a machine with no data, and the 500K figures draw from one command |
| F6 | One table for every v2 and 500K run with final training loss, clean practice AUROC, wall-clock time, commit, and whether it resumed. Say which runs are in the Drive means | Will | Nothing | The Base seed 0 question in R8 has a written answer |

### Validity: is each number measuring what we think

| ID | Task | Owner | Needs | Done when |
| --- | --- | --- | --- | --- |
| V1 | Score every run with damage applied to the stored 256 crop. This is `aigi.evaluate` on the rebuilt clean manifests with the four conditions, no new code and no originals. It must write to its own `results_dir` (say `results_v2_input/`). The evaluator replaces rows that share a run, test set and condition, so writing into the platform-order folder would erase the other half of the comparison | Johnathan writes the command, Will runs it overnight. Maryam checks it | Nothing | A table of damage drops in both orders, side by side, for every model and test set, with both folders intact. Maryam's contact sheet shows one image under each condition in both orders, so we can see what each order does |
| V2 | Run the released model on the rebuilt Eval and OpenFake crops under both damage orders, reported as AUROC | Pranaav, checked by Maryam | F1, F5 | We know what a strong detector scores on our exact test images, and whether our conditions make it drop |
| V3 | Shrink-factor test. First from the manifests and scores alone, with a label classifier on shrink factor only and the score against shrink factor within each class. Then an intervention on about 2,000 large Eval originals scored at four shrink factors | Will, who has already started. Pranaav reproduces the first part from the Drive files alone | F1 for Pranaav's half | Shrink factor alone predicts the label under 0.6 AUROC on the training set, and the share called fake moves under 5 points across shrink factors. Otherwise it is a finding and goes to D3 |
| V4 | Chase the JPEG 50 anomaly. Check that the JPEGs kept as they were match Pillow's quality 75 settings in both tables and in chroma subsampling. Rerun the quality 75 test on the rebuilt runs. Split clean against JPEG 50 by how the original arrived | Will, checked by Pranaav | F5 | A short written answer. It measures a remaining compression cue, or names what else lifts JPEG 50 above clean, or says the cause is unresolved and lists what was ruled out |
| V5 | Attribution runs on Atto. The missing cell is resize with mixed history, which needs one option in `rebuild_from_originals.py` | Will | F5 | The report can say how much of the 0.10 came from the shortcut and how much from the resize. If time runs out, the sentence is softened instead |
| V6 | Overlap. Join `sha256` between both training manifests and both test manifests. Drop exact duplicates from scoring and report how far the numbers move | Pranaav, checked by Maryam | F1, F5, one pass over the originals by Will | A count of duplicates per source and per test set, and results with them removed |
| V7 | Errors by group, per model, on both test sets. For each real source, the false-positive rate at the practice threshold. For each generator, the false-negative rate at that threshold and the AUROC against one shared pool of reals, which is every real in that test set. AUROC needs both classes, so it is never computed for a real source alone | Maryam, checked by Johnathan | F1, first step. V8 for the seen and unseen split | We can say which reals are called fake, whether the half-of-Eval figure is one source or all of them, and how seen and unseen generators compare against the same reals |
| V8 | A seen-or-unseen table for every generator in Eval and OpenFake. Each is marked as in the training set, same family in the training set, or absent, with the matching training `model_name` or the reason. It lives in the same committed CSV as the D4 release dates and is written before anyone reads per-generator scores | Pranaav, checked by Johnathan | F1, first step | Every test generator has a label and a reason, and the novelty drop of rule 5 can be computed or is shown to be impossible |

### Final ladder and hypothesis 1

| ID | Task | Owner | Needs | Done when |
| --- | --- | --- | --- | --- |
| L1 | Finish 500K seeds 1 and 2, score, fill thresholds, upload | Will | Nothing | 144 rows for the 500K runs are on the Drive |
| L2 | Figures 1, 2 and 5 for the headline ladder, with seed bars and a latency panel from `cost.csv` | Maryam, checked by Johnathan | F5, L1, D1, D2 | One command redraws them from `results.parquet` |
| L3 | A script for the statistics of rules 4 to 6, covering all four sizes, the direct bootstrap of damage-drop differences, and the named answer to "how small". Written and reviewed against the first-version scores before it touches the final ones | Johnathan. Maryam tests it against `metrics.py` on made-up scores where the right answer is known | F2, V8 | After Gate B it runs once on the final scores and writes the table that goes in the report |
| L4 | OpenFake confirmation sample. `make_openfake.py` gets an option that removes the first sample's ids from the index before it draws, then draws with a new seed. The first draw took five small generators whole, so those have nothing left. Record how many images each generator has left, and compare the two samples only on the generators present in both. The crops may be built before the freeze. They are scored exactly once, after it | Johnathan. Will builds and scores it. Pranaav confirms the two samples share no id and lists the generators they share | Gate B for the scoring | No id appears in both samples. The hypothesis 1 table is repeated on the shared generators, and reported whether or not it agrees |
| L5 | Figure 6, AUROC against generator release date | Pranaav | D4 | The date file is committed with sources and the figure draws from it |

### Distillation and hypotheses 2 and 3

The roadmap calls Figure 1 and an answer to hypothesis 1 a complete project, and distillation the stretch. So the report waits on Gate C and nothing else. Distillation goes in if Gate D is reached. If it is not, the report carries a written reason, which the roadmap allows.

To save calendar time these runs start before the freeze. They count only if the freeze leaves the training data and the recipe unchanged. If it changes either one, they are rerun.

| ID | Task | Owner | Needs | Done when |
| --- | --- | --- | --- | --- |
| K1 | Distillation in `train.py`. Five-crop sampling, the roadmap's loss with α = 0.5 and T = 2, damage on the 256 image before the crop as in the ladder, `taught` saved in the config | Will, reviewed by Johnathan | Nothing | Tests show the loss equals plain BCE at α = 0, resume works, and a 1K smoke run trains |
| K2 | Teacher logits for the D6 teacher over the headline training set | Will | L1, D6. May run before Gate B | The `center` logit matches the teacher's clean practice score to 1e-3 on every practice row |
| K3 | Twelve runs. Atto and Pico, taught (α = 0.5) and control (α = 0), three seeds each, all through the same code path | Johnathan on the cluster | K1, K2, F3 | All twelve pass D5 and are scored |
| K4 | Rule 7 statistics, Figure 4, and the control set beside the original ladder to show what five fixed crops cost | Johnathan for the numbers, Maryam for the figure | K3, L3 | A gain is claimed only where rule 4 returns a difference. Otherwise the report says null |

### Deliverables

| ID | Task | Owner | Needs | Done when |
| --- | --- | --- | --- | --- |
| P1 | The three slides. The shortcut we caught and how, what changed after the rebuild, and what the provisional ladder shows with its open checks named. If the reference-model check (V2) is late, that comparison is labelled pending and the talk stays on schedule | Johnathan, figures from Maryam | Gate A | In the shared deck before 2 pm on Dec 10 |
| P2 | Walkthrough. Johnathan explains `rebuild_from_originals.py`, Maryam explains `train.py`, Pranaav explains `make_commfor_subset.py` and `metadata_classifier.py`, Will explains `evaluate.py` and `degrade.py` | Everyone | Nothing | Dry run on Dec 9. Each author confirms the explanation of their script |
| P3 | Report, 4 to 9 pages in LaTeX. Skeleton with section owners on Dec 7. The sections that need no numbers (introduction, data and the shortcut, methods, evaluation setup) drafted by Dec 11. Every results table and figure is written by a script, so the final numbers drop in | Johnathan assembles | Gate C. Gate D results go in if they finish | Submitted Dec 17, five days early |
| P4 | The demo from the proposal. One image scored by all four models under each condition | Maryam | F1 | Runs from a fresh clone with the shared weights, by Dec 14 |
| P5 | Roadmap and README brought up to date with the rebuilt pipeline, the deviations, and the Agent Log | Johnathan | Gate B | A new reader can follow the pipeline from the docs alone |
| P6 | Agent Log paragraph on how each of us used our tools and what broke | Everyone | Nothing | Four paragraphs in the report appendix by Dec 11 |

Report sections. Introduction and hypotheses, models and training, distillation, limitations and deviations go to Johnathan. Data, the shortcut and the rebuild go to Will. Evaluation, damage, results figures and error analysis go to Maryam. Cost, the reference model and Figure 6 go to Pranaav.

## How the tasks depend on each other

```mermaid
flowchart LR
  F1["F1 share manifests, weights and crops"] --> F3["F3 reproduce a run"]
  V1["V1 damage in input order"]
  F1 --> V2["V2 reference model"]
  F1 --> V3["V3 shrink factor"]
  F1 --> V6["V6 overlap"]
  F1 --> V7["V7 errors by group"]
  F1 --> V8["V8 seen or unseen generators"]
  V8 --> V7
  V8 --> GB
  F5["F5 code fixes and tests"] --> V2
  F5 --> V4["V4 compression cue"]
  F5 --> V6
  F5 --> L2["L2 figures"]
  F2["F2 recompute results"] --> GA{{"Gate A, Dec 8"}}
  F6["F6 run health"] --> GA
  V1 --> GA
  V2 -.->|"if ready"| GA
  GA --> P1["P1 slides, Dec 10"]
  V1 --> D["Decisions D1 to D6, Dec 7"]
  F6 --> D
  L1["L1 500K seeds"] --> D
  D --> GB{{"Gate B, Dec 11, freeze"}}
  V3 --> GB
  V4 --> GB
  V6 --> GB
  GB --> L3["L3 hypothesis 1 statistics"]
  GB --> L4["L4 confirmation sample"]
  D --> K2["K2 teacher logits"]
  L1 --> L2
  L2 --> GC{{"Gate C, Dec 13"}}
  L3 --> GC
  L4 --> GC
  K1["K1 distillation code"] --> K3["K3 taught and control runs"]
  K2 --> K3
  F3 --> K3
  K3 --> K4["K4 hypotheses 2 and 3"]
  K4 --> GD{{"Gate D, Dec 14"}}
  GC --> EX["Extensions"]
  GC --> P3["P3 report"]
  GD -.->|"if it finishes"| P3
```

Solid arrows are hard requirements. Dashed arrows are included when ready and never hold anything up.

## Who is doing what

Each of us leads one part. Will leads the experiments and the data. Johnathan leads integration, which is the repo, the statistics and the gates. Pranaav leads independent verification and the test-set side. Maryam leads evaluation and how the results are shown.

Most of the critical path runs through Will and Johnathan, because the runs and the code that reads them sit there. So the two of us review each other's pull requests the same day and keep the gates moving.

A result does not count as checked until someone who did not produce it has reproduced it or tested it. That makes the checks as much a part of the science as the runs, and it is why every row below names a checker, ours included.

| Person | Role | Owns | Their work is checked by |
| --- | --- | --- | --- |
| Will | Experiments and data | Every run and build, the shrink-factor and compression checks, distillation code and teacher logits | Johnathan reviews the code the same day. Pranaav reproduces the findings from the shared files |
| Johnathan | Integration and evidence | Repo, tests, the statistics, cluster runs, the confirmation sample, the gates, slides and report assembly | Will reviews the code. Maryam tests the statistics |
| Pranaav | Independent checks and the test-set side | Reference model, overlap, the seen-or-unseen table, release dates and Figure 6, cost | Maryam, and Johnathan for the table the statistics read |
| Maryam | Evaluation and how results are shown | The damage check, errors by group, every figure, the demo | Johnathan |

| Person | Start today | Next | Waiting on |
| --- | --- | --- | --- |
| Will | L1 seeds, the V3 shrink-factor check already under way, the manifests for F1, F6 run table, V1 running overnight | The rest of F1, V4, K1, K2, the builds for L4 and V5 | Nothing |
| Johnathan | F2, F5, the V1 and F4 commands for Will, report skeleton | F3, L3, L4, then K3 and K4, P1, P3, P5 | The rest of F1 for F3. Gate B for the final L3 run |
| Pranaav | D4 date file with the V8 seen-or-unseen column, the reproduction half of V3 | V2, V6, L5, the id check for L4 | The manifests today. Test crops for V2 |
| Maryam | V7, the contact sheet for V1 | L2, the test of L3, Figure 4, P4 | The manifests today. Weights for P4 |

**Due dates on the critical path.** Every task a gate waits on has a date and a second person. If a task looks at risk, its owner says so in the chat the day before and the second person pairs on it. This is the roadmap's own fallback, and it covers all four of us.

| Task | Owner | Due | Pairs if it is at risk |
| --- | --- | --- | --- |
| F1 manifests | Will | Sun Dec 6 | Johnathan |
| F1 weights and crops | Will | Mon Dec 7 | Johnathan |
| V1 damage table | Johnathan and Will | Mon Dec 7 | Maryam |
| F2 recomputed results | Johnathan | Tue Dec 8 | Maryam |
| F6 run table | Will | Tue Dec 8 | Johnathan |
| V8 seen-or-unseen table | Pranaav | Wed Dec 9 | Johnathan |
| V3 and V4 shortcut checks | Will | Thu Dec 10 | Pranaav |
| V6 overlap | Pranaav | Thu Dec 10 | Johnathan |
| V2 reference model | Pranaav | Fri Dec 11 | Will |
| L3 statistics script | Johnathan | Fri Dec 11 | Maryam |
| L2 figures | Maryam | Sat Dec 12 | Johnathan |
| L4 confirmation sample | Johnathan | Sat Dec 12 | Pranaav |
| V7 errors by group | Maryam | Sat Dec 12 | Will |

Will's machine holds the data, so a lot lands on him by default. To keep that fair, Will keeps the threads he is already pulling, and anything else that has to run on his machine arrives as one command with its output named. Nothing here stops anyone exploring on a branch. The gates decide what we claim, not what we are allowed to try.

## Calendar and gates

Johnathan calls a gate in the group chat once Will confirms the runs and each checker confirms their check.

| Date | What must be true |
| --- | --- |
| Sun Dec 6 | Assignments out. Report skeleton up. Manifests on the Drive. V1 running overnight. F2, F5, F6, K1, L1, V7 and V8 started |
| Mon Dec 7 | Sync call. D1 to D6 settled. F1 complete by the end of the day. V1 table out |
| Tue Dec 8 | **Gate A.** F2, F6 and V1 done. V2 if it is ready, labelled pending on the slide if not. F3 done, so the cluster is proven. Slide numbers frozen that evening |
| Wed Dec 9 | Dry run of the talk and the walkthrough. Teacher logits saved. Distillation runs start on the cluster |
| Thu Dec 10 | Slides in the deck by 2 pm. Presentation |
| Fri Dec 11 | **Gate B.** V3, V4, V6 and V8 closed. Pipeline frozen, written into the roadmap, tagged in git. Report sections that need no numbers drafted. Agent Log paragraphs in |
| Sat Dec 12 | Confirmation sample scored once. Hypothesis 1 statistics run once. Figures drawn |
| Sun Dec 13 | **Gate C.** Headline ladder scored, hypothesis 1 table written, confirmation sample reported. The report depends on this gate |
| Mon Dec 14 | **Gate D, if it finishes.** Twelve distillation runs scored, hypotheses 2 and 3 answered. If it is missed, the report gives the reason and ships on Gate C. Report draft 1 complete |
| Tue Dec 15 | Each section read by its reviewer |
| Wed Dec 16 | Numbers frozen. No new runs after this. Final read by all four |
| Thu Dec 17 | Submit |
| Dec 18 to 22 | Slack. Used only if a validity check fails or a gate slips |

## How the schedule was shortened

The first version of this plan submitted on Dec 21. This one submits on Dec 17. No check was removed to get there. Five things changed.

1. **The data goes to the cluster on day one.** Each of us has 300 GPU-hours there, and so far nearly every run has happened on the one GPU on Will's desk. Once F1 lands, scoring, the reference model and the distillation runs go in parallel on four allocations.
2. **Distillation starts before the freeze.** The runs are cheap and the freeze will most likely leave the training data alone. If it does not, they are rerun. That risks GPU-hours and no calendar time.
3. **Writing starts now.** About half the report does not depend on a number. The rest is tables and figures that scripts regenerate, so the final numbers drop in on Dec 13 and 14.
4. **Small files go up first.** F2 and the date file wait on nobody. V6, V7, V8 and Pranaav's half of V3 wait only on the manifests, which are a few megabytes and go up today, two days ahead of the weights and crops.
5. **Decisions default to the recommendation.** Nothing waits for a meeting.

What it costs. The days around the talk are tighter, and Dec 12 and 13 are a working weekend. Some distillation runs may be thrown away. If a validity check fails and forces a rebuild, the schedule slips by the time it takes to rebuild and retrain, which F6's wall-clock numbers will let us estimate, and the slack before Dec 22 is there for that. Speed never buys a skipped check. The rules of evidence and the cut order are unchanged.

## Extensions, if we reach Gate C with time left

In order of how much each adds to the question per hour spent. The first two need no training.

1. **Severity curves (Figure 3).** JPEG at 90, 70, 50 and 30, and downscale at 0.75, 0.5 and 0.25, on the 256 input. This finds the severity at which each size crosses the 0.10 failure rule, which is the literal answer to "before it stops holding up".
2. **Unseen damage.** Blur, noise, screenshot and the re-share chain from the roadmap. One function each.
3. **A data axis.** The ladder at 50K, 150K and 500K with the same number of steps. This turns "data matters more than size" from an observation into a designed result, and shows whether the smallest model needs the most data.
4. **Synthbuster.** Uncompressed RAISE reals, so no format history at all. It doubles as a second confirmation set.
5. **A learning-rate check on Atto and Base.** The roadmap allowed this if Figure 1 looked suspicious. A flat ladder and a Base run that failed to converge both qualify.
6. **Nano as a third student, or five seeds.**
7. **CLIP ViT-L as teacher.**
8. **Near-duplicate removal with perceptual hashes.**

## What gets cut first if we slip

Extensions go first. Then V5, with the attribution sentence softened. Then distillation seeds drop from three to one, which under the roadmap means no gain is claimed. Then distillation as a whole, with a written reason in the report. The ladder stays on the critical path throughout. The validity checks, the freeze, the confirmation sample and the hypothesis 1 statistics are not cut. A smaller claim that survives checking is worth more than a larger one that does not.

## What this plan could not check

- `scores.parquet` is 21 MB and could not be pulled through the Drive connector, so the per-seed and per-image numbers are unverified. F2 closes this.
- The 500K numbers exist only in an email.
- The data and the originals are on Will's machine, so no script was run end to end during the review.
- The false-positive figure for Eval's reals was not recomputed.
