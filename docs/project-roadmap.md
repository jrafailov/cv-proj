# AIGI Detector Scaling Project Roadmap

Oct 1, 2026 · Will · re-scoped Nov 6, 2026

**Kept for the record, Dec 17.** This was the plan until Dec 6. It still holds the design and the reasons for it, but the work that followed changed the scope: `docs/plan.md` overrides it from Dec 6 on, and the final setup is in the README's "What we ran". The main changes, each explained in the report's Limitations and Deviations section:

| Here | What we did |
| --- | --- |
| 50K training images | 500K, one pass, in two versions: plain and with Open Images reals |
| 224 crops at native resolution, never resized | Rebuilt from the originals with one last compression for every image, resized to a short side of 256, after a compression shortcut was found |
| 1 seed, more only for the students | 3 seeds for every model |
| One learning rate | 1e-4, and 5e-5 for Base |
| Damage applied to the full-size original only | Also scored with damage applied to the stored 256 crop, so every result has two damage orders |
| Two test sets | The same two, plus a second OpenFake sample scored once after the freeze |
| Runs on the cluster | Runs on team desktops, since the cluster was never set up |

## Nov 6 re-scope: read this first

Nothing in the Oct 1 plan has run. Five weeks remain before the Dec 10 presentation. The question is unchanged; the scope is cut to five weeks of work, with the original scope kept as stretch goals.

**Team change.** Lavi deferred the semester. Pranaav Iyer joins. The repo exists under Johnathan's account and has no commits yet.

**Why not change topics.** The design is finished: hypotheses, data recipe, evaluation, figures. A new topic restarts from zero with five weeks left.

**Why it never started.** The first step was a 260 GB download plus cluster, CI and tracking setup, so no model was trained. The new plan trains on a 1K-image subset in week one.

| Was (Oct 1) | Now (Nov 6) |
| --- | --- |
| 556K training images, 260 GB | 50K subset streamed from Hugging Face, stratified by label and real source |
| 6 ladder sizes | 4: Atto, Pico, Nano, Base |
| CLIP ViT-L teacher, compared against Base | Base is the teacher. CLIP is stretch |
| 5 test sets, plus our own autoregressive set | 2: CommunityForensics-Eval and an OpenFake subsample. Synthbuster is stretch |
| 9 damage conditions | 4: clean, JPEG 50, downscale 0.5, social upload |
| 3 seeds, 27 runs | 1 seed, 6 runs. More seeds only if time remains |
| CI, pre-commit, W&B, Projects board | Branch plus pull request, a `.gitignore`, and one `results.parquet` |

**What counts as done.** Hypothesis 1 answered with Figure 1 (AUROC against model size, one line per condition, on both test sets) is a complete project. Distillation (hypotheses 2 and 3) is the week-3 stretch.

**Weekly targets**

| Week | Target | Exit check |
| --- | --- | --- |
| Nov 6–13 | Walking skeleton | One command trains Atto on 1K images and prints AUROC on CommunityForensics-Eval, clean and JPEG 50 |
| Nov 13–20 | Untaught ladder on 50K images, both test sets, four conditions | Figure 1 exists, drawn from `results.parquet` |
| Nov 20–27 | Distillation: Base teaches Atto and Pico | Figure 4 exists, or a written reason it was cut. Thanksgiving is Nov 26 |
| Nov 27–Dec 4 | Error analysis, report draft 1 | Draft shared with the team |
| Dec 4–10 | Slides, repo cleanup, walkthrough prep | Dry run of the talk. Each person explains one script they did not write |
| Dec 10 | Presentation | |
| Dec 22, 11:59 pm ET | Final report and code | |

**Deliverables, from the course project page.** Agent track, research format. The report is a LaTeX PDF of 4–9 pages excluding references, with each person's role stated and the track restated. At the presentation any team member may be asked to explain any part of the code, and that walkthrough is a significant share of the grade. The repository must show incremental commits.

**Syncs.** One 30-minute call a week, same slot every week. The only agenda item: what is in `results.parquet` now, and what blocks the next row. Between calls, each person posts one line in the group chat when they open or merge a pull request.

## Project at a glance

We measure how small an AI-image detector can get before it stops holding up on social-media-damaged images and unseen generators, and how much of the lost robustness distillation from a larger teacher recovers.

We commit to three hypotheses before seeing any results:

1. Clean AUROC changes little from Base down to Atto, but AUROC on damaged images and unseen generators falls off much faster as models shrink.
2. Distillation with a clean-image teacher and a damaged-image student closes more of the gap on damaged images than on clean ones.
3. The smallest students gain the most from distillation.

A null result on any of these is still a finding.

| Decision | Choice | Why |
| --- | --- | --- |
| Model ladder | ConvNeXt V2 Atto (3.7M), Pico (9.1M), Nano (15.6M), Base (89M); `timm` checkpoints `convnextv2_*.fcmae_ft_in1k` | One architecture family, so size is the only thing that changes. Four sizes span the 24× range the question is about |
| Teacher | ConvNeXt V2-Base from the untaught ladder | Already trained by week 2, no extra model to set up. CLIP ViT-L/14 with a linear head is the stretch teacher |
| Students | Atto, Pico | The phone-sized end of the ladder. Nano if time remains |
| Input | 224×224 crops from original resolution, never resized | Resizing erases the pixel traces detectors rely on |
| Main metric | AUROC | Threshold-free, so it compares models fairly |
| Second metric | Error rates at a threshold fixed on the practice set | Catches damage that shifts all scores past the cutoff |
| Failure rule | AUROC more than 0.10 below the model's own clean AUROC | Fixed now, before any results |
| Seeds | 1 everywhere. 3 for the students if the ladder finishes by Nov 20 | Distillation gains can be smaller than seed noise, so report a gain only with 3 seeds |

## Data

We train on one dataset, tune on a held-out slice of it, and test on two others. No checkpoint, hyperparameter, or teacher choice may look at a test set; those decisions use the practice set only.

**Training: a 50K subset of CommunityForensics-Small.** The full set holds 278K generated images from 4,803 generators and 278K reals from FFHQ, VISION, COCO, and Landscapes HQ ([dataset card](https://huggingface.co/datasets/OwensLab/CommunityForensics-Small)), as about 260 GB of parquet. We do not download it. Stream it with `datasets.load_dataset(..., streaming=True)` or read selected parquet files, and keep 25K fakes and 25K reals. Do not take the first 50K rows: the shards are ordered, so the first rows may all be one real source or one generator family. Spread the reals across the four sources and the fakes across architectures, and record the row ids so the subset can be rebuilt. If streaming is too slow, download the handful of parquet files the chosen rows live in.

**Practice split.** Hold out 5% of the subset with a fixed seed, stratified by `label` and `architecture`. Write the split into the manifest once and never regenerate it.

**One-time preprocessing.** Every image goes through the same pipeline once, and training reads only the output:

1. Decode the original.
2. Cut one 256×256 crop at native resolution: random position for training images, center for everything else. Store the crop coordinates. Log and skip images smaller than 224 on a side.
3. Re-encode every crop, real or fake, as JPEG at quality 95.
4. Write plain JPEG files plus a manifest. WebDataset shards are unnecessary at 50K images, which is about 2–3 GB.

This removes the PNG-versus-JPEG shortcut. The card's sample fakes are 512×512 PNGs. Training then takes random 224×224 crops from the 256 crops, so augmentation stays cheap. One shortcut survives: reals that were already JPEGs get compressed twice and fakes once. The metadata-only classifier below exists to catch whether detectors can exploit that.

**Manifest.** One parquet table per dataset, one row per image, with these columns: `id`, `dataset`, `split`, `label`, `generator`, `architecture`, `orig_format`, `width`, `height`, `bytes`, `jpeg_quality`, `has_exif`, `sha256`, `crop_xy`, `path`. The data audit and the metadata-only classifier read this table. `phash` is added only if the dedup stretch task happens.

**Test sets**

| Test set | What it tests | Reals | How we use it | Status |
| --- | --- | --- | --- | --- |
| [CommunityForensics-Eval](https://huggingface.co/datasets/OwensLab/CommunityForensics-Eval) | Familiar generators | Same sources as training | Baseline row. The harness check runs the authors' released `OwensLab/commfor-model-224` and compares against the paper's numbers | Active |
| [OpenFake](https://huggingface.co/datasets/ComplexDataLab/OpenFake) | Newest generators (Flux, SD 3.5, Midjourney, Grok), each with a release date | LAION, Pexels | Stratified subsample, about 300 fakes per generator plus as many reals, pulled by streaming. Feeds the accuracy-versus-release-date plot | Active |
| Synthbuster ([fakes](https://zenodo.org/records/10066460), [RAISE reals](https://loki.disi.unitn.it/RAISE/download.html)) | Controlled damage, no format bias | Uncompressed RAW camera photos | Every compression step applied to both classes is ours | Stretch, after Figure 1 exists |
| [Chameleon](https://github.com/shilinyan99/AIDE) | AI images found online, chosen to fool people | Collected online | Realistic worst case | Cut: access requires an email and a wait |
| Our autoregressive set | Generators never seen in training | COCO val2017 | 1–2K fakes from val2017 captions | Cut: 10 GPU-hours and three generator setups |

**Dedup (stretch).** OpenFake's LAION reals and Eval's reals could overlap with training reals. If time remains, compute a 64-bit perceptual hash for every training and test image and drop test images within Hamming distance 6 of a training image, recording how many each test set lost. With a 50K training subset the overlap is small, so this is a report caveat until it is done.

## Models and training

Every ladder model runs the same recipe and sees the same number of images. The only difference between a taught and an untaught student is the teacher's signal.

**Ladder recipe (all four sizes)**

- One output logit, binary cross-entropy loss, AdamW, weight decay 0.05, cosine schedule with one warmup epoch, bf16 mixed precision, 10 epochs over the 50K subset.
- "Identical training" means the same number of epochs and images seen, not the same wall-clock time.
- Learning rate: 1e-4 everywhere. A sweep (5e-5, 1e-4, 2e-4 on Atto and Base) is stretch, and only if Figure 1 looks suspicious.
- Augmentation: a random 224 crop from the stored 256 crop, a horizontal flip, and with probability 0.5 one training damage: Gaussian blur (σ 0.1–2), downscale-then-upscale (factor 0.5–1), or JPEG re-compression (quality 50–95).
- Save a checkpoint every epoch and resume automatically.

**Teacher**

ConvNeXt V2-Base from the untaught ladder, as trained. No extra model. Stretch: CLIP ViT-L/14 frozen with a linear head trained on its 768-dimensional features, adopted as teacher only if it beats Base on damaged practice images.

**Distillation**

Precompute the teacher's outputs so student training stays cheap:

1. For each training image, fix five 224 crops of its stored 256 crop: four corners and the center.
2. Save the teacher's logit for each clean crop. Five forward passes over 50K images is minutes on one GPU.
3. During student training, sample one of the five crops, damage it with probability 0.5, and train against both the label and the teacher's logit for that clean crop.

The loss is (1 − α) · BCE(student, label) + α · T² · BCE(σ(student / T), σ(teacher / T)), with α = 0.5 and T = 2. Damage probability matches the ladder's 0.5 on purpose. If students saw more damage than their untaught twins, any gain could come from extra augmentation rather than from the teacher.

**Runs**

| Model | Untaught runs | Taught runs |
| --- | --- | --- |
| Atto, Pico | 1 each | 1 each (3 seeds each if time) |
| Nano, Base | 1 each | none |

That totals 6 runs. Report a distillation gain only when it is larger than the spread across seeds, which means no gain claim without the 3-seed stretch.

## Evaluation

Every model is scored on every test set under the active conditions, with damage applied to the full-resolution original before the center 224 crop, the way it happens on a real platform.

**Conditions**

| Condition | Settings | Seen in training? | Status |
| --- | --- | --- | --- |
| Clean | None | Yes | Active |
| JPEG | Quality 50 | Yes | Active |
| Downscale | Down by 0.5×, then back to original size | Yes | Active |
| Social upload | Long side capped at 1080 px, then JPEG quality 80 with 4:2:0 chroma | Partly | Active |
| JPEG severity | Quality 90, 70 | Yes | Stretch, for Figure 3 |
| Blur | Gaussian σ 1, 2 | Yes | Stretch |
| Noise | Gaussian, σ 5 or 10 on the 0–255 scale | No | Stretch |
| Crop and resize | Random 70% crop resized back | No | Stretch |
| Screenshot | Bilinear resample to 1.25×, saved as PNG | No | Stretch |
| Re-share chain | JPEG 70, downscale 0.75×, JPEG 70 again | No | Stretch |

Write each damage as a pure function with a fixed seed so every model sees the exact same damaged pixels. Adding a stretch condition is one function plus one config line, so add them in order if evaluation finishes early.

**Metrics**

- AUROC per model, test set, and condition, with a 95% bootstrap interval from 1,000 resamples.
- Threshold: per model, set where 5% of clean practice-set reals get called fake. Calling a real photo fake is the costlier mistake, so we pin that rate and let the others move.
- At that threshold, report the false-positive rate (reals called fake) and false-negative rate on every test.
- Failure: AUROC more than 0.10 below the model's own clean AUROC on the same test set.
- Gap closed by distillation = (taught − untaught) / (teacher − untaught). Leave it blank when the teacher leads by less than 0.02 AUROC, because the ratio turns into noise.

**Cost**

- Parameters: the sum of `p.numel()` over all weights.
- Compute: `fvcore` count at 1×3×224×224, reported as GMACs, since `fvcore` counts a multiply-add as one operation.
- Latency: one fixed machine for every model, recorded in the results. GPU: fp16, batch 1 and batch 64, 50 warmup runs, then the median of 200 with `torch.cuda.synchronize()`. CPU: batch 1, `torch.set_num_threads(4)`, median of 100, as the phone proxy. Save the hardware string and library versions with every number.

## Figures and the results tables

Every figure is a query over two files.

**`scores.parquet`**: one row per (run, image, condition), holding the raw score. Every metric is recomputed from it, and the error analysis ("images that fool every detector") reads it directly.

**`results.parquet`**: one row per (run, test set, condition), with these columns: `run_id`, `git_commit`, `model`, `params`, `gmacs`, `taught`, `seed`, `test_set`, `condition`, `severity`, `n_real`, `n_fake`, `auroc`, `auroc_lo`, `auroc_hi`, `threshold`, `fpr`, `fnr`.

| Figure | X axis | Y axis | Lines or groups | Status |
| --- | --- | --- | --- | --- |
| 1. Accuracy per cost | GMACs, log scale (a second panel uses CPU latency) | AUROC, averaged over test sets | One line per condition from the untaught ladder; taught students as hollow markers | Required |
| 2. Full grid | Test set × condition | Model | Heatmap of AUROC | Required |
| 4. Distillation gain | Student size | Taught minus untaught AUROC, with seed error bars | Clean, seen damage, unseen damage | Week 3 |
| 5. Real-world errors | Condition | False-positive and false-negative rate at the fixed threshold | One bar group per model | Week 3 |
| 6. Newer generators | Generator release date (OpenFake) | AUROC | One line per model | Week 3 |
| 3. Severity curves | Damage severity | AUROC | One panel per damage type, one line per model | Stretch, needs the severity conditions |

## Compute and storage budget

Training and evaluation run on NYU HPC Cloud Bursting (not the Torch cluster). Each member has 300 GPU-hours, 1,200 combined. Details from the Nov 6 announcement:

- Slurm account `csci_ga_2271-2026fa`. Web portal: Open OnDemand at `https://ood.burst.hpc.nyu.edu/`, NYU VPN required off campus. Setup instructions are on Brightspace under "How to access HPC Cloud Bursting".
- GPUs: NVIDIA L4 and NVIDIA A100 (40 GB). Use the L4 for Atto, Pico and Nano and for evaluation; use the A100 for Base and the teacher-logit pass. Record the GPU type with every run.
- Nodes with low GPU utilization for 20 minutes are terminated automatically. `train.py` checkpoints at least every 10 minutes and resumes from the latest checkpoint on restart. The small models are loader-bound, so a slow input pipeline can register as idle and end the job. Keep the preprocessed crops on the cluster's scratch filesystem, use 8 DataLoader workers, and check `nvidia-smi` utilization during the week-1 timing run before launching any job longer than 20 minutes.

One Slurm script per task. A personal GPU may be used for the walking skeleton and for debugging. Estimates below assume an A100, bf16, 224 crops, and JPEG files on local disk; replace them after the week-1 timing run.

| Item | Runs | Estimated wall-clock |
| --- | --- | --- |
| Walking skeleton (Atto, 1K images, 1 epoch) | 1 | Minutes |
| Untaught ladder, 10 epochs on 50K | 4 | Atto, Pico, Nano about 15–30 min each; Base about 1–2 h |
| Teacher five-crop logits | 1 | Under 15 min |
| Taught students | 2 | About 30 min each |
| Evaluation | 6 models × 2 test sets × 4 conditions | About 1–2 h total |
| Planned total | | Under one day of GPU time |

**Storage**

- Training subset: raw originals are never stored in full. Preprocessed 256 crops: about 2–3 GB.
- OpenFake subsample and Eval: a few GB. Pull by streaming, never the 2.5M-image archive.
- Checkpoints: Base is about 350 MB, so all runs stay under 2 GB.
- Everything lives in one `data/` directory that `.gitignore` excludes, with a one-command rebuild script per dataset.

## Week of Nov 6–13 in detail

By Nov 13, one command trains Atto on 1K images, scores it on the practice set and CommunityForensics-Eval under clean and JPEG 50, and appends rows to `results.parquet`.

### Repo layout

```
aigi-scaling/
  README.md            # setup in under 10 commands, plus the Nov 6 plan and exit check
  environment.yml      # or pyproject.toml; every version pinned
  .gitignore           # data/, checkpoints/, *.parquet outputs, wandb/
  configs/             # one YAML per experiment; never edit a config after its run
  src/aigi/
    data/              # subset.py (stream + select), preprocess.py, manifest.py
    degrade.py         # the conditions, pure functions with a seed
    models.py          # ConvNeXt V2 via timm
    train.py           # ladder and distillation share this file
    evaluate.py        # writes scores.parquet and results.parquet rows
    metrics.py         # AUROC, bootstrap CI, fixed-FPR threshold
    cost.py            # params, GMACs, latency
  scripts/
    download/          # one script per dataset
  notebooks/           # 01_data_audit, 02_metadata_baseline, 10_figures
  tests/               # test_degrade, test_metrics
```

### Team rules

- Anything that trains or evaluates is a script. Notebooks only read `results.parquet` or the manifests and make tables and figures.
- Work on a branch, open a pull request, get one teammate's review. Keep pull requests small enough to review in 10 minutes. Merge the same day.
- Every run saves its resolved config, git commit hash, and seed next to its checkpoint. A run from uncommitted code doesn't count.
- Data, checkpoints, and scores never enter git. `.gitignore` them in the first commit.
- Stretch: `pre-commit` with `ruff` and `nbstripout`, GitHub Actions running `pytest` on CPU. Not before the skeleton runs.

### Environment

- Python 3.12 with PyTorch and CUDA, plus `timm`, `datasets`, `pyarrow`, `pandas`, `scikit-learn`, `fvcore`, `omegaconf`, `pytest`, and `Pillow`.
- Pin it in the first commit, and a teammate who didn't write it rebuilds it from the README.

### Tasks (one script each, one owner each)

- [ ] First commit, during the Nov 6 call: README with the re-scope and exit check, `.gitignore`, pinned environment (Johnathan)
- [ ] `subset.py`: stream CommunityForensics-Small, select 25K fakes and 25K reals stratified by architecture and real source, record row ids (Will)
- [ ] `preprocess.py` and `manifest.py`: 256 crops at native resolution, JPEG 95, manifest columns above, practice split written once (Will)
- [ ] `train.py`: timm ConvNeXt V2, BCE, bf16, cosine schedule, checkpoint and resume, config and commit hash saved per run (Johnathan)
- [ ] `degrade.py` with unit tests for the four active conditions, plus a contact sheet of one image under each (Maryam)
- [ ] `metrics.py`, tested against `sklearn` AUROC on toy data, and `evaluate.py`: load a checkpoint, apply conditions, write score and result rows (Maryam)
- [ ] `scripts/download/`: CommunityForensics-Eval in full and the OpenFake subsample by streaming, with a manifest for each (Pranaav)
- [ ] Harness check: run the released `OwensLab/commfor-model-224` on CommunityForensics-Eval and compare against the paper's reported numbers (Pranaav)
- [ ] `cost.py`: params, GMACs, and latency table for the four ladder sizes. Needs no data (Pranaav, after the downloads start)
- [ ] Metadata-only classifier: `HistGradientBoostingClassifier` on the manifest columns, scored by AUROC on the practice split, on the originals and on the preprocessed crops (Will, once the manifest exists)
- [ ] Walking skeleton: Atto, 1K images, 1 epoch, evaluated on the practice set and CommunityForensics-Eval under clean and JPEG 50 (Johnathan and Maryam, with Will's data)
- [ ] Timing run: one full epoch each for Atto and Base on the 50K subset. Put the measured numbers into the budget table (Johnathan)

How to read the metadata classifier: near 0.5 AUROC on the preprocessed crops is the goal. On the originals, expect it to be high, which proves the format shortcut existed. Above 0.6 on the preprocessed crops means a shortcut survived. Find the feature driving it before training the ladder.

Exit check for Nov 13: the skeleton runs from one command, the harness check matches the paper within a few points, the metadata AUROC is reported for both versions, and the budget table holds measured numbers.

## Team ownership

Each person owns one workstream end to end and reviews a different person's pull requests. Revised Nov 6: Will takes the training data and Pranaav takes the test sets.

This table was written before any code existed. Updated Dec 10 against the actual git history, where it had drifted from the plan:

| Person | Owns | Reviews |
| --- | --- | --- |
| Will | Training subset, preprocessing, manifest, practice split, metadata-only classifier and tracking down any shortcut it finds, five-crop teacher logits, distillation loss and the taught-student runs, error analysis on `scores.parquet`, testing the three hypotheses | Johnathan |
| Johnathan | Repo, first commit, environment, timing run, untaught ladder runs | Maryam |
| Pranaav | Test-set downloads and manifests, harness check against the released model, `cost.py`, OpenFake release-date plot (Figure 6) | Will |
| Maryam | `train.py`, `degrade.py`, `metrics.py`, `evaluate.py`, figure notebooks, demo | Pranaav |

`train.py` was planned for Johnathan but Maryam wrote the first version (commit `384765e`, Nov 10); Johnathan later added damage augmentation and crash recovery (`41cce5f`), and Will added distillation (`9ca8668`) — three people's code in one file, which is why it's listed as Maryam's and why she's the one explaining it at the Dec 9 dry run (plan.md's P2), not the person the Nov 6 plan originally named.

## Risks and fallbacks

| Risk | Early sign | Fallback |
| --- | --- | --- |
| Streaming the subset is too slow | Under 10K images selected after one evening | Download the specific parquet files the chosen rows live in, or drop to 20K images. The ladder question survives at 20K |
| A metadata shortcut survives preprocessing | Metadata AUROC above 0.6 on the preprocessed crops | Find the driving feature, then randomize JPEG quality per image or rebalance by source. If neither works, report the bias as a finding |
| The harness check misses the paper's numbers | More than a few AUROC points off on Eval | Check the released model's preprocessing (resize versus crop, normalization) before touching our code |
| Distillation gains are smaller than seed noise | Taught minus untaught within 0.01 on Atto | Run the 3-seed stretch. If it is still noise, report a clean null result for hypotheses 2 and 3 |
| The ladder finishes late | Untaught ladder incomplete on Nov 20 | Cut distillation before cutting conditions. Figure 1 is the deliverable |
| A teammate's task stalls | No branch or chat line from them by the weekly sync | Say so at the sync and pair on it |

## References

1. Park and Owens, [Community Forensics: Using Thousands of Generators to Train Fake Image Detectors](https://arxiv.org/abs/2411.04125), CVPR 2025. Our training set and harness check.
2. Ojha, Li, and Lee, [Towards Universal Fake Image Detectors that Generalize Across Generative Models](https://arxiv.org/abs/2302.10174) (UnivFD), CVPR 2023. The stretch teacher recipe.
3. Woo et al., [ConvNeXt V2: Co-designing and Scaling ConvNets with Masked Autoencoders](https://arxiv.org/abs/2301.00808), CVPR 2023. Our model ladder.
4. Grommelt et al., [Fake or JPEG? Revealing Common Biases in Generated Image Detection Datasets](https://arxiv.org/abs/2403.17608). Why every image gets the same JPEG treatment.
5. Yan et al., [A Sanity Check for AI-generated Image Detection](https://github.com/shilinyan99/AIDE) (AIDE). The source of Chameleon.
6. [OpenFake](https://huggingface.co/datasets/ComplexDataLab/OpenFake) dataset.
7. [Synthbuster](https://zenodo.org/records/10066460) dataset, built on [RAISE](https://loki.disi.unitn.it/RAISE/download.html).
8. [NTIRE 2026 Challenge on Robust AI-Generated Image Detection in the Wild](https://arxiv.org/abs/2604.11487).
9. [How well are open sourced AI-generated image detection models out-of-the-box](https://arxiv.org/html/2602.07814v1). Training data explained more variance than architecture.
10. [AI-GenBench](https://arxiv.org/pdf/2504.20865) and [Methods and Trends in Detecting AI-Generated Images](https://arxiv.org/html/2502.15176). Background.
