# L3 check: an independent test of `aigi.stats`

Dec 15, 2026 · Maryam · task L3 from issue #12, rule 10 ("checked by someone who did not
produce it"). `aigi.stats` (PR #42) is Will's, and it already ships its own 17 tests of
planted answers on random-normal ladders. This is a second, independent pass: new scenarios
of my own, not a rerun of his, in `tests/test_stats_l3_check.py`.

## What was checked

- **Exact, hand-computable AUROCs through the full pipeline.** A perfectly separated score
  vector gives AUROC 1.0, and a fully tied one gives exactly 0.5 by symmetry — both checked
  by hand, not just against `aigi.metrics.auroc`, and run through `LadderScores`/`tables()`
  end to end rather than at the lower-level `Ranking` class Will's own tests exercise. The
  drop (1.0 − 0.5 = 0.5) correctly comes back `"difference"` and `"over"` the 0.10 limit for
  every one of the four models, and `how_small.csv` correctly says no tested model stays
  inside the limit — a case Will's tests don't exercise (his planted ladder always has some
  model inside).
- **The per-seed sign gate, wired through the real pipeline.** Built a case where two models'
  per-seed AUROC difference is `[+0.5, +0.5, 0.0]` — the third seed showing no difference at
  all. Nothing in the scenario is random, so the bootstrap interval collapses to a single
  point (0.333) that clearly excludes zero and clears the 0.02 minimum. The result is still
  `"open"`, not `"difference"`, because the sign doesn't agree in all three seeds. This is the
  same rule Will's `test_compare_gives_each_of_the_three_outcomes` checks directly against
  `compare()`, but here it's checked through `parse_run`, the pivot into `LadderScores.scores`,
  and `clean_size_effect_rows` as well — a transposition bug in that wiring (model/seed axes
  swapped, say) would pass his isolated test and fail this one.
- **The exact boundary of both thresholds**, which neither of us had tested touching the line
  exactly rather than clearly inside or outside it:
  - an estimate landing exactly on 0.02 counts as a difference (the rule reads "at least 0.02");
  - an interval reaching exactly to ±0.02 is *not* "entirely inside" that band (the rule's
    `<` is strict), so it falls to `"open"`, not `"no meaningful difference"`;
  - `within_limit(0.10, 0.10)` is `"open"`, matching the same strict-inequality pattern.

## Verdict

All 6 new tests pass against `aigi.stats` as merged on `main` (commit 4eda42a), alongside the
existing 35 tests in `test_stats.py`, `test_distill_stats.py` and `test_metrics.py` — no
regressions, no disagreement found. L3 is checked.

## Not in scope here

Task K4's `aigi.distill_stats` (PR #43) reuses `compare()` and so inherits the same boundary
behavior, but issue #12 scopes L3 to `aigi.stats` and K4 is a separate, unassigned task — not
checked here.
