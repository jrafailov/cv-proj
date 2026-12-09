# Agent Log: Maryam

P6. How I used Claude Code this week, and what broke.

I used Claude Code for most of the implementation work on V7 and V1 this week — building the
error-by-group script, the fixed-FPR threshold logic missing from `metrics.py`, and the
contact-sheet tool. The useful part wasn't generating code, it was catching a real mistake
before it shipped: I'd assumed Eval's `generator` column held the real-image source for real
rows, same as OpenFake's does. Running against the actual manifests (not just my own test
data) showed that assumption was wrong — Eval has a separate `real_source` column, and
`generator` instead records which generator's fake that real photo was paired against, not a
source label. Grouping by it would have silently produced garbage false-positive numbers
without ever throwing an error. I only caught it
because I checked the real data's actual values before trusting the script on it, not because
the code looked wrong. What broke, in a smaller sense: I don't have a way to pull from our
shared Drive directly, so getting the real manifests and scores into a usable form meant
manually downloading and identifying files whose names Drive had flattened
(`manifest_clean.parquet` vs `manifest_clean (1).parquet`), which cost more time than the
actual analysis did.
