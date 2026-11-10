#!/usr/bin/env bash
# Week-1 walking skeleton: train Atto, then score it under clean and JPEG 50.
#   scripts/skeleton.sh                           # stand-in data in data/fake
#   scripts/skeleton.sh data/will/manifest.parquet # a real manifest
set -euo pipefail
cd "$(dirname "$0")/.."

MANIFEST="${1:-data/fake/manifest.parquet}"
RUN_ID="skeleton-$(date +%Y%m%d-%H%M%S)"

if [[ "$MANIFEST" == data/fake/* && ! -f "$MANIFEST" ]]; then
  uv run python scripts/make_fake_data.py --out "$(dirname "$MANIFEST")"
fi

uv run python -m aigi.train configs/skeleton.yaml run_id="$RUN_ID" manifest="$MANIFEST"
uv run python -m aigi.evaluate "runs/$RUN_ID" split=practice test_set=practice 'conditions=[clean,jpeg50]'
# Once Pranaav's Eval manifest exists:
# uv run python -m aigi.evaluate "runs/$RUN_ID" manifest=data/commfor_eval/manifest.parquet \
#   split=null test_set=commfor_eval 'conditions=[clean,jpeg50]'
