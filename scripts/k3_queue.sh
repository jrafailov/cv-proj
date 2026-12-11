#!/usr/bin/env bash
# K3: twelve distillation runs on the Open Images 500K set, then scoring. Safe to rerun: finished steps are skipped.
#   bash scripts/k3_queue.sh > runs/k3_queue.log 2>&1
#   Atto and Pico, taught (alpha 0.5) and control (alpha 0), seeds 0 to 2. Teacher: big500koi-base-s0-lr5e5.
cd "$(dirname "$0")/.." || exit 1   # the repo root
MANIFEST=data/v2_500k_oi/manifest_clean.parquet
TEACHER=data/v2_500k_oi/teacher_logits_big500koi-base-s0-lr5e5.parquet
for seed in 0 1 2; do
  for model in atto pico; do
    for arm in taught control; do
      id=k3-$model-$arm-s$seed
      alpha=0.5; [ "$arm" = control ] && alpha=0
      if [ ! -f runs/$id/TRAINED ]; then
        echo "$(date '+%F %T') train $id start"
        uv run --quiet python -m aigi.train configs/big500k_$model.yaml run_id=$id seed=$seed \
          manifest=$MANIFEST teacher_logits=$TEACHER alpha=$alpha 2>&1 | grep -v HF_TOKEN
        [ "${PIPESTATUS[0]}" = 0 ] || { echo "$(date '+%F %T') train $id FAILED"; exit 1; }
        touch runs/$id/TRAINED
        echo "$(date '+%F %T') train $id done"
      fi
      if [ ! -f runs/$id/SCORED ]; then
        uv run --quiet python scripts/score_input_order.py runs/$id --results-dir results_k3_input 2>&1 | grep -E "^$id" \
          && uv run --quiet python scripts/score_v2.py runs/$id --results-dir results_k3_platform --test-sets commfor_eval openfake 2>&1 | grep -E "^$id" \
          && touch runs/$id/SCORED && echo "$(date '+%F %T') score $id done" \
          || { echo "$(date '+%F %T') score $id FAILED"; exit 1; }
      fi
    done
  done
done
echo "$(date '+%F %T') ALL TWELVE DONE"
