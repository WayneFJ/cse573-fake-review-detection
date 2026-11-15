#!/bin/bash
# DistilBERT end-to-end on ASU Sol (A100): setup env -> train both splits -> copy outputs into EVALUATIONS/.
# Run from anywhere inside the repo (DATA/raw/fake_reviews.csv must exist locally; it is gitignored):
#   bash CODE/scripts/sol/run_all.sh            # full run (3 lr x 3 epochs x 2 splits, ~10 min on A100)
#   SMOKE=1 bash CODE/scripts/sol/run_all.sh    # tiny subsample, just checks the pipeline
set -euo pipefail
SOL_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SOL_DIR/../../.."
STAMP=$(date +%Y%m%d_%H%M%S)

BASE="/scratch/$USER"; [ -d "$BASE" ] || BASE="$HOME"
export ENV_DIR="${ENV_DIR:-$BASE/envs/cse573_distilbert}"
export HF_HOME="${HF_HOME:-$BASE/hf_cache}"
export TOKENIZERS_PARALLELISM=false

RUN=EVALUATIONS/distilbert_run_$STAMP
mkdir -p "$RUN"
bash "$SOL_DIR/setup_env.sh" 2>&1 | tee "$RUN/setup.log"
PY="$ENV_DIR/bin/python"
nvidia-smi > "$RUN/nvidia_smi.txt" 2>&1 || true

EXTRA=()
if [ "${SMOKE:-0}" = "1" ]; then
  EXTRA=(--limit 400 --epochs 1 --lrs 5e-5)
  echo "== SMOKE TEST (tiny subsample, results are meaningless)"
fi

"$PY" CODE/src/train_distilbert.py --out_dir "$RUN" --models_dir DATA/models "${EXTRA[@]}" 2>&1 | tee "$RUN/train.log"

if [ "${SMOKE:-0}" != "1" ]; then
  mkdir -p EVALUATIONS/predictions EVALUATIONS/metrics EVALUATIONS/figures
  cp "$RUN"/distilbert_standard.csv "$RUN"/distilbert_category.csv EVALUATIONS/predictions/
  cp "$RUN"/distilbert_val_tuning.csv "$RUN"/distilbert_run_info.json "$RUN"/token_length_stats_*.json EVALUATIONS/metrics/
  cp "$RUN"/token_length_hist_*.png EVALUATIONS/figures/
  echo "== copied outputs into EVALUATIONS/{predictions,metrics,figures}; full run folder: $RUN"
fi
echo "== model weights: DATA/models/distilbert_standard, DATA/models/distilbert_category (gitignored; share via Drive)"
