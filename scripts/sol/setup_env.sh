#!/bin/bash
# Creates (or reuses) a Python env on /scratch with torch + transformers,
# then checks GPU and Hugging Face access so problems show up in the first minutes.
set -euo pipefail
cd "$(dirname "$0")"

BASE="/scratch/$USER"; [ -d "$BASE" ] || BASE="$HOME"
export ENV_DIR="${ENV_DIR:-$BASE/envs/cse573_distilbert}"
export HF_HOME="${HF_HOME:-$BASE/hf_cache}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$BASE/pip_cache}"
mkdir -p "$HF_HOME" "$PIP_CACHE_DIR" "$(dirname "$ENV_DIR")"

echo "== env dir : $ENV_DIR"
echo "== HF cache: $HF_HOME"

if [ ! -x "$ENV_DIR/bin/python" ]; then
  # make the `module` command available inside a non-interactive script
  type module >/dev/null 2>&1 || source /etc/profile >/dev/null 2>&1 || true
  if type module >/dev/null 2>&1 && module load mamba/latest >/dev/null 2>&1; then
    echo "== creating env with mamba (python 3.11)"
    mamba create -y -q -p "$ENV_DIR" python=3.11 pip
  else
    PYV=$(python3 -c 'import sys; print(sys.version_info >= (3, 9))' 2>/dev/null || echo False)
    if [ "$PYV" != "True" ]; then
      echo "!! 'module load mamba/latest' failed and system python3 is too old."
      echo "!! Run 'module avail mamba' to find the right module name, then:"
      echo "!!   module load <name> && bash run_all.sh"
      exit 1
    fi
    echo "== creating env with python3 -m venv"
    python3 -m venv "$ENV_DIR"
  fi
fi

PY="$ENV_DIR/bin/python"
"$PY" -m pip install -q --upgrade pip
"$PY" -m pip install -q torch "transformers>=4.40,<5" "scikit-learn>=1.3" "pandas>=2.0" numpy matplotlib

echo "== checking GPU"
"$PY" - <<'EOF'
import torch
assert torch.cuda.is_available(), "torch sees no GPU - request gpu:a100:1 for the session"
print("GPU OK:", torch.cuda.get_device_name(0), "| torch", torch.__version__, "| CUDA", torch.version.cuda)
EOF

echo "== downloading distilbert-base-uncased into HF cache"
"$PY" - <<'EOF'
from transformers import AutoTokenizer, AutoModelForSequenceClassification
AutoTokenizer.from_pretrained("distilbert-base-uncased")
AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)
print("model download OK")
EOF
echo "== setup done"
