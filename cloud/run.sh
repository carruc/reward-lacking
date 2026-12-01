#!/usr/bin/env bash
# Resumable training on a Kaggle / Colab GPU. Usage:
#   REWARD_DATA_DIR=<competition dir> REWARD_ARTIFACTS_DIR=<persistent dir> bash cloud/run.sh queues/s1b_cloud_screen.json [--only NAME ...]
# The competition dir must contain train/, test/, train.csv, sample_submission.csv. Credentials are never read or printed here.
set -euo pipefail
: "${REWARD_DATA_DIR:?set REWARD_DATA_DIR to the competition data directory}"
: "${REWARD_ARTIFACTS_DIR:?set REWARD_ARTIFACTS_DIR to a persistent output directory (Drive / Kaggle working dir)}"
cd "$(dirname "$0")/.."
command -v uv >/dev/null || pip install -q uv
uv sync --frozen                       # Python 3.14 + torch 2.11.0+cu128 on Linux (from uv.lock)
uv run python - <<'PY'
import torch; print("torch", torch.__version__, "| CUDA", torch.cuda.is_available(), "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
from data.folds import load; d = load(); print("folds verified:", d.role.value_counts().to_dict())
PY
[ -f "$REWARD_ARTIFACTS_DIR/bench/compute_cuda.json" ] || uv run python -m model.bench compute   # ~3 min: calibrates estimates for this GPU
uv run python -m model.queue "$@"
