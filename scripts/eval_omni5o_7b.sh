#!/bin/bash
# Evaluate OMNI5O 7B checkpoints (100,200,300,400) on AudioRubrics benchmarks:
#   EVAL_TASK=audiorubrics (default): MMAU + MMAR + MMSU using ${AUDIO_EVAL}
#   EVAL_TASK=server66               : MMAU-test-mini + ClothoAQA-MC
#
# Dry-run inspect:
#   DRY_RUN=1 bash scripts/eval_omni5o_7b.sh
set -euo pipefail
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"

WORK_DIR=$(cd "$(dirname "$0")/.." && pwd)
cd "$WORK_DIR"

export MODEL_PATH="${MODEL_PATH:-/models/Qwen2.5-Omni-7B}"
export AUDIO_EVAL="${AUDIO_EVAL:-/shared/Audio_reason/datasets}"
export MMSU_INPUT="${MMSU_INPUT:-$AUDIO_EVAL/MMSU/mmsu-meta.jsonl}"
export MMSU_AUDIO="${MMSU_AUDIO:-$AUDIO_EVAL/MMSU/audio}"
export EVAL_TASK="${EVAL_TASK:-audiorubrics}"
export EVAL_GPUS="${EVAL_GPUS:-0,1,2,3}"
export STEPS="${STEPS:-100,200,300,400}"
export SEED="${SEED:-42}"
export WORK_ROOT="${WORK_ROOT:-$WORK_DIR/runs}"
export RUN_NAME="${RUN_NAME:-omni5o_7b_slow_gemini31_400_seed${SEED}}"
export LOG_PATH="${LOG_PATH:-$WORK_ROOT/$RUN_NAME}"
export TRAIN_PY="${TRAIN_PY:-python3}"
export VLLM_PY="${VLLM_PY:-vllm}"
export EVAL_PORT="${EVAL_PORT:-8128}"
export EVAL_WORKERS="${EVAL_WORKERS:-16}"
export EVAL_MAX_NEW_TOKENS="${EVAL_MAX_NEW_TOKENS:-512}"
DRY="${DRY_RUN:-}"

if [ -n "${TASK_JSON:-}" ]; then
  RESOLVED_TASK_JSON="$TASK_JSON"
elif [ "$EVAL_TASK" = "server66" ]; then
  RESOLVED_TASK_JSON="$WORK_DIR/configs/eval_server66_clotho.json"
else
  RESOLVED_TASK_JSON="$LOG_PATH/eval_task.json"
  if [ -z "$DRY" ]; then
    mkdir -p "$LOG_PATH"
    python3 - "$WORK_DIR/configs/eval_audiorubrics.json" "$RESOLVED_TASK_JSON" "$AUDIO_EVAL" "$MMSU_INPUT" "$MMSU_AUDIO" <<'PY'
import sys
from pathlib import Path
src, dst, audio_eval, mmsu_in, mmsu_aud = sys.argv[1:6]
txt = (
    Path(src).read_text()
    .replace("${AUDIO_EVAL}", audio_eval.rstrip("/"))
    .replace("${MMSU_INPUT}", mmsu_in)
    .replace("${MMSU_AUDIO}", mmsu_aud.rstrip("/"))
)
Path(dst).write_text(txt)
PY
  fi
fi

CMD=(
  "$TRAIN_PY" "$WORK_DIR/scripts/eval/eval_task.py"
  --task_json "$RESOLVED_TASK_JSON"
  --run_dir "$LOG_PATH"
  --model_path "$MODEL_PATH"
  --steps "$STEPS"
  --gpus "$EVAL_GPUS"
  --vllm_py "$VLLM_PY"
  --train_py "$TRAIN_PY"
  --port "$EVAL_PORT"
  --workers "$EVAL_WORKERS"
  --max_new_tokens "$EVAL_MAX_NEW_TOKENS"
)

if [ -n "$DRY" ]; then
  printf '%q ' "${CMD[@]}"
  echo ""
  exit 0
fi

exec "${CMD[@]}"
