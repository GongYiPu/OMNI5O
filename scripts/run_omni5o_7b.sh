#!/bin/bash
# OMNI5O slow-version 400-step GRPO launcher aligned with AudioRubrics 7B + Gemini-3.1-Pro:
#   Student : Qwen2.5-Omni-7B (28L -> auto L_mid=9, L_qk=[7,9,19])
#   Judge   : Gemini-3.1-Pro  (gemini-3.1-pro-preview, reasoning=low)
#   Data    : AudioRubrics training datasets (configs/datasets_audiorubrics.json: AVQA by default,
#             or pass DATA=/path/to/train.json to point at any AudioRubrics/Clotho manifest)
#   Rubrics : one evolving set per question, two judge calls per question (propose, then grade)
#   Budget  : MAX_STEPS=400, SAVE_STEPS=100
#
# Dry-run inspect:
#   DRY_RUN=1 GEMINI_API_KEY=dummy bash scripts/run_omni5o_7b.sh
set -euo pipefail
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
export PYTHONUTF8=1
export LC_ALL=C.UTF-8

WORK_DIR=$(cd "$(dirname "$0")/.." && pwd)
cd "$WORK_DIR"

export MODEL_PATH="${MODEL_PATH:-/models/Qwen2.5-Omni-7B}"
export TRAIN_PY="${TRAIN_PY:-python3}"
export TRAIN_GPUS="${TRAIN_GPUS:-0,1,2,3}"
IFS=',' read -ra _GPU_LIST <<< "$TRAIN_GPUS"
NPROC="${NPROC:-${#_GPU_LIST[@]}}"

export JUDGE_MODEL="${JUDGE_MODEL:-gemini-3.1-pro-preview}"
export JUDGE_BACKEND="${JUDGE_BACKEND:-gemini}"
export JUDGE_REASONING="${JUDGE_REASONING:-low}"
if [ "$JUDGE_BACKEND" = "gemini" ] && [ -z "${GEMINI_API_KEY:-}" ] && [ -z "${GEMINI_API_KEYS:-}" ]; then
  echo "[OMNI5O] set GEMINI_API_KEY or GEMINI_API_KEYS (or JUDGE_BACKEND=openai + GEMINI_BASE_URL)" >&2
  exit 2
fi

export SEED="${SEED:-42}"
export MAX_STEPS="${MAX_STEPS:-400}"
export SAVE_STEPS="${SAVE_STEPS:-100}"
export RUBRIC_TOP_K="${RUBRIC_TOP_K:-5}"       # rubrics per question that count in the reward
export RUBRIC_MAX_NEW="${RUBRIC_MAX_NEW:-3}"   # new rubrics proposed per question per visit
export EVOLVING_SYSTEM_PROMPT_PATH="${EVOLVING_SYSTEM_PROMPT_PATH:-$WORK_DIR/data/evolving_rubric_system_prompt.md}"

export BOTTLENECK_LAYER="${BOTTLENECK_LAYER:--1}"   # -1 = auto round(N/3): 9 for 28L 7B
export QK_LAYERS="${QK_LAYERS:-}"                   # empty = auto [7,9,19] for 28L 7B
export FOCUS_KEEP_FRAC="${FOCUS_KEEP_FRAC:-0.35}"
export K_SINK="${K_SINK:-2}"
export SPEECH_PROBE_ENABLED="${SPEECH_PROBE_ENABLED:-true}"
export AUDIO_SEGMENTS="${AUDIO_SEGMENTS:-3}"
export DECOUPLED_LAMBDA="${DECOUPLED_LAMBDA:-0.3}"
export OMNI5O_WEIGHT="${OMNI5O_WEIGHT:-0.3}"
export USE_JUDGE_FACTUALITY="${USE_JUDGE_FACTUALITY:-false}"
export USE_JUDGE_OVERALL="${USE_JUDGE_OVERALL:-false}"   # false = s_proc from rubric Yes/No only; true = old mean with the judge's own 0-1 score
export JUDGE_WORKERS="${JUDGE_WORKERS:-8}"

# Matched to AudioRubrics 7B (run_evolve_overthink.sh)
export TRAINING_DATASETS="${TRAINING_DATASETS:-AVQA}"
export REWARD_FUNCS="${REWARD_FUNCS:-accuracy format omni5o_judge overthinking}"
export ACC_WEIGHT="${ACC_WEIGHT:-0.9}"
export FORMAT_WEIGHT="${FORMAT_WEIGHT:-0.1}"
export OVERTHINK_WEIGHT="${OVERTHINK_WEIGHT:-0.05}"
export OVERTHINK_LMAX="${OVERTHINK_LMAX:-256}"

export DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-$WORK_DIR/configs/zero3.json}"
export ATTN_IMPL="${ATTN_IMPL:-sdpa}"
export BETA="${BETA:-0.01}"   # > 0 keeps frozen ref_model active for KL and Ch2 bottleneck decoding
export LEARNING_RATE="${LEARNING_RATE:-1e-6}"
export NUM_GENERATIONS="${NUM_GENERATIONS:-8}"
export GRAD_ACCUM="${GRAD_ACCUM:-2}"
export MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-4096}"
export MAX_COMPLETION_LENGTH="${MAX_COMPLETION_LENGTH:-500}"
export ROLLOUT_TEMPERATURE="${ROLLOUT_TEMPERATURE:-1.0}"
export ROLLOUT_TOP_P="${ROLLOUT_TOP_P:-0.95}"
export FREEZE_VISUAL="${FREEZE_VISUAL:-true}"
export FREEZE_AUDIO="${FREEZE_AUDIO:-false}"
export FREEZE_AUDIO_BACKBONE_ONLY="${FREEZE_AUDIO_BACKBONE_ONLY:-true}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export MASTER_PORT="${MASTER_PORT:-12490}"

WORK_ROOT="${WORK_ROOT:-$WORK_DIR/runs}"
RUN_NAME="${RUN_NAME:-omni5o_7b_slow_gemini31_400_seed${SEED}}"
LOG_PATH="${LOG_PATH:-$WORK_ROOT/$RUN_NAME}"
AVQA_TRAIN="${AVQA_TRAIN:-${DATA:-}}"
if [ -n "$AVQA_TRAIN" ]; then
  DATASETS_JSON="$LOG_PATH/datasets.json"
else
  DATASETS_JSON="${DATASETS_JSON:-$WORK_DIR/configs/datasets_audiorubrics.json}"
fi
QUESTION_RUBRICS_PATH="${QUESTION_RUBRICS_PATH:-$LOG_PATH/question_rubrics.jsonl}"
DRY="${DRY_RUN:-}"

if [ -z "$DRY" ]; then
  mkdir -p "$LOG_PATH"
  if [ -n "$AVQA_TRAIN" ]; then
    "$TRAIN_PY" - "$AVQA_TRAIN" "$DATASETS_JSON" <<'PY'
import json, sys
with open(sys.argv[2], "w") as f:
    json.dump({"AVQA": sys.argv[1], "task": sys.argv[1]}, f, indent=2)
PY
  fi
  PATCH_DST=$("$TRAIN_PY" -c "import transformers.models.qwen2_5_omni.modeling_qwen2_5_omni as m; print(m.__file__)" 2>/dev/null || true)
  if [ -n "$PATCH_DST" ] && ! cmp -s "$WORK_DIR/transformers/modeling_qwen2_5_omni.py" "$PATCH_DST"; then
    if [ "${VERIFY_MODEL_PATCH:-0}" = 1 ]; then
      echo "[OMNI5O] transformers patch mismatch at $PATCH_DST" >&2
      exit 1
    fi
    cp -f "$WORK_DIR/transformers/modeling_qwen2_5_omni.py" "$PATCH_DST"
  fi
fi

export PYTHONPATH="$WORK_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="$TRAIN_GPUS"

CMD=(
  torchrun --nproc_per_node="$NPROC" --nnodes=1 --node_rank=0
  --master_addr=127.0.0.1 --master_port="$MASTER_PORT"
  -m omni5o.grpo
  --output_dir "$LOG_PATH"
  --model_name_or_path "$MODEL_PATH"
  --datasets_json "$DATASETS_JSON"
  --training_datasets $TRAINING_DATASETS
  --deepspeed "$DEEPSPEED_CONFIG"
  --max_prompt_length "$MAX_PROMPT_LENGTH"
  --max_completion_length "$MAX_COMPLETION_LENGTH"
  --per_device_train_batch_size 1
  --gradient_accumulation_steps "$GRAD_ACCUM"
  --learning_rate "$LEARNING_RATE"
  --lr_scheduler_type "${LR_SCHEDULER:-constant}"
  --warmup_ratio "${WARMUP_RATIO:-0.0}"
  --bf16
  --logging_steps 1
  --gradient_checkpointing true
  --len_control false
  --attn_implementation "$ATTN_IMPL"
  --max_steps "$MAX_STEPS"
  --run_name "$RUN_NAME"
  --save_steps "$SAVE_STEPS"
  --seed "$SEED"
  --beta "$BETA"
  --max_grad_norm "${MAX_GRAD_NORM:-1.0}"
  --save_only_model true
  --report_to none
  --num_generations "$NUM_GENERATIONS"
  --reward_funcs $REWARD_FUNCS
  --stage1_acc_weight "$ACC_WEIGHT"
  --stage1_format_weight "$FORMAT_WEIGHT"
  --overthinking_weight "$OVERTHINK_WEIGHT"
  --overthinking_lmax "$OVERTHINK_LMAX"
  --omni5o_reward_weight "$OMNI5O_WEIGHT"
  --omni5o_enabled true
  --bottleneck_layer "$BOTTLENECK_LAYER"
  --qk_layers "$QK_LAYERS"
  --focus_keep_frac "$FOCUS_KEEP_FRAC"
  --k_sink "$K_SINK"
  --speech_probe_enabled "$SPEECH_PROBE_ENABLED"
  --audio_segments "$AUDIO_SEGMENTS"
  --judge_model "$JUDGE_MODEL"
  --judge_backend "$JUDGE_BACKEND"
  --judge_reasoning "$JUDGE_REASONING"
  --judge_workers "$JUDGE_WORKERS"
  --decoupled_lambda "$DECOUPLED_LAMBDA"
  --use_judge_factuality "$USE_JUDGE_FACTUALITY"
  --use_judge_overall "$USE_JUDGE_OVERALL"
  --question_rubrics_path "$QUESTION_RUBRICS_PATH"
  --rubric_top_k "$RUBRIC_TOP_K"
  --rubric_max_new "$RUBRIC_MAX_NEW"
  --rubric_system_prompt_path "$EVOLVING_SYSTEM_PROMPT_PATH"
  --adv_std_floor "${ADV_STD_FLOOR:-0.05}"
)

if [ -n "$DRY" ]; then
  printf '%q ' "${CMD[@]}"
  echo ""
  exit 0
fi

exec "${CMD[@]}" > "$LOG_PATH/train.log" 2>&1
