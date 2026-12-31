#!/bin/bash
# Single-principle Multimodal Negative-Rubric RL launcher (`heard-negative-rubric`).
#
# Principle: "Mishearing is allowed, but saying what wasn't heard is forbidden."
# Pipeline:
#   1. Generate G=8 rollouts per question.
#   2. Question-free K-swap-max clause tagging ([HEARD]/[NOT_HEARD], default K=4).
#   3. ONE single Judge call per question -> 0..3 quote-verified negative rubrics
#      + 1 fixed evidence-support rubric (no --rubric_path needed!).
#   4. Reward: R = 1.0 * accuracy - 0.5 * (n_violated / (1 + n_active_neg)).
#
# Backends:
#   - Local 30B-Omni / vLLM (OpenAI-compatible):
#       JUDGE_BACKEND=openai OPENAI_BASE_URL=http://127.0.0.1:8000/v1 \
#       RUBRIC_JUDGE_MODEL=Qwen3-Omni-30B-A3B-Instruct \
#       JUDGE_MAX_TOKENS=8192 JUDGE_DISABLE_THINKING=false \
#       bash scripts/run_heard_rubric.sh
#   - Gemini API:
#       GEMINI_API_KEY=... bash scripts/run_heard_rubric.sh
#   - Dry run:
#       DRY_RUN=1 GEMINI_API_KEY=dummy bash scripts/run_heard_rubric.sh
set -e
export PYTHONUTF8=1
export LC_ALL=C.UTF-8
export FREEZE_VISUAL=${FREEZE_VISUAL:-true}
export FREEZE_AUDIO=${FREEZE_AUDIO:-false}
export FREEZE_AUDIO_BACKBONE_ONLY=${FREEZE_AUDIO_BACKBONE_ONLY:-true}
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}

export WORK_DIR=$(cd "$(dirname "$0")/.." && pwd)
cd "$WORK_DIR/src"
export DEBUG_MODE=false LOG_MODE=true WANDB_MODE=offline WANDB_START_METHOD=thread SWANLAB_MODE=offline PLOG=false
export USE_VLLM=0 USE_LOCAL_SAM=0

export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
NVIDIA_BASE="/opt/venv/lib/python3.11/site-packages/nvidia"
if [ -d "$NVIDIA_BASE" ]; then
  export LD_LIBRARY_PATH="$(find "$NVIDIA_BASE" -name lib -type d | paste -sd:):${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}"
fi
export DS_SKIP_CUDA_CHECK=1
unset TORCH_CUDA_ARCH_LIST

export JUDGE_BACKEND="${JUDGE_BACKEND:-gemini}"
export JUDGE_MAX_TOKENS="${JUDGE_MAX_TOKENS:-8192}"
export JUDGE_DISABLE_THINKING="${JUDGE_DISABLE_THINKING:-false}"
export JUDGE_TIMEOUT="${JUDGE_TIMEOUT:-120}"
DRY="${DRY_RUN:-}"

if [ -z "$DRY" ]; then
  PATCH_DST=$(python -c "import transformers.models.qwen2_5_omni.modeling_qwen2_5_omni as m; print(m.__file__)" 2>/dev/null || true)
  [ -n "$PATCH_DST" ] && cp -f "$WORK_DIR/transformers/modeling_qwen2_5_omni.py" "$PATCH_DST" && echo "patched modeling -> $PATCH_DST"

  if [ "$JUDGE_BACKEND" = "openai" ]; then
    export OPENAI_BASE_URL="${OPENAI_BASE_URL:-${JUDGE_BASE_URL:-http://127.0.0.1:8000/v1}}"
    export OPENAI_API_KEY="${OPENAI_API_KEY:-${JUDGE_API_KEY:-EMPTY}}"
  elif [ "$JUDGE_BACKEND" = "gemini" ]; then
    : "${GEMINI_API_KEY:=${GEMINI_API_KEYS%%,*}}"
    : "${GEMINI_API_KEY:?Set GEMINI_API_KEY or GEMINI_API_KEYS (or set JUDGE_BACKEND=openai)}"
  fi
fi

MODEL_PATH="${MODEL_PATH:-/tmp/Qwen2.5-Omni-7B}"
NPROC="${NPROC:-4}"
MAX_STEPS="${MAX_STEPS:-400}"
SAVE_STEPS="${SAVE_STEPS:-100}"
RUN_NAME="${RUN_NAME:-heard_negative_rubric_7b}"
export LOG_PATH="${LOG_PATH:-train_logs/${RUN_NAME}}"
export TRAIN_PATH="${TRAIN_PATH:-${WORK_DIR}/${LOG_PATH}}"
if [ -z "$DRY" ]; then
  mkdir -p "$TRAIN_PATH"
fi

BETA="${BETA:-0.01}"
RUBRIC_JUDGE_MODEL="${RUBRIC_JUDGE_MODEL:-gemini-3.1-pro-preview}"
RUBRIC_JUDGE_REASONING="${RUBRIC_JUDGE_REASONING:-low}"

CMD=(
  torchrun --nproc_per_node=${NPROC} --nnodes=1 --node_rank=0
    --master_addr=127.0.0.1 --master_port=${MASTER_PORT:-12469}
    -m omni_r1.grpo
    --output_dir "$TRAIN_PATH"
    --model_name_or_path "$MODEL_PATH"
    --datasets_json "${DATASETS_JSON:-datasets_evolve.json}"
    --training_datasets ${TRAINING_DATASETS:-AVQA}
    --deepspeed "${DEEPSPEED_CONFIG:-local_scripts/zero3.json}"
    --max_prompt_length 4096
    --max_completion_length "${MAX_COMPLETION_LENGTH:-500}"
    --per_device_train_batch_size 1
    --gradient_accumulation_steps "${GRAD_ACCUM:-2}"
    --learning_rate "${LEARNING_RATE:-1e-6}"
    --lr_scheduler_type "constant"
    --bf16
    --logging_steps 1
    --gradient_checkpointing true
    --len_control false
    --attn_implementation "${ATTN_IMPL:-flash_attention_2}"
    --max_steps ${MAX_STEPS}
    --run_name "$RUN_NAME"
    --save_steps ${SAVE_STEPS}
    --beta "$BETA"
    --alpha_k 0.0 --alpha_a 1.0 --alpha_g 0.0
    --max_grad_norm 1.0
    --save_only_model true
    --report_to none
    --num_generations "${NUM_GENERATIONS:-8}"
    --reward_funcs ${REWARD_FUNCS:-accuracy heard_rubric}
    --use_sr1 false
    --stage1_acc_weight "${ACC_WEIGHT:-1.0}"
    --rubric_judge_model "$RUBRIC_JUDGE_MODEL"
    --rubric_judge_reasoning "$RUBRIC_JUDGE_REASONING"
    --rubric_weight "${RUBRIC_WEIGHT:-0.5}"
    --evolving_max_new "${MAX_NEG_RUBRICS:-3}"
    --heard_swap_k "${HEARD_SWAP_K:-4}"
)

if [ -n "${EXTRA_ARGS:-}" ]; then
  # shellcheck disable=SC2206
  CMD+=(${EXTRA_ARGS})
fi

if [ -n "$DRY" ]; then
  printf '%q ' "${CMD[@]}"
  printf '\n'
  exit 0
fi

"${CMD[@]}"
