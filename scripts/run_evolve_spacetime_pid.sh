#!/bin/bash
# AudioRubrics + spacetime-pid (Paradigm I) mid-layer latent readouts launcher.
#
# Built on AudioRubrics's fast Call-1 (new_rubrics + judgments) + lean Call-2 (weights)
# + static-fallback pipeline, augmented with reference-only PID-inspired mid-layer
# latent readouts decoded on frozen ref_model.
#
# Backends:
#   - Default (Gemini API):
#       GEMINI_API_KEY=... bash scripts/run_evolve_spacetime_pid.sh
#   - Local 30B-Omni / vLLM (OpenAI-compatible):
#       JUDGE_BACKEND=openai OPENAI_BASE_URL=http://127.0.0.1:8000/v1 \
#       RUBRIC_JUDGE_MODEL=Qwen3-Omni-30B-A3B-Instruct \
#       JUDGE_MAX_TOKENS=8192 JUDGE_DISABLE_THINKING=false \
#       bash scripts/run_evolve_spacetime_pid.sh
#     Start vLLM with --max-model-len 32768: the prompt plus JUDGE_MAX_TOKENS must fit in it.
#   - Dry run (print command without launching):
#       DRY_RUN=1 GEMINI_API_KEY=dummy bash scripts/run_evolve_spacetime_pid.sh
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
# Seconds to wait for one judge request (1.5x for Call 1); a request that times out is not sent again.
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
MAX_STEPS="${MAX_STEPS:-1000}"
SAVE_STEPS="${SAVE_STEPS:-200}"
RUN_NAME="${RUN_NAME:-evolve_spacetime_pid_7b}"
export LOG_PATH="${LOG_PATH:-train_logs/${RUN_NAME}}"
export TRAIN_PATH="${TRAIN_PATH:-${WORK_DIR}/${LOG_PATH}}"
if [ -z "$DRY" ]; then
  mkdir -p "$TRAIN_PATH"
fi

# spacetime-pid settings (default Form II: 'rollout_spans'; optional ablation: 'legacy_text')
SPACETIME_PID_MODE="${SPACETIME_PID_MODE:-rollout_spans}"
BOTTLENECK_LAYER="${BOTTLENECK_LAYER:--1}"
QK_LAYERS="${QK_LAYERS:-}"
FOCUS_KEEP_FRAC="${FOCUS_KEEP_FRAC:-0.35}"
K_SINK="${K_SINK:-2}"
SPEECH_PROBE_ENABLED="${SPEECH_PROBE_ENABLED:-true}"
BOTTLENECK_MAX_TOKENS="${BOTTLENECK_MAX_TOKENS:-40}"
AUDIO_SEGMENTS="${AUDIO_SEGMENTS:-3}"

# Keep beta > 0 so frozen ref_model stays active for KL and spacetime-pid bottleneck decoding
BETA="${BETA:-0.01}"
RUBRIC_JUDGE_MODEL="${RUBRIC_JUDGE_MODEL:-gemini-3.1-pro-preview}"
RUBRIC_JUDGE_REASONING="${RUBRIC_JUDGE_REASONING:-low}"
RUBRIC_PATH="${RUBRIC_PATH:-/rubrics/rubrics_avqa_train.jsonl}"

CMD=(
  torchrun --nproc_per_node=${NPROC} --nnodes=1 --node_rank=0
    --master_addr=127.0.0.1 --master_port=${MASTER_PORT:-12468}
    -m omni_r1.grpo
    --output_dir "$TRAIN_PATH"
    --model_name_or_path "$MODEL_PATH"
    --datasets_json "${DATASETS_JSON:-datasets_evolve.json}"
    --training_datasets ${TRAINING_DATASETS:-AVQA}
    --deepspeed "${DEEPSPEED_CONFIG:-local_scripts/zero3.json}"
    --max_prompt_length 4096
    --max_completion_length 500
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
    --reward_funcs ${REWARD_FUNCS:-accuracy format evolving_rubric overthinking}
    --use_sr1 false
    --stage1_acc_weight 0.9
    --stage1_format_weight 0.1
    --rubric_path "$RUBRIC_PATH"
    --rubric_judge_model "$RUBRIC_JUDGE_MODEL"
    --rubric_judge_reasoning "$RUBRIC_JUDGE_REASONING"
    --rubric_weight "${RUBRIC_WEIGHT:-0.5}"
    --rubric_neutral 0.5
    --use_evolving_rubric true
    --evolving_topk "${EVOLVING_TOPK:-5}"
    --evolving_max_new "${EVOLVING_MAX_NEW:-3}"
    --evolving_system_prompt_path "${EVOLVING_SYSTEM_PROMPT_PATH:-${WORK_DIR}/data/evolving_rubric_system_prompt.md}"
    --evolving_uniform_weights "${EVOLVING_UNIFORM_WEIGHTS:-false}"
    --evolving_call_every "${EVOLVING_CALL_EVERY:-1}"
    --overthinking_weight "${OVERTHINK_WEIGHT:-0.15}"
    --overthinking_lmax "${OVERTHINK_LMAX:-256}"
    --use_spacetime_pid true
    --spacetime_pid_mode "$SPACETIME_PID_MODE"
    --bottleneck_layer "$BOTTLENECK_LAYER"
    --qk_layers "$QK_LAYERS"
    --focus_keep_frac "$FOCUS_KEEP_FRAC"
    --k_sink "$K_SINK"
    --speech_probe_enabled "$SPEECH_PROBE_ENABLED"
    --bottleneck_max_tokens "$BOTTLENECK_MAX_TOKENS"
    --audio_segments "$AUDIO_SEGMENTS"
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
