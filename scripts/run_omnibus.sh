#!/usr/bin/env bash
# AVQA-format training with periodic OMNIBUS updates. Inference uses the Student alone.
set -euo pipefail
: "${MODEL_PATH:?Set MODEL_PATH to the Qwen2.5-Omni model}"
: "${DATASETS_JSON:?Set DATASETS_JSON to the AVQA dataset map}"
: "${OUTPUT_DIR:?Choose a new OUTPUT_DIR or pass --resume_from_checkpoint}"
: "${OMNIBUS_JUDGE_URL:?Set the trusted multimodal chat completions URL}"
: "${RUBRIC_JUDGE_MODEL:?Set the served Judge model name}"
root="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
export USE_VLLM=0 USE_THINKER=0
exec torchrun --standalone --nproc_per_node="${NPROC:-1}" -m omni_r1.grpo \
  --model_name_or_path "$MODEL_PATH" --datasets_json "$DATASETS_JSON" --training_datasets AVQA \
  --output_dir "$OUTPUT_DIR" --reward_funcs accuracy format --len_control false --use_sr1 false \
  --rubric_judge_model "$RUBRIC_JUDGE_MODEL" --omnibus_interval "${OMNIBUS_INTERVAL:-50}" \
  --per_device_train_batch_size 1 --num_generations 4 --gradient_checkpointing true \
  --max_prompt_length 4096 --max_completion_length 256 --remove_unused_columns false \
  --learning_rate 1e-6 --beta 0.04 --bf16 --attn_implementation sdpa \
  --logging_steps 1 --save_steps 50 --report_to none "$@"
