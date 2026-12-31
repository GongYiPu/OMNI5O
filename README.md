<h1 align="center">
  Reinforcement Learning with Evolving Rubrics as Rewards for Audio Reasoning
</h1>

<p align="center">
  📄 <a href="https://arxiv.org/abs/2608.02831"><strong>Paper</strong></a> |
  🤗 <a href="https://huggingface.co/umd-zhou-lab/AudioRubrics"><strong>Model</strong></a> |
  🤗 <a href="https://huggingface.co/datasets/umd-zhou-lab/AVQA-Audio-Rubrics"><strong>Rubric Dataset</strong></a> |
  🤗 <a href="https://huggingface.co/spaces/umd-zhou-lab/audio-rubrics"><strong>Demo</strong></a>
</p>

<p align="center">
  <a href="https://yu-fangxu.github.io/">Fangxu Yu</a><sup>1</sup>,
  <a href="https://ft2023.github.io/taofeng.github.io/">Tao Feng</a><sup>2</sup>,
  <a href="https://zhishanq.github.io/">Dehai Min</a><sup>3</sup>,
  <a href="https://zinanlin.me/">Zinan Lin</a><sup>4</sup>,
  <a href="https://www.microsoft.com/en-us/research/people/weijiaxu/">Weijia Xu</a><sup>4</sup>
  <br>
  <a href="https://cs.uic.edu/profiles/philip-yu/">Philip S. Yu</a><sup>3</sup>,
  <a href="https://siebelschool.illinois.edu/about/people/all-faculty/geliu">Ge Liu</a><sup>2</sup>,
  <a href="https://tianyizhou.github.io/">Tianyi Zhou</a><sup>5</sup>,
</p>

<p align="center">
  <sup>1</sup>University of Maryland, College Park &nbsp;
  <sup>2</sup>University of Illinois Urbana-Champaign &nbsp;
  <sup>3</sup>University of Illinois Chicago &nbsp;
  <sup>4</sup>Microsoft Research &nbsp;
  <sup>5</sup>Mohamed Bin Zayed University of Artificial Intelligence
</p>

<img src="assets/overview.png" width="100%" />

## ✨ Branch: `heard-negative-rubric`

Single-principle multimodal negative-rubric RL (**"可以听错，但没听到的不能说"** — *Mishearing is allowed, but saying what wasn't heard is forbidden*):

1. **Generate**: Sample `G=8` rollouts per question (unchanged).
2. **Tag Clauses (`4swap_max`, Question-Free)**: Split each rollout's `<think>` into clauses and score them under a neutral media-only prefix KV cache (`[<MEDIA>, "Describe ..."]`, **zero question, zero options**):
   $$\text{heard}(c) := \ell(c \mid M) > \max_{k=1..K} \ell(c \mid M'_k) \quad (K = 4)$$
   Zero magic threshold hyperparameter: under null exchangeability (pure fabrication / logical filler), false-`HEARD` probability is strictly $1/(K+1)=20\%$.
   - **Gate-1 Sanity Check (`N=300` AVQA 4-choice sound-name questions, `Qwen2.5-Omni-7B`, random = `25.00%`)**:
     - Raw $\log P(c\mid M)$: `43.00%` | No-audio contrast: `47.33%` | 1-swap clause contrast: `59.00%` | 3-swap mean: `61.00%` | **4-swap mean: `63.67%` (2.55× random)**.
     - `4swap_max` binary calibration: True Sound $\to$ `HEARD` **`78.0%`**, Near Distractor $\to$ `HEARD` **`39.6%`**, Unrelated Fabrication $\to$ `HEARD` **`22.3%`** (**`77.7%` caught as `NOT_HEARD`**), Logic Filler $\to$ `HEARD` **`17.3%`**.
3. **Write Rubrics & Score (1 Single Judge Call per Question)**: Judge perceives raw media `M` + reads `T1..T8` with binary `[HEARD]`/`[NOT_HEARD]` (or `[SEEN]`/`[PERCEIVED]`) tags as reference only. Writes `0..3` negative rubrics **only** for affirmative perceptual claims that are `[NOT_HEARD]` AND absent from `M` (forgiving `[HEARD]` mishearings, exclusions, and pure deductions). Every violation requires a **verbatim quote verified in Python**.
4. **Reward**: No `--rubric_path`, no `format` / `overthinking` clutter:
   $$R_r = R_{\text{acc}, r} - 0.5 \cdot \frac{\text{violated\_fixed}_r + \sum_j \text{verified\_neg}_{j,r}}{1 + N_{\text{active\_neg}}}$$

### Quick Commands

```bash
# Gate 2: A/B/C rubric comparison (no_tags vs true_tags vs shuffled_tags) on real 30B-Omni Judge
JUDGE_BACKEND=openai OPENAI_BASE_URL=http://127.0.0.1:8000/v1 \
  RUBRIC_JUDGE_MODEL=Qwen3-Omni-30B-A3B-Instruct \
  JUDGE_MAX_TOKENS=8192 JUDGE_DISABLE_THINKING=false \
  python3 scripts/verify_gate2_heard_rubrics.py \
    --model_path /path/to/Qwen2.5-Omni-7B \
    --dataset_json /path/to/avqa/train.json \
    --num_samples 24 --target_all_correct 12 \
    --heard_swap_k 4 --out_dir train_logs/gate2_heard_rubric

# Gate 3: Training (no --rubric_path required)
JUDGE_BACKEND=openai OPENAI_BASE_URL=http://127.0.0.1:8000/v1 \
  RUBRIC_JUDGE_MODEL=Qwen3-Omni-30B-A3B-Instruct \
  JUDGE_MAX_TOKENS=8192 JUDGE_DISABLE_THINKING=false \
  MODEL_PATH=/path/to/Qwen2.5-Omni-7B \
  bash scripts/run_heard_rubric.sh

# Evaluate Accuracy + Fabrication Rate (编造率)
JUDGE_BACKEND=openai OPENAI_BASE_URL=http://127.0.0.1:8000/v1 \
  RUBRIC_JUDGE_MODEL=Qwen3-Omni-30B-A3B-Instruct \
  python3 scripts/eval/eval_fabrication_rate.py \
    --model_path /path/to/checkpoint \
    --dataset_json /path/to/eval.jsonl \
    --out_dir train_logs/eval_fabrication
```

---

## ✨ Branch: `spacetime-pid-based-on-AudioRubric`

This branch starts from the clean **AudioRubrics** codebase (`evolving_rubric_reward`: fast Call 1 returning `new_rubrics + judgments` + lean Call 2 returning scalar weights + static fallback) and defaults `--use_spacetime_pid true` to **Token-Level Conditional PMI Attribution (`--spacetime_pid_mode cpmi`)** — a single-equation, zero-module white-box attribution signal passed to the Judge header `T1..T8`:

$$\text{PMI}_M(y_{i,t}) = \log P_\theta(y_{i,t} \mid x, M, y_{<t}) - \log P_\theta(y_{i,t} \mid x_{\setminus M}, y_{<t})$$

Inspired by **M3ID** (CVPR 2024, null-media mutual-information contrast), **MIRAGE CTI** (EMNLP 2024, context-sensitive token identification), **VPPO / PAPO** (log-prob gap for sparse perception-critical tokens), and **hybrid white-box + black-box judging** (*Gaming the Judge* / *Beyond the Surface*), `cpmi` directly shows the Judge *which* words inside each rollout were triggered by perceiving the media versus text priors, while reminding the Judge that `+` PMI proves *sensitivity*, NOT *accuracy*.

### What Is Added
- **Default: Token-Level C-PMI (`--spacetime_pid_mode cpmi`) in `src/omni_r1/bottleneck.py` & `src/omni_r1/trainer/grpo_trainer.py`**:
  - **Zero extra clean forward & zero `generate()` calls**: reuses `per_token_logps` from the main training forward and adds only **one short text-only `no_grad` forward** (`x_{\setminus M}` drops media tokens/BOS/EOS and skips audio/vision encoders; `~284 ms` for all `G=8` rollouts on `Qwen2.5-Omni-7B`).
  - **Length-neutral scoring**: merges subword pieces inside `<think>`, strips XML tags / digits / closed-class boilerplate, reports `cue_pmi` (mean top-5 positive content-word PMI + group rank `#R/G`), `media-grounded cues`, and `prior-only drift` words.
  - Injects each rollout's tag onto its own `--- T{i} [...] ---` header in Call 1 (Call 2 stays lean) and runs `has_telemetry_leakage` to drop any Judge-authored rubric referencing PMI/telemetry terms.
- **Controlled Ablation Modes**:
  - `--spacetime_pid_mode rollout_spans`: Form II causal `<think> → media` attention spans + reliance (retained for ablation; empirical audit on `Qwen2.5-Omni-7B` showed 94% `diffuse`, $1/\text{len}$ bias, and `0.976` span homogenization).
  - `--spacetime_pid_mode legacy_text`: Paradigm I prompt-level `L_mid` hidden-state decoding (`z_all`, `audio_timeline`, `z_focus`, `z_v`, `z_a`, `z_speech`) on frozen `ref_model`.
- **Real-training-aligned verification script (`scripts/verify_form2_transferable.py`)**:
  - Evaluates `A0_baseline` vs `A2_form2` (`cpmi` default or `rollout_spans`) vs `A3_shuffled` (and optional `A1_legacy_text`) on real `Qwen2.5-Omni-7B` `G=8` rollouts and the real Judge endpoint using exact production `_evolve_one_prompt`, checking 4 objective gates (`zero_disc_rate`, zero raw telemetry leak, within-group correlation with independent mel-floor muted counterfactual top-5 `<think>` token gain, and extraction latency `< 500 ms`).
- **Local `30B-Omni` / vLLM (`JUDGE_BACKEND=openai`) hardening**:
  - Explicit `max_tokens=8192` (`JUDGE_MAX_TOKENS`; start vLLM with `--max-model-len 32768`), optional `JUDGE_DISABLE_THINKING=true`, `<think>...</think>` stripping before JSON parsing, temperature escalation across retries `(0.0, 0.2, 0.4, 0.6)`, and no resend on timeout (`JUDGE_TIMEOUT=120`, 1.5x for Call 1).
- **Default reward weights**: `(accuracy=0.9, format=0.1, evolving_rubric=0.5, overthinking=0.15)`.

### Quick Launch

```bash
# 1. Recommended gate: verify C-PMI on real Student + real Judge BEFORE full training
JUDGE_BACKEND=openai OPENAI_BASE_URL=http://127.0.0.1:8000/v1 \
  RUBRIC_JUDGE_MODEL=Qwen3-Omni-30B-A3B-Instruct \
  python3 scripts/verify_form2_transferable.py \
    --model_path /path/to/Qwen2.5-Omni-7B \
    --dataset_json /path/to/avqa/train_with_rubrics.json \
    --rubric_path /path/to/rubrics_avqa_train.jsonl \
    --spacetime_pid_mode cpmi \
    --num_samples 24 --target_all_correct 12 \
    --out_dir train_logs/verify_cpmi

# 2. Training (default: --spacetime_pid_mode cpmi)
JUDGE_BACKEND=openai OPENAI_BASE_URL=http://127.0.0.1:8000/v1 \
  RUBRIC_JUDGE_MODEL=Qwen3-Omni-30B-A3B-Instruct \
  JUDGE_MAX_TOKENS=8192 JUDGE_DISABLE_THINKING=false \
  bash scripts/run_evolve_spacetime_pid.sh

# Gemini API
GEMINI_API_KEY=... bash scripts/run_evolve_spacetime_pid.sh
```

---

## 🔥 Overview

**AudioRubrics** is a reinforcement learning framework that supervises audio reasoning with **self-evolving, audio-grounded rubric rewards**.

Outcome-based rewards supervise only the final answer and let the model reach it without genuinely attending to the audio, whereas existing process-based rewards rely on coarse, hand-crafted, and fixed criteria that neither adapt to each question nor stay grounded in the acoustic evidence. AudioRubrics synthesizes per-sample rubrics **from the raw waveform** and, conditioned on the model's own rollouts, **regenerates and reweights criteria each group** to keep supplying signal exactly where an outcome-only reward is flat: a judge evaluates every rubric on the rollout group, a variance filter prunes non-discriminative criteria, and new criteria (with positive/negative polarity) are distilled from the model's current failure modes. The rubric score is combined with the accuracy reward and a linear **overthinking penalty** for GRPO optimization:

$$R = R_{\text{outcome}} + \gamma \cdot R_{\text{rubric}} + \delta \cdot R_{\text{overthinking}}$$

## 🚀 Key Features

- 🎧 **Audio-grounded rubrics**: every criterion is generated from the raw waveform rather than a transcript, so the reward verifies that the reasoning is anchored in acoustic evidence actually present in the clip.
- 🔄 **Self-evolving supervision**: rubrics are regenerated and reweighted from the model's own rollouts each group, so the evaluation standard keeps rising as the policy improves instead of saturating like a fixed criterion.
- ⚖️ **Stable reasoning length**: the overthinking penalty counterbalances the rubric reward, converging to a stable reasoning length that avoids both degenerate collapse (outcome-only GRPO) and runaway verbosity (rubric-only).

## 🖥️ Installation

```bash
conda create -n audiorubrics python=3.11 -y
conda activate audiorubrics
bash setup.sh            # or: pip install -r requirements.txt
```

Training requires flash-attention-2 and DeepSpeed (ZeRO-3 config in `src/local_scripts/zero3.json`). The file `transformers/modeling_qwen2_5_omni.py` is a small runtime patch for pure-audio inputs; the training script copies it over the installed `transformers` package automatically.

## 📥 Download the Data

Training data is drawn from [AVQA](https://huggingface.co/datasets/gijs/avqa-processed): audio is extracted from the videos and audio–text pairs are constructed by replacing "video" with "audio" in the questions, yielding 40k training samples. Two files are needed (see `data/avqa/README.md` for the exact formats):

```
data/avqa/train_with_rubrics.json    # training samples (question / answer / audio path)
rubrics_avqa_train.jsonl             # 5 weighted static rubrics per sample, generated from the raw waveform
```

The full static-rubric annotation set (40,380 samples) is available at [umd-zhou-lab/AVQA-Audio-Rubrics](https://huggingface.co/datasets/umd-zhou-lab/AVQA-Audio-Rubrics). The rubric-generator / judge prompt is in `data/evolving_rubric_system_prompt.md`, and `data/sample_logs/` contains a sample of the per-step rubric-evolution logs (which rubrics were generated, kept, judged, and reweighted at each step).

## OMNIBUS

OMNIBUS fits one linear probe per dynamic criterion on the Student's own reasoning. Validated probes supply a differentiable auxiliary loss during training. See the [method, configuration and validation notes](docs/OMNIBUS/README.md) and [training script](scripts/run_omnibus.sh). The existing AudioRubrics entry point keeps OMNIBUS disabled.

## 🎯 Train AudioRubrics

Set your judge API key, point the script at the base model and the rubric file, then launch:

```bash
export GEMINI_API_KEY=...           # judge / rubric-generator API key (or GEMINI_API_KEYS=key1,key2)
MODEL_PATH=/path/to/Qwen2.5-Omni-7B \
RUBRIC_PATH=/path/to/rubrics_avqa_train.jsonl \
RUBRIC_WEIGHT=0.5 OVERTHINK_WEIGHT=0.15 MAX_STEPS=400 \
bash scripts/run_evolve_overthink.sh
```

Useful options:

```bash
NPROC=4                              # number of GPUs
RUBRIC_JUDGE_MODEL=gemini-3.1-pro-preview
JUDGE_BACKEND=trapi                  # switch the judge to any Azure-OpenAI-compatible endpoint
                                     # (with TRAPI_ENDPOINT / TRAPI_TOKEN_FILE)
```

After training, merge the thinker checkpoint back into a full Omni model for serving:

```bash
python scripts/merge_thinker_to_full.py --ckpt_dir <checkpoint> --orig_dir <base_model> --out_dir <merged>
```

## 📊 Evaluation

AudioRubrics is evaluated on [MMAU Test-mini](https://sakshi113.github.io/mmau_homepage/), [MMAR](https://github.com/ddlBoJack/MMAR), and [MMSU](https://huggingface.co/datasets/ddwang2000/MMSU). Serve the merged model with [vLLM](https://github.com/vllm-project/vllm), generate answers, then score:

```bash
vllm serve <merged_model> --served-model-name omni --trust-remote-code \
  --max-model-len 8192 --limit-mm-per-prompt '{"audio":1}'
python scripts/eval/generate_answers_vllm.py --base_url http://localhost:8000/v1 --model omni \
  --input <benchmark.jsonl> --audio_dir <audio_dir> --output <pred.jsonl> --max_new_tokens 768
python scripts/eval/evaluation.py --input <pred.jsonl>
```

`scripts/eval/eval_ckpts_3benchmarks.sh` automates this loop over checkpoints for all three benchmarks.

## 🖼️ Image & Video Tasks

The same reward (outcome + evolving rubric + overthinking) also trains on **image** and **video** multiple-choice QA. The modality is decided per sample, so audio, image and video datasets can be mixed in one run.

**Data.** Any AVQA-style JSON works. The modality comes from a `modality` field or from whichever of `audio_path` / `image_path` / `video_path` is present:

```json
{"id": "img-000001", "image_path": "images/000001.jpg", "question": "How many cups are on the table?\nA. 2\nB. 3\nC. 4\nD. 5", "answer": "B", "solution": "<answer>B</answer>"}
{"id": "vid-000001", "video_path": "videos/000001.mp4", "use_audio_in_video": false, "question": "...", "answer": "C", "solution": "<answer>C</answer>"}
```

Set `"use_audio_in_video": true` on a video to also feed its own audio track (audio-visual QA). [Video-R1-260k](https://github.com/tulerfeng/Video-R1) (mixed image/video; multiple-choice, numerical, OCR, free-form and regression questions) loads directly under the dataset name `VideoR1`. List dataset names and paths in `src/datasets_evolve.json`. The per-sample vision budget follows Video-R1's training setting. You can change it with `IMAGE_MAX_PIXELS` (default 512·28·28), `VIDEO_FRAME_MAX_PIXELS` (128·28·28) and `VIDEO_MAX_FRAMES` (16).

**Static rubrics.** This script generates 5 weighted rubrics per sample, using the same judge and the same five categories as the AVQA rubrics: evidence grounding, cross-cue verification, reasoning clarity, reasoning focus, and domain-specific techniques. It writes the JSONL that `RUBRIC_PATH` expects (`{id, modality, media_path, rubric: {question_domain, rubrics: [{category, criterion, weight}] × 5}}`):

```bash
python scripts/generate_static_rubrics.py --datasets_json src/datasets_evolve.json \
  --dataset ImageQA --output rubrics_imageqa_train.jsonl --model gemini-3.1-pro-preview
```

**Evolving rubrics.** The rubric generator uses `data/evolving_rubric_system_prompt_image.md` or `..._video.md`, which sit next to the audio prompt and are picked up automatically. The judge sees images as `image_url` parts. Videos are sent as `JUDGE_VIDEO_FRAMES` (default 8) timestamped frames, plus the audio track when `use_audio_in_video` is set, because chat-completions endpoints take no raw video. Use a vision-capable judge.

**Train.** `RUBRIC_PATH` is one JSONL, so concatenate the per-dataset rubric files:

```bash
cat rubrics_avqa_train.jsonl rubrics_imageqa_train.jsonl rubrics_videoqa_train.jsonl > rubrics_all.jsonl
TRAINING_DATASETS="AVQA ImageQA VideoQA" RUBRIC_PATH=$PWD/rubrics_all.jsonl \
MODEL_PATH=/path/to/Qwen2.5-Omni-7B bash scripts/run_evolve_overthink.sh   # FREEZE_VISUAL=false also tunes the vision encoder
```

**Evaluate.** Serve with `--limit-mm-per-prompt '{"image":1}'` (or `'{"video":1}'`), then run `generate_answers_vllm.py --modality image --media_dir <dir> ...` and `evaluation.py` as above.

Design references: the image/video rubric dimensions follow [V-Rubrics](https://github.com/shulin16/v-rubrics) (visual faithfulness and reasoning consistency, with "pitfall" negatives) and [AutoRubric-R1V](https://github.com/Jill0001/AutoRubric-R1V) (binary per-criterion judging added to the outcome reward). The video rubrics add temporal-evidence and claim-level checks in the spirit of recent video rubric-reward work. The data format, prompts and frame budget follow [Video-R1](https://github.com/tulerfeng/Video-R1), and `--use_sr1` is the [Vision-SR1](https://github.com/zli12321/Vision-SR1) description → text-only stage-2 rollout.

## 🧾 Teacher-API Rubric (evidence-grounded, nothing trained but the policy)

An alternative rubric reward, `teacher_rubric` (`src/omni_r1/teacher_rubric.py`). A frozen teacher API judges **one criterion per call** and returns strict JSON (`verdict / score / evidence_ids / answer_span / reason`). Each call sees the full media (M0), the question, the rollout's full response and the rollout's **evidence cards**: the segments or regions the policy itself attended to while it read the question and wrote that response. Every `--teacher_update_interval` steps a **Teacher-Editor** proposes structured edits (`ADD / EDIT / SPLIT / MERGE / DELETE / REWEIGHT`) to the sample's checklist. A **Validator** then checks each edit: atomic, decidable, grounded, non-duplicate, and not restating the answer. It also probes new criteria on the rollout group (zero variance → rejected), and accepts the update only if coverage and discrimination do not drop and redundancy does not rise. Accepted edits become a new version in a per-sample **RubricMemory** (append-only JSONL in `<output_dir>/rubric_memory/`). R_rub = Σ w_k s_k: negative criteria are flipped, and abstentions score neutral. It is summed with the accuracy, format and overthinking rewards as before.

1. **Evidence cards from the policy** (`--policy_evidence true`). After each generation step the trainer runs the policy once more on every rollout (no grad, parameters already gathered for generation, stopping after the last selected layer) and reads the post-RoPE, GQA-aware Q/K of `--policy_evidence_layers` (default 10 12 14 16). `E = A_mm·A_mr`, where r is the question tokens plus that rollout's reasoning tokens (the inside of `<think> ... </think>`). So every rollout gets its own cards, and the cards follow the policy as it trains. `--policy_evidence_norm block` (default) softmaxes A_mm and A_mr each over its own block and weights each media token by `max_j E`; `joint` takes them as slices of one softmax over the media-visible and r keys and uses `Σ_j E`. After removing attention sinks (massive residual norm), the weights are resolved into image regions, video segments and audio segments, each with mass, peak, entropy, head agreement and confidence. The judge gets each card's clip, crop or frames cut from the media. The training log prints the spans per rollout (`[policy-evidence] r1=[2.3-4.1s,...]`), and `teacher_rubric_log.jsonl` stores them as `policy_cards`. Requires `per_device_train_batch_size 1`.

   Two fixed **grounding criteria** read the cards, weighted `--teacher_grounding_weight` each (default 0.2; the static checklist weights sum to 1; 0 turns them off). G1: the attended segments contain the evidence that decides the question. G2: the perceptual claims the answer relies on are present in the attended segments. They are not part of the editable checklist.

   Offline cards remain available through `--evidence_path` (frozen Qwen2.5-Omni, r = the question only, built once per dataset). They are shared by all rollouts and used only when a rollout has no policy cards:
   ```bash
   python scripts/build_evidence_cards.py --model_path /path/to/Qwen2.5-Omni-7B --datasets_json src/datasets_evolve.json \
     --dataset AVQA --output evidence_avqa.jsonl --media_dir evidence_media/avqa
   ```
2. **Train** (static rubrics as version 0, from the released file or `scripts/generate_static_rubrics.py`):
   ```bash
   REWARD_FUNCS="accuracy format teacher_rubric overthinking" \
   EXTRA_ARGS="--policy_evidence true --teacher_update_interval 100 --teacher_evidence_mode cards+full" \
   RUBRIC_PATH=/path/to/rubrics_avqa_train.jsonl MODEL_PATH=/path/to/Qwen2.5-Omni-7B bash scripts/run_evolve_overthink.sh
   ```
3. **Evaluate / best-of-n selection** (API only, no GPU): `python scripts/teacher_rubric_eval.py --dataset AVQA --rubric_path ... --evidence_path ... --answers candidates.jsonl --output scored.jsonl [--memory_dir <run>/rubric_memory]`.
4. **Tests**: `python -m unittest discover -s tests -v` (the attention test runs when torch is installed).
5. **Anti-reward-hacking guard**:
   - **Rubric dropout.** `--teacher_rubric_dropout 0.2` hides a random 20% of each prompt's criteria every step. All rollouts of a prompt share the same subset, so the GRPO comparison stays fair. Hidden criteria are not judged, which saves those API calls. On editor steps every criterion is judged, and dropout applies to the reward only.
   - **Holdout judge.** `--teacher_holdout_model <model> --teacher_holdout_interval 10` adds a rubric-free judge that sees the media, question, reference and answer, but no rubric or evidence cards. Every N steps it scores each rollout's overall quality: correctness, faithfulness, concision and reasoning. The scores are logged as `holdout_scores` / `rubric_holdout_corr` in `teacher_rubric_log.jsonl` and printed, but are never part of the reward. A rubric reward that keeps rising while the holdout score is flat or falling is the signature of rubric hacking (Scale AI, *Reward Hacking in Rubric-Based RL*, 2026). The holdout uses the same API backend; pick a different model than the judge.

The card resolver selects evidence by **token geometry**, independently of modality names. Spatial tokens provide `bbox_norm` plus `h/w/grid`; temporal tokens provide `start/end` in seconds. Spatial-only input produces connected hot regions, time-only input produces smoothed hot segments, and input with both axes produces segments with a spatial focus. Scoring, sink filtering and NMS are shared. To add a modality with these coordinates, map its tokens to `TokenMeta` and call `resolve_cards`; no modality-specific resolver function or dispatch registration is needed. For example:

```python
from omni_r1.evidence import TokenMeta, resolve_cards

metas = [TokenMeta(i, "imu", item=0, start=i / 25, end=(i + 1) / 25)
         for i in range(len(weights))]
cards = resolve_cards(weights, metas, cfg={"temporal_gap": 0.1, "temporal_pad": 0.2})
```

`temporal_gap` and `temporal_pad` apply to time-only input; the existing `audio_gap` / `audio_pad` names remain supported, including CLI flags. Spatial-temporal input keeps the existing `top_t` interval selection and `top_k` spatial focus; time-only input uses `top_k`. Within a media item, all tokens must provide the same coordinate axes. New media still needs its own token extraction and raw-media rendering support in `build_token_meta` / `describe_cards`; the shared resolver handles time and 2D grid geometry.

Deviations from the original design document, each fixing a logic flaw:
- **A_mr computed from the model's own attention.** Q/K are taken after TMRoPE, with GQA heads mapped to their KV heads, so A_mr uses the model's attention geometry. The `q_proj/k_proj` outputs used in the document are pre-RoPE. In a causal forward the media tokens come before the question and reasoning, so a stock Qwen2.5-Omni never computes media→r attention itself (AKI only trains it in SFT). Validate card localization before relying on `--teacher_evidence_mode cards`.
- **Judge input.** The judge sees the full media next to the cards (`cards+full`). With cards alone (`cards`, the document's mode), the judge inherits the 7B model's attention blind spots and cannot verify that something is *absent*, so hallucination criteria cannot be checked.
- **Abstention.** `insufficient_evidence` scores neutral. As in the document, mapping it to 0 before the polarity flip gave negative criteria full credit.
- **Per-sample memory.** The checklist memory is keyed by sample, because criteria such as "the door slam at 12.3 s" are instance-specific. An accepted update already scores the current group, because a sample is seen about once per epoch.
- **Saturated criteria are kept.** A criterion every rollout passes is constant under GRPO, and deleting it would hide later regressions.
- **Defined acceptance metrics.** Discrimination is the weight-averaged per-criterion variance; the variance of the normalized total falls with every uncorrelated addition. Redundancy is the share of criterion pairs with identical or complementary verdict vectors. Coverage is the share of evidence cards anchored or cited.

## 📖 Citation

If you find this work useful, please cite:

```bibtex
@article{yu2026reinforcement,
  title={Reinforcement Learning with Evolving Rubrics as Rewards for Audio Reasoning},
  author={Yu, Fangxu and Feng, Tao and Min, Dehai and Lin, Zinan and Xu, Weijia and Xu, Michael and Yu, Philip S and Liu, Ge and Zhou, Tianyi},
  journal={arXiv preprint arXiv:2608.02831},
  year={2026}
}
```

## 🙏 Acknowledgements

The training framework is built on [Omni-R1](https://github.com/aim-uofa/Omni-R1); we thank the authors for open-sourcing it. Base model: [Qwen2.5-Omni](https://huggingface.co/Qwen/Qwen2.5-Omni-7B).
