# OMNI5O

**OMNI5O** 是经过四轮离线消融验证后重构出的精简版 LatentRubric GRPO 仓库，剥离了已被实证无效的注意力偏置注入、单 token Patchscopes / Logit Lens、拼接过滤音频与本地弱 Judge，只保留经过严格验证的最小闭环：

- **Student**: `Qwen2.5-Omni-7B`（Thinker 28 层，自动缩放至中层 `L_mid = 9` 与 QK 层 `[7, 9, 19]`；同样兼容 36 层 3B 模型 `L_mid = 12, L_qk = [9, 12, 24]`）
- **Judge & Rubric Generator**: `Gemini-3.1-Pro`（`gemini-3.1-pro-preview`，支持 Google GenAI 原生 REST API 与 OpenAI 兼容代理）
- **训练步数**: `400` 步（每 `100` 步保存 checkpoint）

> **slow-version 分支**：Rubric 从“所有题共用一个池、每 100 步更新”改为“每道题一套、每次训练到该题就更新”。每道题要先后调用两次 Judge，因此比共用池的版本慢。

---

## 核心架构（实证保留的三项机制）

1. **中层音频瓶颈自述重建（[bottleneck.py](file:///Users/gongyipu/Desktop/OMNI5O/src/omni5o/bottleneck.py)）**
   - 在 Student 一次 prompt 前向中抽取第 `L_mid` 层音频隐状态 $\mathbf{H}_A^{(L_{\text{mid}})}$, 剔除前 2 个 sink 帧后的 Top-35% QK 聚焦帧 $\mathcal{S}_\rho$，以及选项预测熵 $u(x)$。
   - 复用 GRPO 已加载的冻结 `ref_model`（无额外显存常驻模型），通过 prefill-only 钩子将隐状态注入等长静音载波的无问题复述模板，解码：
     - `z_all`：通用 `P0` 全量音频自述；
     - `z_focus`：通用 `P0` Top-35% 聚焦帧自述；
     - `z_speech`：**按需语音探针**——仅当 `z_all` 检测到说话声/人声时才触发，彻底避免非语音样本的跨模态幻觉。

2. **方法 3A：打分期职责解耦（[gemini_judge.py](file:///Users/gongyipu/Desktop/OMNI5O/src/omni5o/gemini_judge.py) & [reward.py](file:///Users/gongyipu/Desktop/OMNI5O/src/omni5o/reward.py)）**
   - **Factuality 通道**：仅看干净原音频（+ 精确答案 `accuracy_reward`），完全隔离有损文字重建对事实判断的干扰；
   - **Process / Grounding 通道**：`Gemini-3.1-Pro` 以原音频为准，按这道题自己的 Rubric 给 Student `<think>` 打分，专门抓先验蒙对与编造声音，打分时看不到真值；`L_mid` 重建自述 `(z_all, z_focus, [z_speech])` 只是额外参考信息，不作评分标准，也不写进 Rubric 条文。

3. **方法 3B：每道题一套的演化 Rubric（[rubric_pool.py](file:///Users/gongyipu/Desktop/OMNI5O/src/omni5o/rubric_pool.py)）**
   - 每道题第一次出现时，从 4 条初始 Rubric（R1–R4）开始；
   - 每次训练到这道题，`Gemini-3.1-Pro` 先结合原音频、真值、`L_mid` 自述和 Student 当前的 8 个回答做失败模式归因（`perception_blindness` / `acoustic_hallucination` / `attention_drift` / `lucky_prior_guess`），提出最多 3 条新 Rubric（`RUBRIC_MAX_NEW`），再用新旧 Rubric 给这 8 个回答打分；
   - 只有能区分这些回答的 Rubric 才计入奖励，最多 5 条（`RUBRIC_TOP_K`）；它们会留到这道题下次出现时继续使用，R1、R2 始终保留；
   - 每题每次写一行到 `question_rubrics.jsonl`，全卡共享，断点续训时自动读回；想从头重跑，请换一个 `RUN_NAME`，否则会沿用旧文件里的 Rubric。训练日志里的 `omni5o/score_failed` 接近 1，说明 Judge 已经不再返回有效打分。

---

## 目录结构

- [src/omni5o/bottleneck.py](file:///Users/gongyipu/Desktop/OMNI5O/src/omni5o/bottleneck.py)：层号自适应缩放、QK 聚焦掩码、prefill-only `L_mid` 注入解码与按需语音门控
- [src/omni5o/gemini_judge.py](file:///Users/gongyipu/Desktop/OMNI5O/src/omni5o/gemini_judge.py)：`Gemini-3.1-Pro` 双后端客户端、3A 解耦打分与 3B 单题 Rubric 提议
- [src/omni5o/rubric_pool.py](file:///Users/gongyipu/Desktop/OMNI5O/src/omni5o/rubric_pool.py)：每道题一套的 Rubric 存取、筛选与打分流程
- [src/omni5o/reward.py](file:///Users/gongyipu/Desktop/OMNI5O/src/omni5o/reward.py)：`accuracy` / `format` / `omni5o_judge` / `overthinking` 奖励函数
- [src/omni5o/trainer/grpo_trainer.py](file:///Users/gongyipu/Desktop/OMNI5O/src/omni5o/trainer/grpo_trainer.py)：精简版 `OMNI5OGRPOTrainer`
- [src/omni5o/grpo.py](file:///Users/gongyipu/Desktop/OMNI5O/src/omni5o/grpo.py)：GRPO 训练入口
- [scripts/run_omni5o_7b.sh](file:///Users/gongyipu/Desktop/OMNI5O/scripts/run_omni5o_7b.sh)：`Qwen2.5-Omni-7B` + `Gemini-3.1-Pro` 400 步启动脚本

---

## 快速启动（400 步，默认对齐 `LatentRubric_v9` / AudioRubrics 7B 配置）

训练参数与数据集默认对齐 `LatentRubric_v9`（`AVQA: /shared/avqa/train_with_rubrics.json` / `Qwen2.5-Omni-7B` / `num_generations=8` / `grad_accum=2` / `max_completion_length=500` / `stage1_acc_weight=0.9` / `stage1_format_weight=0.1` / `overthinking_weight=0.05` / `judge_reasoning=low` / `zero3`）：

```bash
cd /path/to/OMNI5O
export GEMINI_API_KEY="your-gemini-api-key"
export MODEL_PATH=/models/Qwen2.5-Omni-7B
export TRAIN_GPUS=0,1,2,3

# 先做命令干跑检查（默认读取 configs/datasets_audiorubrics.json 中的 AVQA）
DRY_RUN=1 bash scripts/run_omni5o_7b.sh

# 正式启动 400 步训练（如需指定自定义训练集路径，可设置 AVQA_TRAIN=/path/to/train.json 或 DATA=/path/to/train.json）
bash scripts/run_omni5o_7b.sh
```

评估 `checkpoint-100..400`（默认对齐 `LatentRubric_v9` 的 `MMAU` / `MMAR` / `MMSU` 三项音频基准；设 `EVAL_TASK=server66` 可测 66 号机 `MMAU-test-mini` + `ClothoAQA-MC`）：

```bash
export AUDIO_EVAL=/shared/Audio_reason/datasets
export MMSU_INPUT=$AUDIO_EVAL/MMSU/mmsu-meta.jsonl   # 如服务器文件名不同可按需覆盖
export MMSU_AUDIO=$AUDIO_EVAL/MMSU/audio
export EVAL_GPUS=0,1,2,3
bash scripts/eval_omni5o_7b.sh
```

如使用 OpenAI 兼容中转接口，设置：

```bash
export JUDGE_BACKEND=openai
export GEMINI_BASE_URL="https://your-proxy/v1"
export GEMINI_API_KEY="your-key"
```
