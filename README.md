# OMNI5O

**OMNI5O** 是经过四轮离线消融验证后重构出的精简版 LatentRubric GRPO 仓库，剥离了已被实证无效的注意力偏置注入、单 token Patchscopes / Logit Lens、拼接过滤音频与本地弱 Judge，只保留经过严格验证的最小闭环：

- **Student**: `Qwen2.5-Omni-7B`（Thinker 28 层，自动缩放至中层 `L_mid = 9` 与 QK 层 `[7, 9, 19]`；同样兼容 36 层 3B 模型 `L_mid = 12, L_qk = [9, 12, 24]`）
- **Judge & Rubric Generator**: `Gemini-3.1-Pro`（`gemini-3.1-pro-preview`，支持 Google GenAI 原生 REST API 与 OpenAI 兼容代理）
- **训练步数**: `400` 步（每 `100` 步保存 checkpoint，每 `50` 步更新一次动态 Rubric 池）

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
   - **Process / Grounding 通道**：`Gemini-3.1-Pro` 以原音频为准，按当前动态 Rubric 池 $\mathcal{R}_t$ 给 Student `<think>` 打分，专门抓先验蒙对与编造声音；`L_mid` 重建自述 `(z_all, z_focus, [z_speech])` 只是额外参考信息，不作评分标准，也不写进 Rubric 条文。

3. **方法 3B：强 VLM 离线动态 Rubric 池更新（[rubric_pool.py](file:///Users/gongyipu/Desktop/OMNI5O/src/omni5o/rubric_pool.py)）**
   - 训练中自动缓存疑难样本（答错题 & 高分答对但低 grounding 的疑似先验蒙对题）到 `hard_cases.jsonl`；
   - 每 50 步由 Rank 0 调用 `Gemini-3.1-Pro` 结合真值与 `L_mid` 自述做失败模式归因（`perception_blindness` / `acoustic_hallucination` / `attention_drift` / `lucky_prior_guess`），动态增删非种子 Rubric 维度并原子落盘同步全卡。

---

## 目录结构

- [src/omni5o/bottleneck.py](file:///Users/gongyipu/Desktop/OMNI5O/src/omni5o/bottleneck.py)：层号自适应缩放、QK 聚焦掩码、prefill-only `L_mid` 注入解码与按需语音门控
- [src/omni5o/gemini_judge.py](file:///Users/gongyipu/Desktop/OMNI5O/src/omni5o/gemini_judge.py)：`Gemini-3.1-Pro` 双后端客户端、3A 解耦打分与 3B Rubric 合成
- [src/omni5o/rubric_pool.py](file:///Users/gongyipu/Desktop/OMNI5O/src/omni5o/rubric_pool.py)：原子持久化动态 Rubric 池与疑难样本缓冲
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
