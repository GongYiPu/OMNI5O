# OMNI5O（`judge-z-reference` 分支）

**OMNI5O** 是经过四轮离线消融验证后重构出的精简版 LatentRubric GRPO 仓库，剥离了已被实证无效的注意力偏置注入、单 token Patchscopes / Logit Lens、拼接过滤音频与本地弱 Judge，保留最小可验证闭环。

> **本分支核心 Idea（`judge-z-reference`）**
> 明确将 Student 中层重建自述 `(z_all, z_focus, z_speech)` **定位为给 Judge 看的额外参考信息，而非 Rubric 评分条件**：
> - 在打分与 Rubric 更新两个 Prompt 中均向 Judge 解释这些读出的含义与局限性；
> - **原音频决定真伪**，不再因 `<think>` 与 `z_all/z_focus` 不一致而扣分（消除“中层弱、深层强”的 Ceiling Trap）；
> - 从种子 Rubric `R1–R3` 中移除对读出的直接引用，并禁止 Judge 在新 Rubric 条文中写入 `z_all / z_focus / z_speech / l_mid / readout`。

- **Student**: `Qwen2.5-Omni-7B`（28 层，自动缩放至 `L_mid = 9`、`L_qk = [7, 9, 19]`；兼容 36 层 3B `L_mid = 12, L_qk = [9, 12, 24]`）
- **Judge & Rubric Generator**: `Gemini-3.1-Pro`（`gemini-3.1-pro-preview`，支持 Google GenAI 原生 REST API 与 OpenAI 兼容代理）
- **训练步数**: `400` 步（每 `100` 步保存 checkpoint，共享池默认每 `100` 步更新一次）

---

## 分支总览与演进关系

```text
6e749d0 (Initial commit)
  └── judge-z-reference   (z 读出降级为 Judge 参考信息，共享 Rubric 池)
        └── slow-version  (逐题独立演化 QuestionRubricStore)
              └── main    (Dr.GRPO + s_proc 门控 + token-level loss + R1/R2 锚点计分)
                    ├── rollout-level       (正交消融 1：逐 rollout kept_spans_i)
                    └── spacetime-pid       (正交消融 2：范式一结构化时空 PID 读出)
                          └── slow-spacetime-pid  (汇总 slow-version + main + spacetime-pid)
```

| 分支 | 基于 | 核心 Idea | 默认关键参数 |
| :--- | :--- | :--- | :--- |
| `judge-z-reference` | Initial | 将 `(z_all, z_focus, z_speech)` 明确限定为 **Judge 参考信息**（而非评分标准/Rubric 条文），消除 Ceiling Trap；仍使用全局共享 `DynamicRubricPool`（每 100 步更新）。 | `BETA=0.02`, `RUBRIC_UPDATE_EVERY=100` |
| `slow-version` | `judge-z-reference` | Rubric 从全局共享池改为 **逐题独立演化** `QuestionRubricStore`（`question_rubrics.jsonl`）：每次采到该题先后做提案 + 盲测打分，仅保留有区分度的 Top-5 与锚点 R1/R2，并加入断连容错与失败监控指标。 | `BETA=0.02`, `RUBRIC_TOP_K=5`, `RUBRIC_MAX_NEW=3` |
| `main` | `slow-version` | 整合 4 项稳定性与奖励修正：**Dr.GRPO** 去 `std_g` 归一化（`rewards - mean_g`）+ `BETA=0.01`；`accuracy` 乘 `(0.5 + 0.5 * s_proc)` 门控；**token-level loss/KL** + KL `clamp(-20, 20)` + `<|im_end|>` 对齐 + JSONL 文件锁；**强制 `R1/R2` 始终参与当次计分**。 | `BETA=0.01`, `RUBRIC_TOP_K=5`, `RUBRIC_MAX_NEW=3` |
| `rollout-level` | `main` | **正交消融 1**：解决同组 8 条 rollout 共享同一份 prompt 级注意力的局限。在 `unwrap_model_for_generation` 块内通过单次 `QKRecorder(..., all_rows=True, stop_early=True)` 早停前向，按每条 rollout 的 `<think>` 区间提取 **`kept_spans_i`**，透传到 Judge 候选头部与日志。 | `BETA=0.01`, 逐候选 `Attended Audio Spans` |
| `spacetime-pid` | `main` | **正交消融 2**：落地两轮 $\mathcal{V}$-information 实测胜出的 **范式一纯结构化时空 PID 读出（`arm_p1_struct`，无 PNG）**。Omni 输入解耦 `z_v`（+ `z_v_focus`/逐帧 `visual_timeline`）、`z_a`（+ `z_focus`）、`z_all` 与 `(alpha_v, alpha_a)`；音频侧切分带 QK 占比的 `audio_timeline`，并扩展 `_READOUT_MENTION` 防泄漏。 | `BETA=0.01`, `AUDIO_SEGMENTS=3` |
| `slow-spacetime-pid` | `spacetime-pid` | 与 `spacetime-pid` 内容一致的完整命名分支，汇聚 **`slow-version`（逐题演化）+ `main`（Dr.GRPO/门控/token-loss/R1R2）+ `spacetime-pid`（结构化时空 PID 读出）**，便于与 AudioRubrics 做端到端对照实验。 | `BETA=0.01`, `AUDIO_SEGMENTS=3` |


---

## 本分支架构

1. **中层音频瓶颈自述重建（[bottleneck.py](src/omni5o/bottleneck.py)）**
   - 在 Student 一次早停 prompt 前向中抽取第 `L_mid` 层音频隐状态 $\mathbf{H}_A^{(L_{\text{mid}})}$ 与剔除前 2 个 sink 帧后的 Top-35% QK 聚焦帧。
   - 复用 GRPO 已加载的冻结 `ref_model`，通过 prefill-only 钩子注入等长静音载波，解码 `z_all`（全量音频自述）、`z_focus`（Top-35% 聚焦帧自述）与按需语音探针 `z_speech`（仅当 `z_all` 检测到人声/语音时触发）。
2. **方法 3A：打分期职责解耦（[gemini_judge.py](src/omni5o/gemini_judge.py) & [reward.py](src/omni5o/reward.py)）**
   - **Factuality 通道**：仅看干净原音频（+ 精确答案 `accuracy_reward`），隔离有损文本重建干扰；
   - **Process / Grounding 通道**：`Gemini-3.1-Pro` 以原音频为准按 Rubric 给 `<think>` 打分，`(z_all, z_focus, [z_speech])` 仅作辅助诊断参考；`s_proc` 只由 Rubric 的 Yes/No 加权通过率计算，不掺入 Judge 自己给的整体分。
3. **方法 3B：全局共享动态 Rubric 池（[rubric_pool.py](src/omni5o/rubric_pool.py)）**
   - 使用 `DynamicRubricPool`（`rubric_pool.json`，默认 `RUBRIC_POOL_CAPACITY=8`、`RUBRIC_UPDATE_BATCH=16`），将答错题与疑似先验蒙对题缓存至 `hard_cases.jsonl`；
   - 每 `RUBRIC_UPDATE_EVERY=100` 步由 Rank 0 结合原音频、真值与参考读出归因失败模式并更新共享池，原子落盘同步全卡。

---

## 目录结构

- [src/omni5o/bottleneck.py](src/omni5o/bottleneck.py)：层号自适应缩放、QK 聚焦掩码、prefill-only `L_mid` 注入解码与按需语音门控
- [src/omni5o/gemini_judge.py](src/omni5o/gemini_judge.py)：`Gemini-3.1-Pro` 双后端客户端、3A 解耦打分与 3B 池更新
- [src/omni5o/rubric_pool.py](src/omni5o/rubric_pool.py)：全局共享 `DynamicRubricPool` 与疑难样本缓冲
- [src/omni5o/reward.py](src/omni5o/reward.py)：`accuracy` / `format` / `omni5o_judge` / `overthinking` 奖励函数
- [src/omni5o/trainer/grpo_trainer.py](src/omni5o/trainer/grpo_trainer.py)：精简版 `OMNI5OGRPOTrainer`
- [src/omni5o/grpo.py](src/omni5o/grpo.py)：GRPO 训练入口
- [scripts/run_omni5o_7b.sh](scripts/run_omni5o_7b.sh)：`Qwen2.5-Omni-7B` + `Gemini-3.1-Pro` 400 步启动脚本

---

## 快速启动（`judge-z-reference`）

默认参数：`BETA=0.02`、`RUBRIC_UPDATE_EVERY=100`、`RUBRIC_POOL_CAPACITY=8`、`RUBRIC_UPDATE_BATCH=16`、`num_generations=8`、`grad_accum=2`、`max_completion_length=500`、`USE_JUDGE_OVERALL=false`。

`USE_JUDGE_OVERALL=true` 恢复旧的 `s_proc` 算法（Rubric 通过率与 Judge 整体分各占一半），仅用于对照；对照时请另设 `RUN_NAME`，否则两次运行会写进同一个目录。

```bash
cd /path/to/OMNI5O
export GEMINI_API_KEY="your-gemini-api-key"
export MODEL_PATH=/models/Qwen2.5-Omni-7B
export TRAIN_GPUS=0,1,2,3

DRY_RUN=1 bash scripts/run_omni5o_7b.sh
bash scripts/run_omni5o_7b.sh
```

---

## 评估与代理接口

评估 `checkpoint-100..400`（默认对齐 `LatentRubric_v9` 的 `MMAU` / `MMAR` / `MMSU` 三项音频基准；设 `EVAL_TASK=server66` 可测 66 号机 `MMAU-test-mini` + `ClothoAQA-MC`）：

```bash
export AUDIO_EVAL=/shared/Audio_reason/datasets
export MMSU_INPUT=$AUDIO_EVAL/MMSU/mmsu-meta.jsonl   # 如服务器文件名不同可按需覆盖
export MMSU_AUDIO=$AUDIO_EVAL/MMSU/audio
export EVAL_GPUS=0,1,2,3
bash scripts/eval_omni5o_7b.sh
```

如使用 OpenAI 兼容中转接口或本地 vLLM 30B-Omni Judge，设置：

```bash
export JUDGE_BACKEND=openai
export GEMINI_BASE_URL="https://your-proxy/v1"
export GEMINI_API_KEY="your-key"
```
