# OMNI5O（`main` 分支）

**OMNI5O** 是经过多轮离线消融与训练诊断后重构出的精简版 LatentRubric GRPO 仓库，保留 `L_mid` 中层自述参考、3A 打分职责解耦、3B 逐题独立演化 Rubric，并在 `main` 上整合了四项核心训练稳定性与奖励对齐修正。

> **本分支核心 Idea（`main` = `slow-version` + 4 项稳定性与奖励修正）**
> 针对早期训练日志中暴露的 KL 漂移、长度坍缩、方差除零与锚点丢失问题，在 `slow-version` 基础上落入：
> 1. **Dr.GRPO 去标准差归一化 + `BETA=0.01`**：`advantages = rewards - mean_g`（移除 `/ std_g`，避免高分低方差组放大噪声），`BETA` 默认由 `0.02` 调整为 `0.01`；
> 2. **`accuracy` 过程门控**：`accuracy_reward` 乘以 `(0.5 + 0.5 * s_proc)`，对“猜对但推理未接地”的回答降权，抑制先验蒙对；
> 3. **Token-level 损失与工程稳健性**：`loss` 与 `mean_kl` 改为 token-level 归一化（除以 `completion_mask.sum().clamp(min=1)`）、KL 比值 `clamp(-20, 20)`、`GenerationConfig` 与 `completion_mask` 同步对齐 `<|im_end|>`、`omni5o_judge_log.jsonl` 追加写入加线程锁 + `fcntl.flock`；
> 4. **强制锚点 `R1/R2` 参与当次计分**：逐题演化保留判别性 Top-5 准则的同时，强制 `R1`（声学证据接地）与 `R2`（反先验一致性）始终计入当次 `process_scores`，防止核心 grounding 约束在某次零方差时被丢弃。

- **Student**: `Qwen2.5-Omni-7B`（28 层，`L_mid = 9`、`L_qk = [7, 9, 19]`；兼容 3B `L_mid = 12, L_qk = [9, 12, 24]`）
- **Judge & Rubric Generator**: `Gemini-3.1-Pro`（`gemini-3.1-pro-preview`，亦可通过 `JUDGE_BACKEND=openai` 接本地 vLLM 30B-Omni）
- **训练步数**: `400` 步（每 `100` 步保存 checkpoint）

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

## 核心模块

1. **中层音频瓶颈自述重建（[bottleneck.py](src/omni5o/bottleneck.py)）**：早停前向提取 $\mathbf{H}_A^{(L_{\text{mid}})}$ 与 Top-35% QK 聚焦帧，复用冻结 `ref_model` 解码 `z_all`、`z_focus` 与按需 `z_speech`。
2. **方法 3A：打分期职责解耦（[gemini_judge.py](src/omni5o/gemini_judge.py) & [reward.py](src/omni5o/reward.py)）**：`accuracy` 与 `s_proc` 职责分离并通过 `(0.5 + 0.5 * s_proc)` 联动门控；`z` 读出严格作为参考信息。`s_proc` 只由 Rubric 的 Yes/No 加权通过率计算，不掺入 Judge 自己给的整体分。
3. **方法 3B：逐题演化 + 锚点常驻（[rubric_pool.py](src/omni5o/rubric_pool.py)）**：每题独立维护 `question_rubrics.jsonl`，先带真值提案再盲测打分，强制 `R1/R2` 参与当次计分与跨次保留。
4. **稳健 GRPO 训练器（[grpo_trainer.py](src/omni5o/trainer/grpo_trainer.py)）**：Dr.GRPO 优势、token-level loss/KL、KL clamp、`<|im_end|>` 截断对齐。

---

## 目录结构

- [src/omni5o/bottleneck.py](src/omni5o/bottleneck.py)：层号自适应缩放、QK 聚焦掩码、prefill-only 注入解码与语音门控
- [src/omni5o/gemini_judge.py](src/omni5o/gemini_judge.py)：`Gemini-3.1-Pro` / OpenAI 兼容客户端、3A 解耦打分与 3B 单题提案
- [src/omni5o/rubric_pool.py](src/omni5o/rubric_pool.py)：`QuestionRubricStore` 逐题演化与锚点计分
- [src/omni5o/reward.py](src/omni5o/reward.py)：`accuracy` / `format` / `omni5o_judge` / `overthinking` 奖励、`compute_accuracy_gate` 与 JSONL 文件锁
- [src/omni5o/trainer/grpo_trainer.py](src/omni5o/trainer/grpo_trainer.py)：精简版 `OMNI5OGRPOTrainer`
- [src/omni5o/grpo.py](src/omni5o/grpo.py)：GRPO 训练入口
- [scripts/run_omni5o_7b.sh](scripts/run_omni5o_7b.sh)：400 步启动脚本

---

## 快速启动（`main`）

默认参数：`BETA=0.01`、`RUBRIC_TOP_K=5`、`RUBRIC_MAX_NEW=3`、`ACC_WEIGHT=0.9`、`FORMAT_WEIGHT=0.1`、`OVERTHINK_WEIGHT=0.05`、`OMNI5O_WEIGHT=0.3`、`OVERTHINK_LMAX=256`、`USE_JUDGE_OVERALL=false`。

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
