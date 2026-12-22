# OMNI5O（`slow-spacetime-pid` 分支）

汇聚 **`slow-version` + `main` + `spacetime-pid`** 的完整命名实验分支（代码基线与 `spacetime-pid` `6cdf23d` 一致），用于在开放式音频推理与 Omni 视听推理场景下与 AudioRubrics 做端到端对比。

> **本分支完整 Idea 组合**
> 1. **逐题独立演化 Rubric（来自 `slow-version`）**：每道题维护独立 `question_rubrics.jsonl`，每次访问先后执行“带真值提案 + 盲测打分”，保留判别性 Top-5 准则，并带断连容错与 `omni5o/*` 监控指标；
> 2. **训练稳定性与奖励对齐（来自 `main`）**：Dr.GRPO 去 `std_g` 归一化（`rewards - mean_g`）+ `BETA=0.01`、`accuracy` 乘 `(0.5 + 0.5 * s_proc)` 门控、token-level loss/KL + KL `clamp(-20, 20)` + `<|im_end|>` 对齐 + JSONL 文件锁、强制 `R1/R2` 始终参与当次计分；
> 3. **范式一纯结构化时空 PID 读出（来自 `spacetime-pid`）**：零训练、无 PNG / 无压暗原图叠加。纯音频展开 `AUDIO_SEGMENTS=3` 分段 `audio_timeline`（含每段 QK 占比）；Omni 输入按 PID 解耦 `z_v`（+ `z_v_focus` / 逐帧 `visual_timeline`）、`z_a`（+ `z_focus`）、`z_all` 与 `(alpha_v, alpha_a)`。所有读出仅作 Judge 参考信息，严禁写入 Rubric 条文。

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

- [src/omni5o/bottleneck.py](src/omni5o/bottleneck.py)：`split_audio_windows`、`compute_modality_shares`、`decode_multimodal_bottleneck`、纯音频/Omni 自适应时空 PID 解码与按需语音探针
- [src/omni5o/gemini_judge.py](src/omni5o/gemini_judge.py)：`Gemini-3.1-Pro` / OpenAI 兼容（含本地 30B-Omni）双后端客户端、`Audio Timeline` 与 `Spacetime PID Omni Readouts` 渲染、断连容错
- [src/omni5o/rubric_pool.py](src/omni5o/rubric_pool.py)：`QuestionRubricStore` 逐题独立演化、强制 `R1/R2` 计分、扩展 `_READOUT_MENTION` 防泄漏
- [src/omni5o/reward.py](src/omni5o/reward.py)：`accuracy` / `format` / `omni5o_judge` / `overthinking`、`compute_accuracy_gate` 与带文件锁的 `omni5o_judge_log.jsonl`
- [src/omni5o/trainer/grpo_trainer.py](src/omni5o/trainer/grpo_trainer.py)：Dr.GRPO 优势、token-level loss/KL、`<|im_end|>` 对齐、多模态 `want_omni5o` 触发
- [src/omni5o/grpo.py](src/omni5o/grpo.py)：训练入口（新增 `--audio_segments`）
- [scripts/run_omni5o_7b.sh](scripts/run_omni5o_7b.sh)：400 步启动脚本

---

## 快速启动（`slow-spacetime-pid`）

默认参数：`BETA=0.01`、`AUDIO_SEGMENTS=3`、`RUBRIC_TOP_K=5`、`RUBRIC_MAX_NEW=3`、`ACC_WEIGHT=0.9`、`FORMAT_WEIGHT=0.1`、`OVERTHINK_WEIGHT=0.05`、`OMNI5O_WEIGHT=0.3`、`USE_JUDGE_OVERALL=false`。

`s_proc` 只由 Rubric 的 Yes/No 加权通过率计算，不掺入 Judge 自己给的整体分。`USE_JUDGE_OVERALL=true` 恢复旧的 `s_proc` 算法（Rubric 通过率与 Judge 整体分各占一半），仅用于对照；对照时请另设 `RUN_NAME`，否则两次运行会写进同一个目录。

```bash
cd /path/to/OMNI5O
export GEMINI_API_KEY="your-gemini-api-key"
export MODEL_PATH=/models/Qwen2.5-Omni-7B
export TRAIN_GPUS=0,1,2,3

DRY_RUN=1 bash scripts/run_omni5o_7b.sh
bash scripts/run_omni5o_7b.sh
```

> 开放问答无四选一 GT 时，建议开启 `USE_JUDGE_FACTUALITY=true`（由 Judge 仅凭原音频/原视频打事实分），并移除四选一 `accuracy`，同时将训练集控制在 1,200–1,600 条高难样本，确保 400 步内每题多次迭代演化。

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
