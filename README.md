# OMNI5O（`slow-version` 分支）

**OMNI5O** 是经过四轮离线消融验证后重构出的精简版 LatentRubric GRPO 仓库，保留 `L_mid` 音频瓶颈自述、3A 解耦打分与 3B 动态 Rubric 的最小闭环。

> **本分支核心 Idea（`slow-version`）**
> 在 `judge-z-reference`（`z` 读出仅作参考信息、不进 Rubric 条文）的基础上，将 Rubric 从 **“全局共享池、每 100 步更新”** 改为 **“每道题独立一套、每次训练到该题即演化”**：
> - 每次采到一道题，先后顺序调用两次 Judge：① **带真值提案**（结合原音频、`z` 参考与当前 8 条 rollout 提出最多 3 条新 Rubric）；② **盲测打分**（不看真值、不看对错，用新旧 Rubric 逐条评 8 条 `<think>`）；
> - 只有真正能区分当前回答的 Rubric（`RUBRIC_TOP_K=5`）才计入当次奖励并留待下次访问复用，`R1/R2` 始终保留为锚点；
> - 全卡共享追加写入 `question_rubrics.jsonl`，支持断点续训；并补充 `omni5o/{new_rubrics,used_rubrics,propose_failed,score_failed}` 监控指标与断连重试容错。因每题两次串行 Judge 调用，故名 `slow-version`。

- **Student**: `Qwen2.5-Omni-7B`（28 层，`L_mid = 9`、`L_qk = [7, 9, 19]`；兼容 3B `L_mid = 12, L_qk = [9, 12, 24]`）
- **Judge & Rubric Generator**: `Gemini-3.1-Pro`（`gemini-3.1-pro-preview`）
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

## 本分支架构

1. **中层音频瓶颈自述重建（[bottleneck.py](src/omni5o/bottleneck.py)）**
   - 一次早停 prompt 前向抽取 $\mathbf{H}_A^{(L_{\text{mid}})}$ 与 Top-35% QK 聚焦帧（剔除前 2 个 sink 帧），通过冻结 `ref_model` prefill-only 钩子解码 `z_all`、`z_focus` 与按需语音探针 `z_speech`。
2. **方法 3A：打分期职责解耦（[gemini_judge.py](src/omni5o/gemini_judge.py) & [reward.py](src/omni5o/reward.py)）**
   - Factuality 通道与 Process/Grounding 通道严格分离；盲测打分不暴露真值；`(z_all, z_focus, [z_speech])` 仅作参考信息；`s_proc` 只由 Rubric 的 Yes/No 加权通过率计算，不掺入 Judge 自己给的整体分。
3. **方法 3B：逐题独立演化 `QuestionRubricStore`（[rubric_pool.py](src/omni5o/rubric_pool.py)）**
   - 每道题从 4 条静态基准 Rubric（`R1–R4`）起步，每次访问按 `RUBRIC_MAX_NEW=3` 增补、按判别方差选 `RUBRIC_TOP_K=5`；
   - 通过 `fcntl` 文件锁跨卡共享 `question_rubrics.jsonl`，若想从头重跑请更换 `RUN_NAME`；日志中 `omni5o/score_failed` 接近 1 表示 Judge 已停止返回有效评分。

---

## 目录结构

- [src/omni5o/bottleneck.py](src/omni5o/bottleneck.py)：层号自适应缩放、QK 聚焦掩码、prefill-only 注入解码与语音门控
- [src/omni5o/gemini_judge.py](src/omni5o/gemini_judge.py)：`Gemini-3.1-Pro` 双后端客户端、断连容错、3A 解耦打分与 3B 单题提案
- [src/omni5o/rubric_pool.py](src/omni5o/rubric_pool.py)：`QuestionRubricStore` 逐题演化、判别度筛选与 `question_rubrics.jsonl` 持久化
- [src/omni5o/reward.py](src/omni5o/reward.py)：`accuracy` / `format` / `omni5o_judge` / `overthinking` 奖励函数
- [src/omni5o/trainer/grpo_trainer.py](src/omni5o/trainer/grpo_trainer.py)：精简版 `OMNI5OGRPOTrainer`
- [src/omni5o/grpo.py](src/omni5o/grpo.py)：GRPO 训练入口
- [scripts/run_omni5o_7b.sh](scripts/run_omni5o_7b.sh)：`Qwen2.5-Omni-7B` + `Gemini-3.1-Pro` 400 步启动脚本

---

## 快速启动（`slow-version`）

默认参数：`BETA=0.02`、`RUBRIC_TOP_K=5`、`RUBRIC_MAX_NEW=3`、`num_generations=8`、`grad_accum=2`、`max_completion_length=500`、`RUN_NAME=omni5o_7b_slow_gemini31_400_seed42`、`USE_JUDGE_OVERALL=false`。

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
