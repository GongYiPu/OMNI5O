# OMNI5O（`spacetime-pid` 分支）

基于 `main`（`c0fe5f4`）的正交消融分支，落地经过两轮可控 $\mathcal{V}$-information 离线实验验证胜出的 **范式一纯结构化时空 PID 读出（`arm_p1_struct`）**，统一支持 **纯音频** 与 **Omni（图像/视频 + 音频）**。

> **本分支核心 Idea（`spacetime-pid` = `main` + 结构化时空 PID 读出，无 PNG / 无原图叠加）**
> 离线实验（`Qwen2.5-Omni-3B` Student → 冻结 `Qwen2.5-Omni-7B` Judge，ScienceQA+AVQA `60` 题 & NExT-QA `60` 题）证实：
> - 合并读出 `z_all` 在 Omni 场景几乎被视觉劫持，而 **PID 模态解耦（`z_v + z_a + z_joint`）** 显著打通听觉通道（M2 `+21.7%`，M4 视听同步 $\mathcal{V}$-info `3.1×`）；
> - 进一步在时间轴上切分 `3×` 窗口并展开视觉焦点/帧序列（`arm_p1_struct`）后，感知恢复再创新高（M1 `0.667 → 0.733`，M2 `0.350 → 0.650`），且**纯结构化文本显著优于渲染 PNG 诊断图或压暗原图叠加**；
> - 因此本分支零训练、零 PNG 开销地将 `z_all/z_focus` 升级为：
>   - **纯音频**：`z_all` + `audio_timeline`（默认 `AUDIO_SEGMENTS=3` 段，附每段 QK 占比）+ `z_focus` + 条件 `z_speech`；
>   - **Omni（图/视 + 音）**：`alpha_v / alpha_a` 模态占比 + `z_v`（单图 `z_v_focus` / 多帧 `visual_timeline`）+ `z_a` + `audio_timeline` + `z_focus` + 联合 `z_all` + 条件 `z_speech`。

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

## 本分支增量改动（相对 `main`）

- [src/omni5o/bottleneck.py](src/omni5o/bottleneck.py)：
  - 新增纯 Python/PyTorch 双路径 helper：`split_audio_windows`（音频均匀切分并聚合 QK 占比，短片段自动回退为 1 段）与 `compute_modality_shares`（计算 `(alpha_v, alpha_a)`）；
  - 新增 `decode_multimodal_bottleneck`（统一支持纯音频、纯视觉与 Omni 空白图+静音音轨载体 prefill hook，异常视觉网格自动降级）；
  - 升级 `extract_student_bottleneck_inputs` 与 `decode_intuition_from_bottleneck` 输出完整时空 PID 结构化字典。
- [src/omni5o/gemini_judge.py](src/omni5o/gemini_judge.py) & [src/omni5o/rubric_pool.py](src/omni5o/rubric_pool.py)：
  - `_readout_block` 自动按模式渲染 `Audio Timeline (Segmented H_A)` 或 `Spacetime PID Omni Readouts`；
  - 扩展 `_READOUT_MENTION` 拦截 `z_v`、`z_a`、`z_v_focus`、`z_a_focus`、`z_joint`、`audio_timeline`、`visual_timeline`，严格维持“仅作参考、不进 Rubric”。
- [src/omni5o/grpo.py](src/omni5o/grpo.py)、[src/omni5o/trainer/grpo_trainer.py](src/omni5o/trainer/grpo_trainer.py)、[src/omni5o/reward.py](src/omni5o/reward.py)、[scripts/run_omni5o_7b.sh](scripts/run_omni5o_7b.sh)：
  - 新增 `--audio_segments`（默认 `3`，设为 `1` 关闭分段）；
  - `want_omni5o` 放宽为单音频或单图/多图/单视频均触发；
  - `omni5o_judge_log.jsonl` 按需记录 `z_v`、`z_v_focus`、`z_a`、`audio_timeline`、`visual_timeline`、`alpha_v`、`alpha_a`。

---

## 快速启动（`spacetime-pid`）

默认参数：`BETA=0.01`、`AUDIO_SEGMENTS=3`、`RUBRIC_TOP_K=5`、`RUBRIC_MAX_NEW=3`、`USE_JUDGE_OVERALL=false`。

`s_proc` 只由 Rubric 的 Yes/No 加权通过率计算，不掺入 Judge 自己给的整体分。`USE_JUDGE_OVERALL=true` 恢复旧的 `s_proc` 算法（Rubric 通过率与 Judge 整体分各占一半），仅用于对照；对照时请另设 `RUN_NAME`，否则两次运行会写进同一个目录。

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
