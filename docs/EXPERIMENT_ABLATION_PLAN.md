# `spacetime-pid-based-on-AudioRubric` 对比与消融实验设计方案

> **适用分支**：`spacetime-pid-based-on-AudioRubric`（`https://github.com/GongYiPu/OMNI5O`）  
> **当前默认形态（`--spacetime_pid_mode cpmi`）**：基于文献调研（**M3ID** CVPR 2024、**MIRAGE CTI** EMNLP 2024、**VPPO / PAPO**、**Gaming the Judge / Hybrid White-Box + Black-Box Monitors**）以及 Server 66 实测对比（`rollout_spans` 出现 94% `diffuse`、$1/\text{len}$ 长度偏置及 `0.976` span 同质化，TAM-ECI 仍为 `0.951`），分支默认已切换为极简单一公式的 **Token 级无媒体 Conditional PMI 归因**：
> $$\text{PMI}_M(y_{i,t}) = \log P_\theta(y_{i,t} \mid x, M, y_{<t}) - \log P_\theta(y_{i,t} \mid x_{\setminus M}, y_{<t})$$
> 复用主训练前向 `per_token_logps`，仅增加 **1 次短文本 `no_grad` 前向**（跳过音视频编码器，8 条 rollout 合计 `~284 ms`），输出长度无关的 `cue_pmi`（top-5 实词正 PMI 均值 + 组内排名）、`media-grounded cues` 与 `prior-only drift`，挂在每条候选 `T1..T8` 的 header 上，并内置 `has_telemetry_leakage` 硬过滤。原 `rollout_spans`（Form II）与 `legacy_text`（Paradigm I 7B `L_mid` 文本读出）均保留为对照消融开关。  
> **前置验证门控**：正式全量训练前，先用 [verify_form2_transferable.py](file:///Users/gongyipu/Desktop/OMNI5O/scripts/verify_form2_transferable.py)（默认 `--spacetime_pid_mode cpmi`）在真实 Student（`Qwen2.5-Omni-7B` `G=8`）与真实 Judge 上完成 `A0_baseline` vs `A2_form2` vs `A3_shuffled` 4-gate 对齐检验（Gate 3 使用独立的 mel-floor 静音反事实 top-5 `<think>` token 增益作为非循环 oracle）。  
> **表述约束**：`legacy_text` 模式下的 `(z_v, z_a, z_all)` 及 `(alpha_v, alpha_a)` 均表述为受 **PID 启发（PID-inspired）**，**不是**严格的四项数值 PID 分解。

---

## 1. 核心目标与差异化战场

为避免在单一选择题准确率上与 AudioRubrics 持平、难以体现方法增益，本实验方案把评估重点拓展到 `spacetime-pid` 真正具有机制优势的三个维度：

1. **Omni 跨模态防劫持与协同（核心拉分项）**：揭示单模态劫持（如靠画面猜声音、靠先验编造），同时借助 `z_all` 保留跨模态协同（Synergy）线索。
2. **时序与细节忠实度（抗幻觉 / 抗事后编造）**：通过 `audio_timeline`（`3×` 时间分段）和 `z_focus`（非 sink QK top-35% 聚焦）识别先后顺序颠倒、并发事件漏听、以及“蒙对但推理编造”。
3. **开放式问答泛化（Outcome 信号弱、Process Rubric 决定上限）**：在无唯一选项字母的开放问答上，检验中层读出能否驱动 Judge 生成更细粒度、更贴合真实感知的过程准则。

---

## 2. 主对比实验矩阵（Main Results）

### 2.1 严格单变量控制

所有对比组在同一分支 `spacetime-pid-based-on-AudioRubric` 下运行，严格固定：
- **Student**：`Qwen2.5-Omni-7B`
- **Judge / Rubric Generator**：统一后端（推荐本地 `Qwen3-Omni-30B-A3B-Instruct` 非 Thinking 版，或云端 `gemini-3.1-pro-preview`）
- **核心训练超参**：`BETA=0.01`、`LEARNING_RATE=1e-6`、`NUM_GENERATIONS=8`、`GRAD_ACCUM=2`、`OVERTHINK_WEIGHT=0.15`、`OVERTHINK_LMAX=256`、`RUBRIC_WEIGHT=0.5`、`MAX_STEPS=400`、相同随机种子

### 2.2 对比组设置

| 组别 | 配置差异 | 对应参数 / 说明 | 验证目标 |
|---|---|---|---|
| **0. Base** | `Qwen2.5-Omni-7B` 零微调 | 不训练 | 性能下界 |
| **1. Outcome-GRPO** | 纯结果奖励 + 格式 + 防过度思考 | `REWARD_FUNCS="accuracy format overthinking"` | 展示仅靠结果奖励时的“蒙对 + 编造”现象 |
| **2. AudioRubrics** | 官方等价强基线（仅看原媒体 + `<think>`） | `REWARD_FUNCS="accuracy format evolving_rubric overthinking"` + `--use_spacetime_pid false`（需通过 `EXTRA_ARGS` 或关闭开关运行） | 强基线对照 |
| **3. + Naive Bottleneck** | 仅注入全局 `z_all` + `z_focus` | 无分段 `audio_timeline`（`AUDIO_SEGMENTS=1`）、无 Omni `z_v/z_a` | 证明仅靠朴素单句瓶颈读出不足 |
| **4. Ours (`spacetime-pid`)** | 完整时空分段 + PID-inspired 三元组 | `--use_spacetime_pid true --audio_segments 3` | 本文主方法 |

> **说明**：[run_evolve_spacetime_pid.sh](file:///Users/gongyipu/Desktop/OMNI5O/scripts/run_evolve_spacetime_pid.sh) 默认硬编码 `--use_spacetime_pid true`。跑 **AudioRubrics 基线（组 2）** 时，可直接用 [run_evolve_overthink.sh](file:///Users/gongyipu/Desktop/OMNI5O/scripts/run_evolve_overthink.sh)（保持相同 `BETA=0.01`、`MAX_STEPS=400`、`JUDGE_*` 环境变量），或在该脚本中将 `--use_spacetime_pid` 参数化为 `${USE_SPACETIME_PID:-true}`。

### 2.3 双赛道数据与基准

| 赛道 | 训练集 | 测试集 / 评测方式 | 预期突出点 |
|---|---|---|---|
| **Track A：纯音频 + 开放式问答** | `AVQA`（或开放式 `AudioSkills` / `AudioSkills-XL` + `--rubric_path seed`） | **选择题**：`MMAU (test-mini)`、`MMAR`、`MMSU`<br>**开放式**：`AudioBench`（5 个子集）/ `Clotho-AQA`（独立强模型评正确性、证据忠实度、幻觉率） | 选择题持平或小幅领先；**多事件时序题（`MMAR` / 长音频）** 与 **开放式证据忠实度 / 低幻觉** 拉开差距 |
| **Track B：Omni 音视频协同（主战场）** | `AVQA (video+audio)` / `Music-AVQA` / `NExT-QA` 子集（`use_audio_in_video=true`） | `AVQA` / `Music-AVQA`（按题型拆分：**纯视觉 / 纯音频 / 音视频协同**）+ `Video-MME (w/ audio)` 或 `OmniBench` | 依托 `(z_v, z_a, z_all)` 与 `(alpha_v, alpha_a)` 直接暴露单模态劫持，在**音视频协同**与**弱势模态主导**子集取得最显著提升 |

### 2.4 启动命令模板

**（1）本地 `Qwen3-Omni-30B-A3B-Instruct`（vLLM OpenAI 兼容接口）**

```bash
# Ours (spacetime-pid)
JUDGE_BACKEND=openai OPENAI_BASE_URL=http://127.0.0.1:8000/v1 \
  RUBRIC_JUDGE_MODEL=Qwen3-Omni-30B-A3B-Instruct \
  JUDGE_MAX_TOKENS=8192 JUDGE_DISABLE_THINKING=false \
  MODEL_PATH=/path/to/Qwen2.5-Omni-7B \
  RUBRIC_PATH=/path/to/rubrics_train.jsonl \
  TRAINING_DATASETS="AVQA" \
  MAX_STEPS=400 SAVE_STEPS=100 BETA=0.01 \
  AUDIO_SEGMENTS=3 BOTTLENECK_MAX_TOKENS=40 SPEECH_PROBE_ENABLED=true \
  RUN_NAME=trackA_ours_30b_s400 \
  bash scripts/run_evolve_spacetime_pid.sh

# AudioRubrics Baseline（对齐 BETA=0.01 与 MAX_STEPS=400）
JUDGE_BACKEND=openai OPENAI_BASE_URL=http://127.0.0.1:8000/v1 \
  RUBRIC_JUDGE_MODEL=Qwen3-Omni-30B-A3B-Instruct \
  JUDGE_MAX_TOKENS=8192 JUDGE_DISABLE_THINKING=false \
  MODEL_PATH=/path/to/Qwen2.5-Omni-7B \
  RUBRIC_PATH=/path/to/rubrics_train.jsonl \
  TRAINING_DATASETS="AVQA" \
  MAX_STEPS=400 \
  EXTRA_ARGS="--beta 0.01 --save_steps 100" \
  RUN_NAME=trackA_audiorubrics_30b_s400 \
  bash scripts/run_evolve_overthink.sh
```

> 若使用无预计算 rubric JSONL 的新数据集（如 `AudioSkills`），将 `RUBRIC_PATH` 设为 `seed`，[evolving_rubric_reward.py](file:///Users/gongyipu/Desktop/OMNI5O/src/omni_r1/evolving_rubric_reward.py) 会自动启用 4 条通用多模态种子准则。  
> 若使用云端 **Gemini API**，去掉 `JUDGE_BACKEND=openai OPENAI_BASE_URL=...`，改为 `export GEMINI_API_KEY=...` 并设 `RUBRIC_JUDGE_MODEL=gemini-3.1-pro-preview`、`RUBRIC_JUDGE_REASONING=low` 即可。

---

## 3. 核心消融实验设计（Ablation Study）

建议在主对比中信号最敏锐的赛道（优先 Track B 音视频协同子集，或 Track A 含长音频/时序题子集）上固定 200–400 步完成以下 5 组消融：

| 编号 | 对比项 | 当前参数支持情况 | 要回答的核心审稿人质疑 | 预期结论 |
|---|---|---|---|---|
| **A1（必做杀手级对照）** | **Ours vs `Shuffled-Z`**（跨样本随机打乱 readout） | 需新增 `--spacetime_pid_ablation shuffled` | “涨点是不是因为多塞了 prompt 文本 / Judge 思考更久，而不是 readout 真传递了 Student 状态？” | `Shuffled-Z` 退化回甚至低于 AudioRubrics；仅样本对齐的真实 readout 才带来涨点 |
| **A2（时空分段消融）** | `AUDIO_SEGMENTS=1` vs `3`（有/无 `audio_timeline`） | **已直接支持**（`--audio_segments`） | “为什么不直接用一个全局 `z_all`，而要切时间窗口？” | `3` 段在先后顺序、并发多事件、长音频定位子集显著优于 `1` 段，且降低时间顺序幻觉 |
| **A3（QK Focus 消融）** | 去掉 `z_focus` vs 保留 `z_focus` | 需新增 `--spacetime_pid_ablation no_focus` | “QK 注意力筛选出的 top-35% 聚焦读出有没有增量价值？” | 保留 `z_focus` 帮助 Judge 识别“全局听到但推理时看偏”，提升过程分区分度 |
| **A4（PID-inspired 模态解耦消融，Omni 必做）** | ① 仅 `z_all`（联合）<br>② 仅 `(z_v, z_a)`（无 `z_all`）<br>③ 完整 `(z_v, z_a, z_all)` | 需新增 `--spacetime_pid_ablation joint_only` / `unimodal_only` | “三个 z 是否冗余？为什么保留 PID-inspired 框架？” | 仅 `z_all` 在弱势模态题发生模态劫持；缺 `z_all` 在音视频协同题掉点；完整三元组两类题同时最优 |
| **A5（角色与表征形态消融）** | ① **Reference-only（当前）** vs 直接把 readout 写进 Rubric 准则<br>② **结构化文本（当前）** vs 注意力热图 PNG / 小型 Resampler | ① 需单独 prompt 对照变体；<br>② 直接引用 **Server 66 离线探针结果**（见下表） | “为什么转成结构化文本而不是隐向量/热图？为什么只作参考不直接打分？” | ① Reference-only 避免“中层弱、深层强”的 Ceiling Trap；② 离线探针已证明结构化文本全面优于 bare heatmap / storyboard PNG / 小规模 Resampler |

### 3.1 A5 可直接引用的离线探针证据（Server 66）

在 `Qwen2.5-Omni-3B → 冻结 Qwen2.5-Omni-7B` 离线验证（`ScienceQA+AVQA` 与 `NExT-QA` 留出测试集）中：
- **`arm_p1_struct`（纯结构化文本：PID-inspired + 3 段音频 + 视觉 focus/帧）** 取得最高 M1（`0.733`，`+0.047 bits`）与最高 M2（`0.650`，相对仅 `z_all/z_focus` 的 `arm1` 提升 `+30.0%`）；
- `arm2a_pid_text` 相比 `arm1_text_zall_zfocus` 将 M4 V-info 提升 `3.1×`（`+0.079 → +0.247 bits`，AUROC `0.706 → 0.748`）；
- 裸 QK 热力图 PNG（`arm2b_canvas_only`）、语义故事板 PNG（`arm_p1_card_nolook`）、降亮原图 + 轮廓（`arm_p1_grounded_m3`）及 8.18M 小规模 Resampler（`arm3`，`shuffled-Z` 对照坍缩）均未通过或明显劣于纯结构化文本。

### 3.2 待补充的轻量消融开关（约 20 行改动）

若确认启动 A1/A3/A4，仅需在 [grpo.py](file:///Users/gongyipu/Desktop/OMNI5O/src/omni_r1/grpo.py) 新增一个可选参数 `--spacetime_pid_ablation`（默认 `full`）：
- `full`：完整 readout（默认）
- `shuffled`：跨样本环移/随机缓存一份其他样本的 `spacetime_pid_intuition` 喂给 Judge
- `no_focus`：置空 `z_focus` / `z_v_focus` 与 `kept_spans`
- `joint_only`：仅保留 `z_all`（置空 `z_v`、`z_a`、`visual_timeline`、`audio_timeline`、`alpha_v`、`alpha_a`）
- `unimodal_only`：仅保留 `z_v`/`z_a` 及其 timeline（置空 `z_all`）

---

## 4. 超越总准确率的 4 组过程与忠实度诊断指标

| 诊断维度 | 评测方法与指标 | 数据来源 | 论文价值 |
|---|---|---|---|
| **1. 反事实模态敏感度 / 抗幻觉测试** | 构造 **Audio-Muted（静音）** 与 **Modality-Swapped（音画错配）** 测试集，统计：<br>- **Acoustic Hallucination Rate**（静音后 `<think>` 仍编造具体声音的比例）<br>- **Hijacking Rate**（错配时被强模态带偏的比例） | 离线反事实评测集 | 最直观证明“打击 Prior Fabrication 与模态劫持” |
| **2. 推理-答案忠实度（Unfaithful CoT）** | 抽取测试集**答对**的样本，由独立强模型核查 `<think>` 中的声学/视觉证据是否真实存在于原媒体，拆分：<br>- **Faithful-Correct**（真听懂且答对）<br>- **Hallucinated/Lucky-Correct**（编造证据却蒙对） | 测试集预测 + 独立强裁判 | 即使总分仅小幅上涨，只要 `Hallucinated-Correct` 大幅下降即立住核心论点 |
| **3. Rubric 质量与防 Reward Hacking** | 统计动态 `new_rubrics` 中“定位具体时段 / 跨模态核验 / 反编造”细粒度准则占比；接入 **Holdout Judge**（独立无 rubric 裁判）跟踪训练全程 rubric 分与 holdout 质量分的相关系数 | `<output_dir>/evolving_rubrics.jsonl` | 证明增益来自更高质量的过程监督而非迎合 rubric |
| **4. 效率与稳定性开销** | 对比 AudioRubrics、本分支 `spacetime-pid-based-on-AudioRubric`、以及 `slow-spacetime-pid` 的：<br>- 单步耗时（s/step）<br>- Judge 调用次数 / step<br>- JSON 解析失败 / 截断重试率 / fallback 占比 | 训练日志与 stderr 诊断 | 证明基于 AudioRubrics 的融合架构兼具**低延迟、零额外 Judge 调用、高稳定性** |

---

## 5. 推荐执行路线图与复现清单

### Phase 1：最小 Head-to-Head 验证（1–2 天）
- 先选定一条主赛道（建议优先 **Track B 音视频协同**，或 **Track A `AudioSkills → AudioBench` 开放式**）。
- 跑 1 对严格对照：**AudioRubrics (`--use_spacetime_pid false`) vs Ours (`--use_spacetime_pid true --audio_segments 3`)**，400 步。
- 检查主指标 + `evolving_rubrics.jsonl` 中 `spacetime_pid` 字段是否正常落盘 + `Hallucinated-Correct` 是否明显拉开。

### Phase 2：核心消融补齐
- 在 Phase 1 验证有显著优势的赛道上，先加 `--spacetime_pid_ablation`（约 20 行），依次补跑：
  1. **A1 (`shuffled`)**（最关键，先验证真信号）
  2. **A2 (`AUDIO_SEGMENTS=1`)**
  3. **A3 (`no_focus`)**
  4. **A4 (`joint_only` 与 `unimodal_only`)**（Track B 必做）
  5. **A5（Reference-only vs Rubric 准则）**（可选加跑 1 组 200 步）

### Phase 3：反事实诊断与 Case Study 制图
- 完成静音 / 错配反事实评测与独立强裁判忠实度审计。
- 从 `evolving_rubrics.jsonl` 筛选 2–3 个典型案例（如：`z_v` 与 `z_a` 暴露模态劫持、`audio_timeline` 暴露时间顺序听反 → Judge 据此新增细粒度 rubric → 纠正后续 rollout 推理），配合效率开销表形成完整实证闭环。

### 复现与日志检查清单
- [ ] 所有对照实验固定 `SEED`、`MAX_STEPS`、`BETA`、`NUM_GENERATIONS`、`GRAD_ACCUM`、同一 Judge 模型与版本
- [ ] 若用本地 vLLM 30B-Omni：确认 `--max-model-len >= 32768`，记录 `JUDGE_MAX_TOKENS`、`JUDGE_DISABLE_THINKING` 与是否出现 `[evolving_rubric] call1 attempt=...` 截断日志
- [ ] 核对 `spacetime_pid/speech_triggered`、`spacetime_pid/alpha_v`、`spacetime_pid/alpha_a`（Omni）曲线是否正常
- [ ] 确认未将任何内部 readout 字段（`z_all`、`z_focus`、`z_v`、`z_a`、`z_speech`、`audio_timeline`）写入 rubric 评分项（抽检 `evolving_rubrics.jsonl` 中的 `kept_texts`）
- [ ] 论文表述统一使用 **PID-inspired**（受 PID 启发），不声称严格的四项数值 PID 分解
