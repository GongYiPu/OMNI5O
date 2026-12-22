"""OMNI5O GRPO Training Entrypoint (Qwen2.5-Omni-7B + Gemini-3.1-Pro)."""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from torch.utils.data import ConcatDataset
from torch.utils.data.dataloader import DataLoader
from trl import GRPOConfig, ModelConfig, TrlParser

from omni5o.debug_utils import wait_for_debugger_if_rank0
from omni5o.gemini_judge import DEFAULT_GEMINI_MODEL, GeminiJudgeClient
from omni5o.load_datasets import MultiModalQADataset, VideoR1Dataset
from omni5o.reward import (
    accuracy_reward,
    format_reward,
    omni5o_decoupled_reward,
    overthinking_penalty_reward,
)
from omni5o.rubric_pool import QuestionRubricStore
from omni5o.trainer.grpo_trainer import OMNI5OGRPOTrainer
from omni5o.trainer.sampler import GroupSampler


@dataclass
class OMNI5OScriptArguments:
    reward_funcs: list[str] = field(
        default_factory=lambda: ["accuracy", "format", "omni5o_judge", "overthinking"],
        metadata={"help": "Reward functions: accuracy, format, omni5o_judge, overthinking"},
    )
    max_pixels: Optional[int] = field(default=12845056)
    min_pixels: Optional[int] = field(default=3136)
    len_control: Optional[bool] = field(default=False)
    datasets_json: Optional[str] = field(default="datasets.json")
    training_datasets: list[str] = field(default_factory=lambda: ["task"])

    # Reward weights
    stage1_acc_weight: float = field(default=1.0)
    stage1_format_weight: float = field(default=0.1)
    overthinking_weight: float = field(default=0.05)
    overthinking_lmax: int = field(default=256)
    omni5o_reward_weight: float = field(default=0.3)

    # OMNI5O Mid-Layer Bottleneck & On-Demand Speech Probe
    omni5o_enabled: bool = field(default=True)
    bottleneck_layer: int = field(default=-1, metadata={"help": "-1 = auto round(N/3): 9 for 7B, 12 for 3B"})
    qk_layers: str = field(default="", metadata={"help": "Comma-separated QK layers; empty = auto [0.25N, 0.33N, 0.67N]"})
    focus_keep_frac: float = field(default=0.35)
    k_sink: int = field(default=2)
    speech_probe_enabled: bool = field(default=True)
    bottleneck_max_tokens: int = field(default=40)
    audio_segments: int = field(default=3, metadata={"help": "Temporal segments for Paradigm I audio timeline (1 disables)"})

    # OMNI5O Decoupled Gemini-3.1-Pro Judge & Per-Question Evolving Rubrics
    judge_model: str = field(default=DEFAULT_GEMINI_MODEL)
    judge_backend: str = field(default="gemini")
    judge_reasoning: str = field(default="low")
    judge_workers: int = field(default=8)
    decoupled_lambda: float = field(default=0.3)
    use_judge_factuality: bool = field(default=False)
    use_judge_overall: bool = field(default=False, metadata={"help": "s_proc: also average in the judge's own 0-1 score"})
    question_rubrics_path: str = field(default="", metadata={"help": "empty = <output_dir>/question_rubrics.jsonl"})
    rubric_top_k: int = field(default=5, metadata={"help": "Max rubrics per question that count in the reward"})
    rubric_max_new: int = field(default=3, metadata={"help": "Max new rubrics proposed per question per visit"})
    rubric_system_prompt_path: str = field(default="", metadata={"help": "empty = data/evolving_rubric_system_prompt.md"})
    adv_std_floor: float = field(default=0.05)


REWARD_FUNCS_REGISTRY = {
    "accuracy": accuracy_reward,
    "format": format_reward,
    "omni5o_judge": omni5o_decoupled_reward,
    "overthinking": overthinking_penalty_reward,
}


def build_reward_funcs(script_args: OMNI5OScriptArguments, output_dir: str, store: Optional[QuestionRubricStore], judge: Optional[GeminiJudgeClient]):
    funcs = []
    for name in script_args.reward_funcs:
        if name not in REWARD_FUNCS_REGISTRY:
            raise ValueError(f"Unknown reward func {name!r}; expected one of {sorted(REWARD_FUNCS_REGISTRY)}")
        fn = REWARD_FUNCS_REGISTRY[name]
        if name == "accuracy":
            funcs.append(partial(fn, log_dir=output_dir, reward_weight=script_args.stage1_acc_weight))
        elif name == "format":
            funcs.append(partial(fn, reward_weight=script_args.stage1_format_weight))
        elif name == "overthinking":
            funcs.append(partial(fn, reward_weight=script_args.overthinking_weight, l_max=script_args.overthinking_lmax))
        elif name == "omni5o_judge":
            funcs.append(
                partial(
                    fn,
                    judge_client=judge,
                    rubric_store=store,
                    reward_weight=script_args.omni5o_reward_weight,
                    decoupled_lambda=script_args.decoupled_lambda,
                    use_judge_factuality=script_args.use_judge_factuality,
                    judge_workers=script_args.judge_workers,
                    output_dir=output_dir,
                )
            )
    return funcs


def main(script_args: OMNI5OScriptArguments, training_args: GRPOConfig, model_args: ModelConfig):
    os.environ["MODEL_PATH"] = str(model_args.model_name_or_path)
    rubric_store = QuestionRubricStore(
        script_args.question_rubrics_path or str(Path(training_args.output_dir) / "question_rubrics.jsonl"),
        top_k=script_args.rubric_top_k,
        max_new=script_args.rubric_max_new,
    )
    judge_client = GeminiJudgeClient(
        model=script_args.judge_model,
        backend=script_args.judge_backend,
        reasoning_effort=script_args.judge_reasoning,
        rubric_system_prompt_path=script_args.rubric_system_prompt_path or None,
        use_judge_overall=script_args.use_judge_overall,
    )
    reward_funcs = build_reward_funcs(script_args, training_args.output_dir, rubric_store, judge_client)

    with open(script_args.datasets_json, "r") as f:
        datasets_map = json.load(f)

    combined = []
    for ds_name in script_args.training_datasets:
        if ds_name == "VideoR1":
            combined.append(VideoR1Dataset(dataset_path=datasets_map[ds_name]))
        elif ds_name in datasets_map:
            combined.append(MultiModalQADataset(dataset_path=datasets_map[ds_name], use_sr1=False))
        else:
            print(f"[OMNI5O] warning: dataset {ds_name!r} missing in {script_args.datasets_json}")
    dataset = ConcatDataset(combined)

    sources = []
    for idx, ds in enumerate(dataset.datasets):
        sources.extend([idx] * len(ds))
    sampler = GroupSampler(
        data_sources=sources,
        group_ids=list(range(len(dataset.datasets))),
        batch_size=training_args.per_device_train_batch_size,
        shuffle=True,
        seed=training_args.seed,
        distributed=torch.distributed.is_initialized(),
        num_replicas=torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1,
        rank=torch.distributed.get_rank() if torch.distributed.is_initialized() else 0,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=training_args.per_device_train_batch_size,
        sampler=sampler,
        collate_fn=lambda x: x,
        num_workers=min(2, training_args.dataloader_num_workers),
        pin_memory=training_args.dataloader_pin_memory,
    )

    trainer = OMNI5OGRPOTrainer(
        model=model_args.model_name_or_path,
        reward_funcs=reward_funcs,
        args=training_args,
        script_args=script_args,
        train_dataset=dataset,
        train_dataloader=dataloader,
        attn_implementation=model_args.attn_implementation,
        max_pixels=script_args.max_pixels,
        min_pixels=script_args.min_pixels,
        rubric_store=rubric_store,
    )
    if training_args.resume_from_checkpoint is not None:
        trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
    else:
        trainer.train()
    trainer.save_model(training_args.output_dir)


if __name__ == "__main__":
    wait_for_debugger_if_rank0()
    parser = TrlParser((OMNI5OScriptArguments, GRPOConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()
    os.makedirs(training_args.output_dir, exist_ok=True)
    main(script_args, training_args, model_args)
