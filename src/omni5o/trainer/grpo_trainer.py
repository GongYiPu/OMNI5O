"""Streamlined GRPOTrainer for OMNI5O (Qwen2.5-Omni-7B + Gemini-3.1-Pro)."""
from __future__ import annotations

import copy
import inspect
import os
from collections import defaultdict
from functools import partial
from pathlib import Path
from typing import Any, Callable, Optional, Union

import torch
import transformers
from datasets import Dataset, IterableDataset
from packaging import version
from qwen_omni_utils import process_mm_info
from transformers import (
    AriaForConditionalGeneration,
    AutoModelForSequenceClassification,
    AutoProcessor,
    AutoTokenizer,
    GenerationConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Qwen2VLForConditionalGeneration,
    Qwen2_5_VLForConditionalGeneration,
    Trainer,
    TrainerCallback,
)
from trl.data_utils import is_conversational, maybe_apply_chat_template
from trl.models import prepare_deepspeed, unwrap_model_for_generation
from trl.trainer.grpo_config import GRPOConfig

try:
    from transformers import Qwen2_5OmniModel
    from transformers.models.qwen2_5_omni import Qwen2_5OmniThinkerForConditionalGeneration
except ImportError:  # pragma: no cover
    Qwen2_5OmniModel = None
    Qwen2_5OmniThinkerForConditionalGeneration = None

from omni5o.bottleneck import (
    decode_intuition_from_bottleneck,
    extract_rollout_kept_spans,
    extract_student_bottleneck_inputs,
)
from omni5o.debug_utils import wait_for_debugger_if_rank0
from omni5o.rubric_pool import QuestionRubricStore

RewardFunc = Union[str, PreTrainedModel, Callable[[list, list], list[float]]]

ROLLOUT_REPEAT_KEYS = (
    "pixel_values",
    "image_grid_thw",
    "pixel_values_videos",
    "video_grid_thw",
    "video_second_per_grid",
)


def _tile_for_rollouts(prompt_inputs, n):
    out = dict(prompt_inputs)
    for key in ROLLOUT_REPEAT_KEYS:
        v = out.get(key)
        if v is not None:
            out[key] = v.repeat(n, *([1] * (v.dim() - 1))) if isinstance(v, torch.Tensor) else list(v) * n
    return out


def _uses_audio_in_video(examples) -> bool:
    return any(bool(x.get("use_audio_in_video", False)) for x in examples)


def _unpack_mm_info(mm):
    audio_input, image_input, video_input = mm[:3]
    kwarg = mm[3] if len(mm) > 3 and isinstance(mm[3], dict) else {}
    return audio_input, image_input, video_input, kwarg


def _audio_kwarg_name(processor) -> str:
    try:
        params = inspect.signature(processor.__call__).parameters
        return "audios" if "audios" in params else "audio"
    except Exception:
        return "audios"


class OMNI5OGRPOTrainer(Trainer):
    """GRPO Trainer with OMNI5O Mid-Layer Audio-Bottleneck Intuition & Per-Question Evolving Rubrics."""

    def __init__(
        self,
        model: Union[str, PreTrainedModel],
        reward_funcs: Union[RewardFunc, list[RewardFunc]],
        args: GRPOConfig = None,
        script_args=None,
        train_dataset: Optional[Union[Dataset, IterableDataset]] = None,
        eval_dataset: Optional[Union[Dataset, IterableDataset, dict[str, Union[Dataset, IterableDataset]]]] = None,
        train_dataloader=None,
        processing_class: Optional[PreTrainedTokenizerBase] = None,
        reward_processing_classes: Optional[Union[PreTrainedTokenizerBase, list[PreTrainedTokenizerBase]]] = None,
        callbacks: Optional[list[TrainerCallback]] = None,
        optimizers: tuple[Optional[torch.optim.Optimizer], Optional[torch.optim.lr_scheduler.LambdaLR]] = (None, None),
        max_pixels: Optional[int] = 12845056,
        min_pixels: Optional[int] = 3136,
        attn_implementation: str = "sdpa",
        rubric_store: Optional[QuestionRubricStore] = None,
    ):
        self.custom_train_dataloader = train_dataloader
        args = self._init_default_args(model, args)
        model, model_id, model_init_kwargs = self._init_models(model, args, attn_implementation)
        processing_class, pad_token_id = self._init_processing_class(processing_class, model_id, max_pixels, min_pixels)
        self._init_reward_functions(reward_funcs, reward_processing_classes, model_init_kwargs)
        self._init_training_config(args, script_args, pad_token_id, rubric_store)
        self._init_model_configurations(model, model_id)
        self._init_parent_trainer(model, args, train_dataset, eval_dataset, processing_class, callbacks, optimizers)
        self._finalize_initialization()

    def _init_default_args(self, model, args):
        if args is None:
            model_name = (model if isinstance(model, str) else model.config._name_or_path).split("/")[-1]
            args = GRPOConfig(f"{model_name}-GRPO")
        return args

    def _init_models(self, model, args, attn_implementation):
        model_init_kwargs = args.model_init_kwargs or {}
        model_init_kwargs["attn_implementation"] = attn_implementation

        if isinstance(model, str):
            model_id = model
            model, model_init_kwargs = self._load_model_from_string(model, model_id, model_init_kwargs, args)
        else:
            model_id = model.config._name_or_path
            if args.model_init_kwargs is not None:
                raise ValueError("`model_init_kwargs` cannot be passed when `model` is already instantiated.")

        self._freeze_encoders(model, model_id)
        self._init_reference_model(model_id, model_init_kwargs, args)
        return model, model_id, model_init_kwargs

    @staticmethod
    def _freeze_encoders(model, model_id):
        freeze_visual = os.getenv("FREEZE_VISUAL", "true").lower() == "true"
        freeze_audio = os.getenv("FREEZE_AUDIO", "false").lower() == "true"
        freeze_audio_backbone_only = os.getenv("FREEZE_AUDIO_BACKBONE_ONLY", "true").lower() == "true"
        if hasattr(model, "visual") and freeze_visual:
            for p in model.visual.parameters():
                p.requires_grad = False
        if "Omni" in model_id and hasattr(model, "audio_tower"):
            if freeze_audio:
                for p in model.audio_tower.parameters():
                    p.requires_grad = False
            elif freeze_audio_backbone_only:
                for p in model.audio_tower.parameters():
                    p.requires_grad = False
                if hasattr(model.audio_tower, "proj"):
                    for p in model.audio_tower.proj.parameters():
                        p.requires_grad = True
            n_tot = sum(p.numel() for p in model.audio_tower.parameters())
            n_tr = sum(p.numel() for p in model.audio_tower.parameters() if p.requires_grad)
            print(f"[encoder] visual frozen={freeze_visual} audio frozen={freeze_audio} "
                  f"backbone_only={freeze_audio_backbone_only} (audio_tower trainable: {n_tr:,} / {n_tot:,})")

    def _load_model_from_string(self, model, model_id, model_init_kwargs, args):
        torch_dtype = model_init_kwargs.get("torch_dtype")
        if isinstance(torch_dtype, torch.dtype) or torch_dtype in ("auto", None):
            model_init_kwargs["torch_dtype"] = torch.bfloat16 if args.bf16 else torch.float32
        elif isinstance(torch_dtype, str):
            model_init_kwargs["torch_dtype"] = getattr(torch, torch_dtype)
        else:
            raise ValueError(f"Invalid torch_dtype: {torch_dtype}")

        model_init_kwargs["use_cache"] = False if args.gradient_checkpointing else model_init_kwargs.get("use_cache")

        if "Qwen2-VL" in model_id:
            m = Qwen2VLForConditionalGeneration.from_pretrained(model, **model_init_kwargs)
            self.model_type = "Qwen2-VL"
        elif "Qwen2.5-VL" in model_id:
            m = Qwen2_5_VLForConditionalGeneration.from_pretrained(model, **model_init_kwargs)
            self.model_type = "Qwen2.5-VL"
        elif "Aria" in model_id:
            model_init_kwargs.pop("use_cache", None)
            m = AriaForConditionalGeneration.from_pretrained(model, **model_init_kwargs)
            self.model_type = "Aria"
        elif "Omni" in model_id or os.getenv("USE_THINKER") == "1":
            model_init_kwargs.pop("use_cache", None)
            if os.getenv("USE_THINKER") == "1":
                m = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(model, **model_init_kwargs)
            else:
                m = Qwen2_5OmniModel.from_pretrained(model, **model_init_kwargs).thinker
            self.model_type = "Qwen2.5-Omni"
        else:
            m = Qwen2_5_VLForConditionalGeneration.from_pretrained(model, **model_init_kwargs)
            self.model_type = "Qwen2.5-VL"
        return m, model_init_kwargs

    def _init_reference_model(self, model_id, model_init_kwargs, args):
        if args.beta <= 0:
            self.ref_model = None
            return
        if "Qwen2-VL" in model_id:
            self.ref_model = Qwen2VLForConditionalGeneration.from_pretrained(model_id, **model_init_kwargs)
        elif "Qwen2.5-VL" in model_id:
            self.ref_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, **model_init_kwargs)
        elif "Aria" in model_id:
            self.ref_model = AriaForConditionalGeneration.from_pretrained(model_id, **model_init_kwargs)
        elif "Omni" in model_id or os.getenv("USE_THINKER") == "1":
            if os.getenv("USE_THINKER") == "1":
                self.ref_model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(model_id, **model_init_kwargs)
            else:
                self.ref_model = Qwen2_5OmniModel.from_pretrained(model_id, **model_init_kwargs).thinker
        else:
            self.ref_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, **model_init_kwargs)

    def _init_processing_class(self, processing_class, model_id, max_pixels, min_pixels):
        if processing_class is None:
            processing_class = AutoProcessor.from_pretrained(model_id)
            pad_token_id = processing_class.tokenizer.pad_token_id
            processing_class.pad_token_id = pad_token_id
            processing_class.eos_token_id = processing_class.tokenizer.eos_token_id
            if hasattr(processing_class, "image_processor") and ("Qwen" in model_id or "Qwen2.5-VL" in model_id):
                processing_class.image_processor.max_pixels = max_pixels
                processing_class.image_processor.min_pixels = min_pixels
        else:
            pad_token_id = processing_class.tokenizer.pad_token_id
        processing_class.do_resize = False
        if hasattr(processing_class, "image_processor"):
            processing_class.image_processor.do_resize = False
        return processing_class, pad_token_id

    def _init_reward_functions(self, reward_funcs, reward_processing_classes, model_init_kwargs):
        if not isinstance(reward_funcs, list):
            reward_funcs = [reward_funcs]
        for i, rf in enumerate(reward_funcs):
            if isinstance(rf, str):
                reward_funcs[i] = AutoModelForSequenceClassification.from_pretrained(rf, num_labels=1, **model_init_kwargs)
        self.reward_funcs = reward_funcs
        if reward_processing_classes is None:
            reward_processing_classes = [None] * len(reward_funcs)
        elif not isinstance(reward_processing_classes, list):
            reward_processing_classes = [reward_processing_classes]
        for i, (rpc, rf) in enumerate(zip(reward_processing_classes, reward_funcs)):
            if isinstance(rf, PreTrainedModel):
                if rpc is None:
                    rpc = AutoTokenizer.from_pretrained(rf.config._name_or_path)
                if rpc.pad_token_id is None:
                    rpc.pad_token = rpc.eos_token
                rf.config.pad_token_id = rpc.pad_token_id
                reward_processing_classes[i] = rpc
        self.reward_processing_classes = reward_processing_classes

    def _init_training_config(self, args, script_args, pad_token_id, rubric_store):
        self.max_prompt_length = args.max_prompt_length
        self.max_completion_length = args.max_completion_length
        self.num_generations = args.num_generations
        self.len_control = bool(getattr(script_args, "len_control", False))
        self.beta = args.beta

        rollout_t = float(os.getenv("ROLLOUT_TEMPERATURE", 1.0))
        rollout_p = float(os.getenv("ROLLOUT_TOP_P", 0.95))
        tok = getattr(self.processing_class, "tokenizer", self.processing_class)
        im_end_id = tok.convert_tokens_to_ids("<|im_end|>") if hasattr(tok, "convert_tokens_to_ids") else None
        raw_eos = self.processing_class.eos_token_id
        eos_ids = list(raw_eos) if isinstance(raw_eos, (list, tuple)) else ([raw_eos] if raw_eos is not None else [])
        if (
            isinstance(im_end_id, int)
            and im_end_id >= 0
            and im_end_id != getattr(tok, "unk_token_id", None)
            and im_end_id not in eos_ids
        ):
            eos_ids.append(im_end_id)
        self._eos_token_ids = eos_ids
        gen_eos = eos_ids[0] if len(eos_ids) == 1 else (eos_ids if eos_ids else None)
        gen_kwargs = dict(
            max_new_tokens=self.max_completion_length,
            do_sample=True,
            top_p=rollout_p,
            temperature=rollout_t,
            num_return_sequences=self.num_generations,
            pad_token_id=pad_token_id,
        )
        if gen_eos is not None:
            gen_kwargs["eos_token_id"] = gen_eos
        self.generation_config = GenerationConfig(**gen_kwargs)

        arg = lambda name, default: getattr(script_args, name, default)  # noqa: E731
        self.omni5o_enabled = bool(arg("omni5o_enabled", True))
        b_layer = int(arg("bottleneck_layer", -1))
        self.omni5o_l_mid = None if b_layer < 0 else b_layer
        qk_str = str(arg("qk_layers", "") or "").strip()
        self.omni5o_l_qk = [int(x) for x in qk_str.split(",") if x.strip()] if qk_str else None
        self.omni5o_keep_frac = float(arg("focus_keep_frac", 0.35))
        self.omni5o_k_sink = int(arg("k_sink", 2))
        self.omni5o_speech_probe = bool(arg("speech_probe_enabled", True))
        self.omni5o_max_cap_tokens = int(arg("bottleneck_max_tokens", 40))
        self.adv_std_floor = float(arg("adv_std_floor", 0.05) or 0.0)
        self._rubric_store = rubric_store

    def _init_model_configurations(self, model, model_id):
        model.warnings_issued["estimate_tokens"] = True
        self._metrics = defaultdict(list)

    def _init_parent_trainer(self, model, args, train_dataset, eval_dataset, processing_class, callbacks, optimizers):
        def data_collator(features):
            return features

        super().__init__(
            model=model,
            args=args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            callbacks=callbacks,
            optimizers=optimizers,
        )
        self.model_accepts_loss_kwargs = False

    def _finalize_initialization(self):
        if self.ref_model is not None:
            if self.is_deepspeed_enabled:
                from omni5o.trainer.utils import prepare_deepspeed as ds_prep

                self.ref_model = ds_prep(self.ref_model, self.accelerator)
            else:
                self.ref_model = self.accelerator.prepare_model(self.ref_model, evaluation_mode=True)
        for i, rf in enumerate(self.reward_funcs):
            if isinstance(rf, PreTrainedModel):
                self.reward_funcs[i] = self.accelerator.prepare_model(rf, evaluation_mode=True)

    def get_train_dataloader(self):
        if self.custom_train_dataloader is not None:
            return self.custom_train_dataloader
        return super().get_train_dataloader()

    def _set_signature_columns_if_needed(self):
        if self._signature_columns is None:
            self._signature_columns = ["prompt"]

    def _prepare_inputs(self, inputs):
        return inputs

    @staticmethod
    def remove_none_from_data(data):
        for entry in data:
            if "content" in entry and isinstance(entry["content"], list):
                for sub in entry["content"]:
                    if isinstance(sub, dict):
                        for k in [k for k, v in sub.items() if v is None]:
                            del sub[k]
        return data

    def _get_per_token_logps(self, model, input_ids, **kwargs):
        logits = model(input_ids, **kwargs).logits
        logits = logits[:, :-1, :]
        input_ids = input_ids[:, 1:]
        per_token_logps = []
        for logits_row, input_ids_row in zip(logits, input_ids):
            lse = torch.logsumexp(logits_row, dim=1)
            gathered = logits_row.gather(1, input_ids_row.unsqueeze(1)).squeeze(1)
            per_token_logps.append(gathered - lse)
        return torch.stack(per_token_logps)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if return_outputs:
            raise ValueError("OMNI5OGRPOTrainer does not support returning outputs")
        wait_for_debugger_if_rank0()

        for item in inputs:
            item["prompt"] = self.remove_none_from_data(item["prompt"])
        prompts = [x["prompt"] for x in inputs]
        prompts_text = [maybe_apply_chat_template(ex, self.processing_class)["prompt"][0] for ex in inputs]

        av = _uses_audio_in_video(inputs)
        audio_inputs, image_inputs, video_inputs, data_process_kwargs = [], [], [], []
        for item in inputs:
            a_in, i_in, v_in, kw = _unpack_mm_info(process_mm_info(copy.deepcopy(item["prompt"]), use_audio_in_video=av))
            if i_in is not None:
                image_inputs.extend(i_in)
            if v_in is not None:
                video_inputs.extend(v_in)
            if a_in is not None:
                audio_inputs.extend(a_in)
            data_process_kwargs.append(kw)

        prompt_inputs = self.processing_class(
            text=copy.deepcopy(prompts_text),
            images=image_inputs if image_inputs else None,
            **{_audio_kwarg_name(self.processing_class): audio_inputs if audio_inputs else None},
            videos=video_inputs if video_inputs else None,
            use_audio_in_video=av,
            return_tensors="pt",
            padding=True,
            padding_side="left",
            do_resize=False,
            add_special_tokens=False,
        )
        prompt_inputs["use_audio_in_video"] = av
        prompt_inputs = super()._prepare_inputs(prompt_inputs)

        prompt_ids, prompt_mask = prompt_inputs["input_ids"], prompt_inputs["attention_mask"]
        if self.max_prompt_length is not None:
            assert prompt_ids.size(1) <= self.max_prompt_length, (
                f"Prompt length {prompt_ids.size(1)} exceeds {self.max_prompt_length}"
            )

        device = self.accelerator.device
        gen_kwargs = dict(**prompt_inputs, generation_config=self.generation_config)

        # Synchronized generation + Student Layer-L_mid bottleneck state extraction
        B = len(inputs)
        prompt_length = prompt_ids.size(1)
        bottleneck_state = None
        want_omni5o = self.omni5o_enabled and len(inputs) == 1 and len(audio_inputs) == 1 and not av
        with unwrap_model_for_generation(model, self.accelerator, gather_deepspeed3_params=True) as unwrapped_model:
            prompt_completion_ids = unwrapped_model.generate(**gen_kwargs)
            # Align tensor layout once: (num_gen, B, L) -> (B * num_gen, L)
            prompt_completion_ids = (
                prompt_completion_ids.view(self.num_generations, B, -1)
                .permute(1, 0, 2)
                .contiguous()
                .view(B * self.num_generations, -1)
            )
            completion_ids = prompt_completion_ids[:, prompt_length:]
            is_eos = torch.zeros_like(completion_ids, dtype=torch.bool)
            for tid in (self._eos_token_ids or [self.processing_class.eos_token_id]):
                if tid is not None:
                    is_eos |= completion_ids == tid
            eos_idx = torch.full((is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=device)
            eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
            seq_idx = torch.arange(is_eos.size(1), device=device).expand(is_eos.size(0), -1)
            completion_mask = (seq_idx <= eos_idx.unsqueeze(1)).int()

            if want_omni5o:
                was_tr = unwrapped_model.training
                unwrapped_model.eval()
                try:
                    bottleneck_state = extract_student_bottleneck_inputs(
                        unwrapped_model,
                        self.processing_class,
                        prompt_inputs,
                        str(inputs[0].get("problem", "")),
                        l_mid=self.omni5o_l_mid,
                        l_qk=self.omni5o_l_qk,
                        keep_frac=self.omni5o_keep_frac,
                        k_sink=self.omni5o_k_sink,
                    )
                    bottleneck_state["rollout_kept_spans"] = extract_rollout_kept_spans(
                        unwrapped_model,
                        self.processing_class,
                        prompt_inputs,
                        prompt_completion_ids,
                        prompt_length,
                        completion_mask,
                        str(inputs[0].get("problem", "")),
                        l_mid=self.omni5o_l_mid,
                        l_qk=self.omni5o_l_qk,
                        keep_frac=self.omni5o_keep_frac,
                        k_sink=self.omni5o_k_sink,
                    )
                finally:
                    if was_tr:
                        unwrapped_model.train()

        # Decode Ch2 intuition on already-loaded frozen ref_model (separate ZeRO-3 gather)
        omni5o_intuition = None
        if bottleneck_state is not None:
            if self.ref_model is not None:
                with unwrap_model_for_generation(
                    self.ref_model, self.accelerator, gather_deepspeed3_params=True
                ) as unwrapped_ref:
                    omni5o_intuition = decode_intuition_from_bottleneck(
                        unwrapped_ref,
                        self.processing_class,
                        bottleneck_state,
                        audio_inputs[0],
                        speech_probe_enabled=self.omni5o_speech_probe,
                        max_new_tokens=self.omni5o_max_cap_tokens,
                    )
            else:
                with unwrap_model_for_generation(
                    model, self.accelerator, gather_deepspeed3_params=True
                ) as unwrapped_model:
                    was_tr = unwrapped_model.training
                    unwrapped_model.eval()
                    try:
                        omni5o_intuition = decode_intuition_from_bottleneck(
                            unwrapped_model,
                            self.processing_class,
                            bottleneck_state,
                            audio_inputs[0],
                            speech_probe_enabled=self.omni5o_speech_probe,
                            max_new_tokens=self.omni5o_max_cap_tokens,
                        )
                    finally:
                        if was_tr:
                            unwrapped_model.train()

        prompt_inputs.pop("input_ids")
        prompt_inputs.pop("attention_mask")
        prompt_inputs = _tile_for_rollouts(prompt_inputs, self.num_generations)
        prompt_inputs.pop("second_per_grid_ts", None)

        per_token_logps = self._get_per_token_logps(model, prompt_completion_ids, **prompt_inputs)[:, prompt_length - 1 :]
        with torch.no_grad():
            if self.ref_model is not None:
                ref_per_token_logps = self._get_per_token_logps(
                    self.ref_model,
                    prompt_completion_ids.detach(),
                    **{k: v.detach() if isinstance(v, torch.Tensor) else v for k, v in prompt_inputs.items()},
                )[:, prompt_length - 1 :]
            else:
                ref_per_token_logps = per_token_logps.detach()

        x_ratio = (ref_per_token_logps.detach() - per_token_logps).clamp(-20.0, 20.0)
        per_token_kl = torch.exp(x_ratio) - x_ratio - 1

        completion_texts = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True)
        completions = (
            [[{"role": "assistant", "content": c}] for c in completion_texts]
            if is_conversational(inputs[0])
            else completion_texts
        )

        # Build sample-aligned reward kwargs matching (B * num_generations)
        step_idx = int(self.state.global_step) + 1
        reward_kwargs = []
        for i, ex in enumerate(inputs):
            for _ in range(self.num_generations):
                kw = {k: v for k, v in ex.items() if k not in ("prompt", "completion")}
                kw["preprocess_kwargs"] = data_process_kwargs[i]
                kw["prompt"] = prompts[i]
                kw["_omni5o_group_key"] = f"{i}:{ex.get('problem_id', i)}"
                kw["omni5o_step"] = step_idx
                if omni5o_intuition is not None and i == 0:
                    kw["omni5o_intuition"] = omni5o_intuition
                reward_kwargs.append(kw)

        rewards_per_func = torch.zeros(B * self.num_generations, len(self.reward_funcs), device=device)
        for fi, rf in enumerate(self.reward_funcs):
            out_r = rf(completions=completions, kwargs_list=reward_kwargs)
            rewards_per_func[:, fi] = torch.tensor(out_r, dtype=torch.float32, device=device)
        if any("_omni5o_s_proc" in kw for kw in reward_kwargs):
            from omni5o.reward import compute_accuracy_gate

            gates = torch.tensor(compute_accuracy_gate(reward_kwargs), dtype=torch.float32, device=device)
            for fi, rf in enumerate(self.reward_funcs):
                rf_name = rf.__name__ if hasattr(rf, "__name__") else (rf.func.__name__ if hasattr(rf, "func") else "")
                if rf_name == "accuracy_reward":
                    rewards_per_func[:, fi] = rewards_per_func[:, fi] * gates
            self._metrics["omni5o/acc_gate"].append(self.accelerator.gather(gates).mean().item())
        rewards = rewards_per_func.sum(dim=1)

        if omni5o_intuition is not None:
            self._metrics["omni5o/speech_triggered"].append(float(omni5o_intuition["speech_triggered"]))
        if self._rubric_store is not None:
            # Averages per question over all ranks. score_failed near 1 means the judge has stopped answering.
            stats = torch.tensor([self._rubric_store.pop_stats()], dtype=torch.float32, device=device)
            n_questions, *counts = self.accelerator.gather(stats).sum(dim=0).tolist()
            for key, count in zip(self._rubric_store.STAT_KEYS[1:], counts):
                self._metrics[f"omni5o/{key}"].append(count / max(n_questions, 1.0))

        mean_g = rewards.view(B, self.num_generations).mean(dim=1).repeat_interleave(self.num_generations, dim=0)
        std_g = rewards.view(B, self.num_generations).std(dim=1).repeat_interleave(self.num_generations, dim=0)
        advantages = rewards - mean_g

        pg_term = -torch.exp(per_token_logps - per_token_logps.detach()) * advantages.unsqueeze(1)
        per_token_loss = pg_term + self.beta * per_token_kl
        loss = (per_token_loss * completion_mask).sum() / completion_mask.sum().clamp(min=1)

        self._metrics["completion_length"].append(self.accelerator.gather(completion_mask.sum(1)).float().mean().item())
        rpf_mean = self.accelerator.gather(rewards_per_func).mean(0)
        for fi, rf in enumerate(self.reward_funcs):
            name = rf.__name__ if hasattr(rf, "__name__") else (rf.func.__name__ if hasattr(rf, "func") else str(rf))
            self._metrics[f"rewards/{name}"].append(rpf_mean[fi].item())
        self._metrics["reward"].append(self.accelerator.gather(rewards).mean().item())
        self._metrics["reward_std"].append(self.accelerator.gather(std_g).mean().item())
        mean_kl = (per_token_kl * completion_mask).sum() / completion_mask.sum().clamp(min=1)
        self._metrics["kl"].append(self.accelerator.gather(mean_kl).mean().item())
        return loss

    def log(self, logs: dict[str, float], start_time: Optional[float] = None) -> None:
        metrics = {k: sum(v) / len(v) for k, v in self._metrics.items()}
        logs = {**logs, **metrics}
        if version.parse(transformers.__version__) >= version.parse("4.47.0.dev0"):
            super().log(logs, start_time)
        else:
            super().log(logs)
        self._metrics.clear()
