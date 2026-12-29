#!/usr/bin/env python3
"""Training-transferable verification gate for spacetime-pid (`cpmi` default / `rollout_spans`).

Runs the EXACT production generation, Student internal-signal extraction, and
`evolving_rubric_reward._evolve_one_prompt` pipeline (Call 1 -> polarity flip ->
leak filter -> std > 0 Top-K -> Call 2 weights) on real Student rollouts
(`Qwen2.5-Omni-7B`, G=8, temperature=1.0, top_p=0.95) and the real training
Judge endpoint (e.g., local vLLM `Qwen3-Omni-30B-A3B` or Gemini API).

Compares on identical (media, question, GT, static rubrics, T1..T8):
  - A0_baseline  : no internal Student telemetry (standard AudioRubrics)
  - A2_form2     : active Student signal (`cpmi` default or `rollout_spans`)
  - A3_shuffled  : derangement-shuffled telemetry tags across T1..T8
  - A1_legacy_text (optional, --include_legacy_text): old L_mid decoded text

Usage:
  JUDGE_BACKEND=openai OPENAI_BASE_URL=http://127.0.0.1:8000/v1 \
  RUBRIC_JUDGE_MODEL=Qwen3-Omni-30B-A3B-Instruct \
  python3 scripts/verify_form2_transferable.py \
    --model_path /path/to/Qwen2.5-Omni-7B \
    --dataset_json /path/to/avqa/train_with_rubrics.json \
    --rubric_path /path/to/rubrics_avqa_train.jsonl \
    --spacetime_pid_mode cpmi \
    --num_samples 24 --target_all_correct 12 \
    --out_dir train_logs/verify_cpmi
"""
from __future__ import annotations

import argparse
import copy
import gc
import importlib.util
import inspect
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

_ANS_RE = re.compile(r"<answer>\s*([A-Fa-f])\s*</answer>")


def _strip_none(data):
    for entry in data:
        if isinstance(entry, dict) and isinstance(entry.get("content"), list):
            for sub in entry["content"]:
                if isinstance(sub, dict):
                    for k in [k for k, v in sub.items() if v is None]:
                        del sub[k]
    return data


def _extract_answer_letter(text: str) -> str:
    m = _ANS_RE.search(text or "")
    return m.group(1).upper() if m else ""


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    n = len(xs)
    if n < 2 or len(ys) != n:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx <= 1e-12 or vy <= 1e-12:
        return None
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return cov / math.sqrt(vx * vy)


def _std(xs: Sequence[float]) -> float:
    n = len(xs)
    if n == 0:
        return 0.0
    m = sum(xs) / n
    return math.sqrt(sum((x - m) ** 2 for x in xs) / n)


def _derange(items: Sequence[Any], rng: random.Random) -> List[Any]:
    """Return a permutation where no element stays at its original index."""
    n = len(items)
    if n <= 1:
        return list(items)
    idx = list(range(n))
    for _ in range(32):
        rng.shuffle(idx)
        if all(idx[i] != i for i in range(n)):
            return [items[i] for i in idx]
    return list(items[1:]) + list(items[:1])


def _load_student_thinker(model_path: str):
    """Load Qwen2.5-Omni Thinker properly from either full or thinker-only checkpoints."""
    import torch

    attn_impl = "flash_attention_2" if importlib.util.find_spec("flash_attn") else "sdpa"
    cfg_path = Path(model_path) / "config.json"
    is_full_omni = False
    if cfg_path.exists():
        cfg_data = json.loads(cfg_path.read_text())
        is_full_omni = "thinker_config" in cfg_data

    if is_full_omni and os.environ.get("USE_THINKER") != "1":
        from transformers import Qwen2_5OmniModel

        print(
            f"[verify] Full Omni checkpoint detected -> loading Qwen2_5OmniModel on CPU "
            f"(attn={attn_impl}) and extracting .thinker ...",
            flush=True,
        )
        full_model = Qwen2_5OmniModel.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            attn_implementation=attn_impl,
            low_cpu_mem_usage=True,
        )
        model = full_model.thinker
        del full_model
        gc.collect()
        model = model.to("cuda:0").eval()
        torch.cuda.empty_cache()
        return model

    from transformers.models.qwen2_5_omni import Qwen2_5OmniThinkerForConditionalGeneration

    print(
        f"[verify] Loading Qwen2_5OmniThinkerForConditionalGeneration (attn={attn_impl}) ...",
        flush=True,
    )
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation=attn_impl,
        device_map="auto",
    )
    model.eval()
    return model


def _top5_reasoning_gain(
    clean_lp_row: Sequence[float],
    muted_lp_row: Sequence[float],
    comp_id_row: Sequence[int],
    n_valid: int,
    tokenizer,
    reasoning_span_fn,
) -> float:
    """Length-neutral non-circular oracle: mean top-5 token log-prob gain inside `<think>`."""
    n_val = max(0, min(int(n_valid), len(clean_lp_row), len(muted_lp_row), len(comp_id_row)))
    if n_val == 0:
        return 0.0
    ids = [int(t) for t in comp_id_row[:n_val]]
    pieces = tokenizer.batch_decode(
        [[t] for t in ids],
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )
    s, e = reasoning_span_fn(pieces)
    span_s, span_e = (s, e) if e > s else (0, n_val)
    gains = [float(clean_lp_row[i]) - float(muted_lp_row[i]) for i in range(span_s, span_e)]
    if not gains:
        return 0.0
    top5 = sorted(gains, reverse=True)[:5]
    return sum(top5) / len(top5)


def _summarize_arm(arm_records: List[Dict[str, Any]], all_correct_flags: List[bool]) -> Dict[str, Any]:
    n = len(arm_records)
    if n == 0:
        return {"n": 0}
    failed = 0
    zero_disc = 0
    leak_hits = 0
    kept_counts: List[int] = []
    score_stds: List[float] = []
    corrs_all: List[float] = []
    ac_stds: List[float] = []
    ac_corrs: List[float] = []

    for rec, is_ac in zip(arm_records, all_correct_flags):
        if rec.get("fallback") == "call1_failed":
            failed += 1
            continue
        if rec.get("fallback") == "all_std_zero":
            zero_disc += 1
            kept_counts.append(0)
            score_stds.append(0.0)
            if is_ac:
                ac_stds.append(0.0)
            continue
        if rec.get("fallback"):
            failed += 1
            continue
        kept_ids = rec.get("kept_ids") or []
        kept_counts.append(len(kept_ids))
        if len(kept_ids) == 0:
            zero_disc += 1
        scores = rec.get("scores") or []
        s_std = _std(scores)
        score_stds.append(s_std)
        if is_ac:
            ac_stds.append(s_std)
        if rec.get("has_raw_leak"):
            leak_hits += 1
        c = rec.get("corr_oracle_muted_gain")
        if c is not None:
            corrs_all.append(float(c))
            if is_ac:
                ac_corrs.append(float(c))

    n_valid = max(1, n - failed)
    return {
        "n_total": n,
        "n_failed": failed,
        "zero_disc_rate": round(zero_disc / n_valid, 4),
        "mean_kept_ids": round(sum(kept_counts) / max(1, len(kept_counts)), 4),
        "mean_score_std": round(sum(score_stds) / max(1, len(score_stds)), 4),
        "telemetry_leak_rate": round(leak_hits / n_valid, 4),
        "mean_within_group_corr_oracle_muted_gain": (
            round(sum(corrs_all) / len(corrs_all), 4) if corrs_all else None
        ),
        "n_corr_defined": len(corrs_all),
        "all_correct_n": sum(1 for x in all_correct_flags if x),
        "all_correct_mean_score_std": round(sum(ac_stds) / max(1, len(ac_stds)), 4) if ac_stds else None,
        "all_correct_mean_corr_oracle_muted_gain": (
            round(sum(ac_corrs) / len(ac_corrs), 4) if ac_corrs else None
        ),
    }


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Real-training-aligned verification gate for spacetime-pid ('cpmi' default or 'rollout_spans')"
    )
    p.add_argument("--model_path", required=True, help="Path to Student Qwen2.5-Omni-7B model")
    p.add_argument("--dataset_json", required=True, help="Path to AVQA-style training JSON")
    p.add_argument("--rubric_path", default="seed", help="'seed' or path to rubrics_avqa_train.jsonl")
    p.add_argument("--system_prompt_path", default=str(REPO_ROOT / "data" / "evolving_rubric_system_prompt.md"))
    p.add_argument("--judge_model", default=os.environ.get("RUBRIC_JUDGE_MODEL", "Qwen3-Omni-30B-A3B-Instruct"))
    p.add_argument("--judge_reasoning", default=os.environ.get("RUBRIC_JUDGE_REASONING") or None)
    p.add_argument("--spacetime_pid_mode", default="cpmi", choices=("cpmi", "rollout_spans"))
    p.add_argument("--num_samples", type=int, default=24)
    p.add_argument("--target_all_correct", type=int, default=12)
    p.add_argument("--max_scan", type=int, default=80)
    p.add_argument("--num_generations", type=int, default=8)
    p.add_argument("--max_completion_length", type=int, default=500)
    p.add_argument("--topk", type=int, default=5)
    p.add_argument("--max_new", type=int, default=3)
    p.add_argument("--focus_keep_frac", type=float, default=0.22)
    p.add_argument("--k_sink", type=int, default=2)
    p.add_argument("--include_legacy_text", action="store_true", help="Also run A1_legacy_text ablation arm")
    p.add_argument("--uniform_weights", action="store_true", help="Skip Call 2 weights (for fast debugging only)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_dir", default="train_logs/verify_cpmi")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    import torch
    from qwen_omni_utils import process_mm_info
    from transformers import AutoProcessor, GenerationConfig
    from trl.data_utils import maybe_apply_chat_template

    from omni_r1 import evolving_rubric_reward as err
    from omni_r1 import rubric_reward as rr
    from omni_r1.bottleneck import (
        _compute_completion_logps_lean,
        _default_tile_for_rollouts,
        decode_intuition_from_bottleneck,
        extract_rollout_attention_summaries,
        extract_rollout_cpmi_summaries,
        extract_student_bottleneck_inputs,
        format_rollout_attention_tag,
    )
    from omni_r1.evidence import reasoning_span
    from omni_r1.load_datasets.avqa import MultiModalQADataset
    from omni_r1.omni_inputs import process_prompt, unpack_media

    use_seed = str(args.rubric_path).strip().lower() == "seed"
    if not use_seed:
        rr._load_rubrics(args.rubric_path)
    sys_prompt_default = err._load_evolve_system_prompt(args.system_prompt_path)
    if not sys_prompt_default:
        raise RuntimeError(f"Could not load system prompt: {args.system_prompt_path}")

    dataset = MultiModalQADataset(dataset_path=args.dataset_json, use_sr1=False)
    indices = list(range(len(dataset)))
    rng.shuffle(indices)

    print(f"[verify] mode={args.spacetime_pid_mode} | Loading Student model from {args.model_path} ...", flush=True)
    processor = AutoProcessor.from_pretrained(args.model_path)
    processor.do_resize = False
    if hasattr(processor, "image_processor"):
        processor.image_processor.do_resize = False
    tok = processor.tokenizer
    model = _load_student_thinker(args.model_path)
    device = next(model.parameters()).device

    # Detect patched modeling_qwen2_5_omni.py (asserts bs_audio == 1 and repeats audio internally).
    try:
        is_patched = "assert bs_audio == 1" in inspect.getsource(model.forward)
    except Exception:
        is_patched = False
    tile_audio = not is_patched
    print(f"[verify] modeling_qwen2_5_omni patched={is_patched} -> tile_audio={tile_audio}", flush=True)

    def _tile_fn(p_in: Dict[str, Any], n_rows: int) -> Dict[str, Any]:
        return _default_tile_for_rollouts(p_in, n_rows, tile_audio=tile_audio)

    gen_cfg = GenerationConfig(
        max_new_tokens=args.max_completion_length,
        do_sample=True,
        temperature=1.0,
        top_p=0.95,
        num_return_sequences=args.num_generations,
        pad_token_id=tok.pad_token_id,
    )

    arms = ["A0_baseline", "A2_form2", "A3_shuffled"]
    if args.include_legacy_text:
        arms.append("A1_legacy_text")
    arm_logs: Dict[str, Path] = {a: out_dir / a for a in arms}
    for d in arm_logs.values():
        d.mkdir(parents=True, exist_ok=True)
    arm_records: Dict[str, List[Dict[str, Any]]] = {a: [] for a in arms}
    all_correct_flags: List[bool] = []
    extract_ms_list: List[float] = []
    legacy_extract_ms: List[float] = []

    n_ac = 0
    n_mixed = 0
    target_ac = min(args.target_all_correct, args.num_samples)
    target_mixed = args.num_samples - target_ac
    scanned = 0

    for idx in indices:
        if (n_ac + n_mixed) >= args.num_samples or scanned >= args.max_scan:
            break
        scanned += 1
        sample = dataset[idx]
        sid = str(sample.get("problem_id", idx))
        rec = {"rubrics": err.DEFAULT_SEED_RUBRICS} if use_seed else rr._rubric_store.get(sid)
        if rec is None:
            continue
        media_path, kind = rr._media_of(sample, rec)
        if not media_path or not Path(media_path).exists():
            continue
        av = bool(sample.get("use_audio_in_video", False))
        sample["prompt"] = _strip_none(sample["prompt"])
        prompt_text = maybe_apply_chat_template(sample, processor)["prompt"]
        audio_in, image_in, video_in, proc_kw = unpack_media(
            process_mm_info(copy.deepcopy(sample["prompt"]), use_audio_in_video=av)
        )
        prompt_inputs = process_prompt(
            processor,
            text=[prompt_text],
            images=image_in or None,
            audios=audio_in or None,
            videos=video_in or None,
            use_audio_in_video=av,
            return_tensors="pt",
            padding=True,
            padding_side="left",
            do_resize=False,
            add_special_tokens=False,
        )
        prompt_inputs["use_audio_in_video"] = av
        # Cast floating-point tensors (e.g. float32 input_features) to bf16 to match audio_tower.conv1.
        prompt_inputs = {
            k: (
                v.to(device=device, dtype=torch.bfloat16)
                if torch.is_tensor(v) and v.is_floating_point()
                else (v.to(device) if torch.is_tensor(v) else v)
            )
            for k, v in prompt_inputs.items()
        }

        with torch.no_grad():
            seq = model.generate(**prompt_inputs, generation_config=gen_cfg)
        prompt_len = int(prompt_inputs["input_ids"].size(1))
        comp_ids = seq[:, prompt_len:]
        is_eos = comp_ids == tok.eos_token_id
        eos_idx = torch.full((is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=device)
        eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
        seq_idx = torch.arange(is_eos.size(1), device=device).expand(is_eos.size(0), -1)
        comp_mask = (seq_idx <= eos_idx.unsqueeze(1)).int()
        completions = tok.batch_decode(comp_ids, skip_special_tokens=True)

        gt_letter = (sample.get("answer") or "").strip().upper()
        if not gt_letter or len(gt_letter) > 1:
            gt_letter = _extract_answer_letter(sample.get("solution", ""))
        n_correct = sum(1 for c in completions if gt_letter and _extract_answer_letter(c) == gt_letter)
        is_ac = n_correct == len(completions)
        if is_ac and n_ac >= target_ac and (args.max_scan - scanned) > (target_mixed - n_mixed):
            continue
        if (not is_ac) and n_mixed >= target_mixed and (args.max_scan - scanned) > (target_ac - n_ac):
            continue

        full_mask = torch.cat(
            [prompt_inputs["attention_mask"].repeat(args.num_generations, 1), comp_mask.to(prompt_inputs["attention_mask"].dtype)],
            dim=1,
        )
        tiled = _tile_fn(prompt_inputs, args.num_generations)
        fwd_kw = {
            k: v for k, v in tiled.items()
            if k not in ("input_ids", "attention_mask", "second_per_grid_ts")
        }

        # Clean per-token log-probs (row-wise logsumexp, <50 MB VRAM; reused by both cpmi and oracle).
        with torch.no_grad():
            lp_clean = _compute_completion_logps_lean(
                model, seq, prompt_len, attention_mask=full_mask, **fwd_kw
            )

        # Active signal extraction + production-aligned timing
        t0 = time.perf_counter()
        if args.spacetime_pid_mode == "cpmi":
            summaries = extract_rollout_cpmi_summaries(
                model,
                processor,
                seq,
                prompt_len,
                comp_mask,
                clean_per_token_logps=lp_clean,
                attention_mask=full_mask,
                question=str(sample.get("problem", "")),
            )
        else:
            summaries = extract_rollout_attention_summaries(
                model,
                processor,
                seq,
                full_mask,
                prompt_inputs,
                prompt_len,
                comp_mask,
                process_kwargs=proc_kw,
                keep_frac=args.focus_keep_frac,
                k_sink=args.k_sink,
                tile_fn=_tile_fn,
            )
        extract_ms = (time.perf_counter() - t0) * 1000.0
        if not summaries:
            continue
        extract_ms_list.append(extract_ms)
        shuffled_summaries = _derange(summaries, rng)

        # Optional legacy text readout timing
        legacy_intuition = None
        if args.include_legacy_text:
            t1 = time.perf_counter()
            b_state = extract_student_bottleneck_inputs(
                model, processor, prompt_inputs, str(sample.get("problem", "")),
                keep_frac=0.35, k_sink=args.k_sink, audio_segments=3,
            )
            legacy_intuition = decode_intuition_from_bottleneck(
                model, processor, b_state,
                audio_wav=audio_in[0] if audio_in else None,
                speech_probe_enabled=True, max_new_tokens=40, audio_segments=3,
            )
            legacy_extract_ms.append((time.perf_counter() - t1) * 1000.0)

        # Independent non-circular Gate 3 oracle: mel-floor muted counterfactual top-5 <think> token gain.
        oracle_muted_gain: Optional[List[float]] = None
        if "input_features" in fwd_kw and torch.is_tensor(fwd_kw["input_features"]):
            feats = fwd_kw["input_features"]
            mel_floor = feats.amin(dim=-1, keepdim=True).expand_as(feats)
            fwd_muted = dict(fwd_kw)
            fwd_muted["input_features"] = mel_floor
            with torch.no_grad():
                lp_muted = _compute_completion_logps_lean(
                    model, seq, prompt_len, attention_mask=full_mask, **fwd_muted
                )
            lp_clean_cpu = lp_clean.float().cpu().tolist()
            lp_muted_cpu = lp_muted.float().cpu().tolist()
            comp_ids_cpu = comp_ids.cpu().tolist()
            n_valids = comp_mask.sum(dim=1).cpu().tolist()
            oracle_muted_gain = [
                _top5_reasoning_gain(
                    lp_clean_cpu[b], lp_muted_cpu[b], comp_ids_cpu[b], int(n_valids[b]), tok, reasoning_span
                )
                for b in range(len(completions))
            ]

        sys_prompt = err._system_prompt_for(args.system_prompt_path, kind) or sys_prompt_default
        step_idx = n_ac + n_mixed + 1
        all_correct_flags.append(is_ac)
        if is_ac:
            n_ac += 1
        else:
            n_mixed += 1

        print(
            f"[verify:{args.spacetime_pid_mode}] #{step_idx}/{args.num_samples} id={sid} "
            f"correct={n_correct}/{len(completions)} extract_ms={extract_ms:.0f}ms "
            f"tag0={format_rollout_attention_tag(summaries[0])[:110]!r}",
            flush=True,
        )

        arm_inputs = {
            "A0_baseline": (None, None),
            "A2_form2": (None, summaries),
            "A3_shuffled": (None, shuffled_summaries),
        }
        if args.include_legacy_text:
            arm_inputs["A1_legacy_text"] = (legacy_intuition, None)

        for arm in arms:
            intuition_arg, summaries_arg = arm_inputs[arm]
            arm_dir = arm_logs[arm]
            jsonl_path = arm_dir / "evolving_rubrics.jsonl"
            before_lines = len(jsonl_path.read_text().splitlines()) if jsonl_path.exists() else 0
            err._evolve_one_prompt(
                sample_id=sid,
                question=sample.get("problem", ""),
                media_path=media_path,
                static_rubrics=rec["rubrics"],
                completions_8=completions,
                model=args.judge_model,
                reasoning_effort=args.judge_reasoning,
                topk=args.topk,
                max_new=args.max_new,
                uniform_weights=args.uniform_weights,
                system_prompt=sys_prompt,
                output_dir=str(arm_dir),
                step=step_idx,
                gt_letter=gt_letter,
                kind=kind,
                intuition=intuition_arg,
                rollout_summaries=summaries_arg,
            )
            after_lines = jsonl_path.read_text().splitlines() if jsonl_path.exists() else []
            rec_out: Dict[str, Any] = json.loads(after_lines[-1]) if len(after_lines) > before_lines else {"fallback": "no_log"}
            rec_out["has_raw_leak"] = int(rec_out.get("n_telemetry_leak_dropped", 0)) > 0
            if oracle_muted_gain is not None and rec_out.get("scores"):
                rec_out["corr_oracle_muted_gain"] = _pearson(rec_out["scores"], oracle_muted_gain)
            else:
                rec_out["corr_oracle_muted_gain"] = None
            rec_out["oracle_muted_gain"] = [round(x, 5) for x in oracle_muted_gain] if oracle_muted_gain else None
            arm_records[arm].append(rec_out)

    for fp in err._log_fp_cache.values():
        fp.close()
    err._log_fp_cache.clear()

    mean_extract_ms = round(sum(extract_ms_list) / max(1, len(extract_ms_list)), 2)
    summary: Dict[str, Any] = {
        "config": vars(args),
        "n_groups_evaluated": len(all_correct_flags),
        "n_all_correct": sum(1 for x in all_correct_flags if x),
        "mean_extract_ms": mean_extract_ms,
        "mean_legacy_extract_ms": round(sum(legacy_extract_ms) / max(1, len(legacy_extract_ms)), 2) if legacy_extract_ms else None,
        "arms": {a: _summarize_arm(arm_records[a], all_correct_flags) for a in arms},
    }

    a0 = summary["arms"]["A0_baseline"]
    a2 = summary["arms"]["A2_form2"]
    a3 = summary["arms"]["A3_shuffled"]
    c0 = a0.get("mean_within_group_corr_oracle_muted_gain")
    c2 = a2.get("mean_within_group_corr_oracle_muted_gain")
    c3 = a3.get("mean_within_group_corr_oracle_muted_gain")
    gates = {
        "gate1_anti_collapse": a2.get("zero_disc_rate", 1.0) <= a0.get("zero_disc_rate", 0.0) + 0.05,
        "gate2_zero_raw_leak": a2.get("telemetry_leak_rate", 1.0) == 0.0,
        "gate3_grounding_beats_base_and_shuffled": (
            c0 is not None and c2 is not None and c3 is not None and c2 > c0 and c2 > c3
        ),
        "gate4_latency_under_500ms": mean_extract_ms < 500.0,
    }
    summary["gates"] = gates
    summary["OVERALL_PASS"] = all(gates.values())

    (out_dir / "verify_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(f"\n=== SPACETIME-PID ({args.spacetime_pid_mode}) TRANSFERABLE VERIFICATION SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0 if summary["OVERALL_PASS"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
