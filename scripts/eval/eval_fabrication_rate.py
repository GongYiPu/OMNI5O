#!/usr/bin/env python3
"""Evaluate Accuracy + Fabrication Rate (`编造率`) on a Student checkpoint.

Generates 1 greedy response per question (default `temperature=0.0`), tags
reasoning clauses via question-free `K-swap-max` (`K=4`), runs the single-call
quote-verified fabrication audit with the Judge endpoint, and reports:
  - Task Accuracy (%)
  - Fabrication Rate (`编造率`, %): % of responses with >= 1 Python-verified
    unperceived fabrication rubric violation
  - Mean Verified Fabrications per Response
  - Empty-Evidence Rate (F1 violation %)
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from omni_r1.heard_rubric import (
    MediaKVRingBuffer,
    _call_heard_judge,
    _clean_media_path,
    build_heard_rubric_messages,
    evaluate_heard_rubric_response,
    tag_rollout_clauses_4swap,
)
from omni_r1.load_datasets.avqa import PROMPTS, infer_modality, media_element
from omni_r1.omni_inputs import process_prompt, unpack_media
from omni_r1.rubric_reward import _media_parts

_ANS_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL | re.IGNORECASE)


def _extract_answer(text: str) -> str:
    m = _ANS_RE.search(text or "")
    return m.group(1).strip().upper() if m else ""


def _load_records(path_str: str) -> Tuple[List[Dict[str, Any]], Path]:
    p = Path(path_str).resolve()
    if p.suffix.lower() == ".jsonl":
        recs = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        data = json.loads(p.read_text(encoding="utf-8"))
        recs = data if isinstance(data, list) else data.get("data", [])
    return recs, p.parent


def _resolve_media(rec: Dict[str, Any], root: Path) -> Tuple[str, str]:
    modality = infer_modality(rec)
    raw = rec.get(f"{modality}_path") or rec.get("media_path") or rec.get("audio") or ""
    clean = _clean_media_path(raw)
    if clean and not os.path.isabs(clean):
        clean = str((root / clean).resolve())
    kind = "video+audio" if (modality == "video" and bool(rec.get("use_audio_in_video", False))) else modality
    return clean, kind


def _load_model(model_path: str):
    import torch
    from transformers import AutoProcessor, Qwen2_5OmniModel, Qwen2_5OmniThinkerForConditionalGeneration

    attn_impl = "flash_attention_2" if importlib.util.find_spec("flash_attn") else "sdpa"
    cfg_path = Path(model_path) / "config.json"
    is_full = cfg_path.exists() and ("thinker_config" in json.loads(cfg_path.read_text(encoding="utf-8")))
    processor = AutoProcessor.from_pretrained(model_path)
    if is_full and os.environ.get("USE_THINKER") != "1":
        full = Qwen2_5OmniModel.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, attn_implementation=attn_impl, low_cpu_mem_usage=True
        )
        model = full.thinker
        del full
        gc.collect()
    else:
        model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, attn_implementation=attn_impl, low_cpu_mem_usage=True
        )
    model = model.to("cuda:0").eval()
    torch.cuda.empty_cache()
    return model, processor


def main():
    ap = argparse.ArgumentParser(description="Evaluate Accuracy + Fabrication Rate")
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--dataset_json", required=True)
    ap.add_argument("--out_dir", default="train_logs/eval_fabrication")
    ap.add_argument("--max_samples", type=int, default=200)
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--heard_swap_k", type=int, default=4)
    ap.add_argument("--max_neg", type=int, default=3)
    ap.add_argument("--judge_model", default=os.environ.get("RUBRIC_JUDGE_MODEL", "Qwen3-Omni-30B-A3B-Instruct"))
    ap.add_argument("--judge_reasoning", default=os.environ.get("RUBRIC_JUDGE_REASONING") or None)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    recs, root = _load_records(args.dataset_json)
    if args.max_samples > 0:
        recs = recs[: args.max_samples]

    ds_warm = []
    for r in recs[:100]:
        mp, kind = _resolve_media(r, root)
        if mp and os.path.exists(mp):
            ds_warm.append({"media_path": mp, "modality": kind.split("+")[0], "use_audio_in_video": kind == "video+audio"})

    import torch
    from qwen_omni_utils import process_mm_info
    from transformers import GenerationConfig

    model, processor = _load_model(args.model_path)
    ring = MediaKVRingBuffer(k_swaps=args.heard_swap_k)
    tok = processor.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    gen_cfg = GenerationConfig(
        max_new_tokens=args.max_new_tokens,
        do_sample=(args.temperature > 0),
        temperature=args.temperature if args.temperature > 0 else 1.0,
        pad_token_id=pad_id,
    )

    items: List[Dict[str, Any]] = []
    for idx, r in enumerate(recs):
        mp, kind = _resolve_media(r, root)
        if not mp or not os.path.exists(mp):
            continue
        q = str(r.get("question") or r.get("problem") or "")
        gt = str(r.get("answer") or "").strip().upper()
        if not gt:
            gt = _extract_answer(str(r.get("solution") or ""))
        base_mod = "video" if kind.startswith("video") else kind
        use_av = kind == "video+audio"
        prompts = PROMPTS[base_mod]
        conv = [
            {"role": "system", "content": [{"type": "text", "text": prompts["system"]}]},
            {"role": "user", "content": [media_element(base_mod, mp), {"type": "text", "text": prompts["baseline"].format(Question=q)}]},
        ]
        txt = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        a_in, i_in, v_in, _ = unpack_media(process_mm_info(conv, use_audio_in_video=use_av))
        p_in = process_prompt(
            processor, text=[txt], images=i_in or None, audios=a_in or None, videos=v_in or None,
            use_audio_in_video=use_av, return_tensors="pt", padding=True, padding_side="left",
            do_resize=False, add_special_tokens=False,
        )
        dtype = next((p.dtype for p in model.parameters() if p.is_floating_point()), torch.bfloat16)
        p_in = {k: (v.to("cuda:0", dtype) if torch.is_tensor(v) and v.is_floating_point() else (v.to("cuda:0") if torch.is_tensor(v) else v)) for k, v in p_in.items()}
        with torch.no_grad():
            seq = model.generate(**p_in, generation_config=gen_cfg)
        comp = tok.decode(seq[0, p_in["input_ids"].size(1):], skip_special_tokens=True)
        tagged = tag_rollout_clauses_4swap(
            model, processor, [comp], mp, kind=kind, ring_buffer=ring, dataset=ds_warm, k_swaps=args.heard_swap_k
        )
        pred = _extract_answer(comp)
        items.append({
            "sample_id": str(r.get("id") or r.get("problem_id") or idx),
            "question": q,
            "media_path": mp,
            "kind": kind,
            "gt": gt,
            "pred": pred,
            "correct": bool(gt and pred == gt),
            "completion": comp,
            "tagged": tagged,
        })

    del model, ring
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    n_eval = 0
    n_corr = 0
    n_fab = 0
    tot_fab_claims = 0
    n_f1 = 0
    n_judge_fail = 0
    out_fp = open(out_dir / "fabrication_details.jsonl", "w", encoding="utf-8")

    for it in items:
        mp_parts = _media_parts(it["media_path"], it["kind"])
        msgs = build_heard_rubric_messages(
            question=it["question"],
            completions_8=[it["completion"]],
            rollouts_tagged=it["tagged"],
            media_parts=mp_parts,
            max_neg=args.max_neg,
            gt_text=it["gt"],
            kind=it["kind"],
            tag_mode="true",
        )
        parsed, err = _call_heard_judge(msgs, args.judge_model, args.judge_reasoning)
        if parsed is None:
            n_judge_fail += 1
            out_fp.write(json.dumps({**{k: it[k] for k in ("sample_id", "gt", "pred", "correct")}, "judge_error": err}, ensure_ascii=False) + "\n")
            continue
        ev = evaluate_heard_rubric_response(parsed, [it["completion"]], rollouts_tagged=it["tagged"], max_neg=args.max_neg)
        n_eval += 1
        if it["correct"]:
            n_corr += 1
        fab_cnt = sum(nr["verified_bits"][0] for nr in ev["active_neg_rubrics"])
        if fab_cnt > 0:
            n_fab += 1
        tot_fab_claims += fab_cnt
        if ev["f1_viol"][0]:
            n_f1 += 1
        out_fp.write(json.dumps({
            "sample_id": it["sample_id"],
            "gt": it["gt"],
            "pred": it["pred"],
            "correct": it["correct"],
            "verified_fab_count": fab_cnt,
            "f1_viol": bool(ev["f1_viol"][0]),
            "active_neg_rubrics": ev["active_neg_rubrics"],
        }, ensure_ascii=False) + "\n")

    out_fp.close()
    summary = {
        "model_path": args.model_path,
        "dataset_json": args.dataset_json,
        "judge_model": args.judge_model,
        "n_total": len(items),
        "n_evaluated": n_eval,
        "n_judge_fail": n_judge_fail,
        "accuracy": round(100.0 * n_corr / max(1, n_eval), 2),
        "fabrication_rate": round(100.0 * n_fab / max(1, n_eval), 2),
        "mean_verified_fabrications": round(tot_fab_claims / max(1, n_eval), 3),
        "empty_evidence_rate": round(100.0 * n_f1 / max(1, n_eval), 2),
    }
    (out_dir / "fabrication_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
