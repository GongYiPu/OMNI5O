#!/usr/bin/env python3
"""Gate-2 A/B/C verification for `heard_rubric` ("可以听错，但没听到的不能说").

Compares three Judge conditions on IDENTICAL (media, question, GT, T1..T8):
  - no_tags       : clean baseline (no clause tags, no tag instructions)
  - true_tags     : real K-swap-max [HEARD]/[NOT_HEARD] clause tags
  - shuffled_tags : count-preserving deranged tags across all clauses

Two-phase execution (VRAM-friendly even on 2-4 GPU nodes):
  - Phase 1: Load Student model once, generate G=8 rollouts per sample, run
    question-free K-swap-max clause tagging via `MediaKVRingBuffer`, then free
    Student GPU memory completely.
  - Phase 2: Call the real Judge endpoint (`JUDGE_BACKEND=openai` or `gemini`)
    using production `build_heard_rubric_messages` + `evaluate_heard_rubric_response`
    for `no_tags`, `true_tags`, and `shuffled_tags`.

Prioritizes known Lab696 diagnostic IDs (including frog clip `avqa-train-fill-015688`)
when present in `--dataset_json`, then balances remaining slots across `all_correct`
(8/8) and `mixed` (1..7/8) rollout groups.

Outputs written to `--out_dir`:
  - `gate2_summary.json`
  - `gate2_details.jsonl`
  - `gate2_report.md`
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from omni_r1.heard_rubric import (
    MediaKVRingBuffer,
    _call_heard_judge,
    _clean_media_path,
    build_heard_rubric_messages,
    derange_clause_tags,
    evaluate_heard_rubric_response,
    tag_rollout_clauses_4swap,
)
from omni_r1.load_datasets.avqa import PROMPTS, infer_modality, media_element
from omni_r1.omni_inputs import process_prompt, unpack_media
from omni_r1.rubric_reward import _media_parts

LAB696_PRIORITY_IDS: Tuple[str, ...] = (
    "avqa-train-fill-015688",  # frog clip misheard as electronic tone by 30B Judge
    "avqa-train-038234",
    "avqa-train-fill-016548",
    "avqa-train-008178",
    "avqa-train-004652",
    "avqa-train-fill-029832",
    "avqa-train-fill-025140",
    "avqa-train-031106",
    "avqa-train-027246",
)

_ANS_RE = re.compile(r"<answer>\s*([A-Fa-f])\s*</answer>", re.IGNORECASE)


def _extract_answer_letter(text: str) -> str:
    m = _ANS_RE.search(text or "")
    return m.group(1).upper() if m else ""


def _load_records(dataset_json: str) -> Tuple[List[Dict[str, Any]], Path]:
    p = Path(dataset_json).resolve()
    root = p.parent
    if p.suffix.lower() == ".jsonl":
        recs = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        data = json.loads(p.read_text(encoding="utf-8"))
        recs = data if isinstance(data, list) else data.get("data", [])
    return recs, root


def _record_media_info(rec: Dict[str, Any], root: Path) -> Tuple[str, str, bool]:
    modality = infer_modality(rec)
    raw = rec.get(f"{modality}_path") or rec.get("media_path") or rec.get("audio") or ""
    clean = _clean_media_path(raw)
    if clean and not os.path.isabs(clean):
        clean = str((root / clean).resolve())
    use_av = modality == "video" and bool(rec.get("use_audio_in_video", False))
    kind = "video+audio" if use_av else modality
    return clean, kind, use_av


def _record_gt_letter(rec: Dict[str, Any]) -> str:
    ans = str(rec.get("answer") or "").strip().upper()
    if ans and len(ans) == 1:
        return ans
    sol = str(rec.get("solution") or "")
    m = _ANS_RE.search(sol)
    return m.group(1).upper() if m else ans


def _load_student_thinker(model_path: str):
    import torch
    from transformers import AutoProcessor, Qwen2_5OmniModel, Qwen2_5OmniThinkerForConditionalGeneration

    attn_impl = "flash_attention_2" if importlib.util.find_spec("flash_attn") else "sdpa"
    cfg_path = Path(model_path) / "config.json"
    is_full = False
    if cfg_path.exists():
        is_full = "thinker_config" in json.loads(cfg_path.read_text(encoding="utf-8"))
    processor = AutoProcessor.from_pretrained(model_path)
    if is_full and os.environ.get("USE_THINKER") != "1":
        full_model = Qwen2_5OmniModel.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            attn_implementation=attn_impl,
            low_cpu_mem_usage=True,
        )
        model = full_model.thinker
        del full_model
        gc.collect()
    else:
        model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            attn_implementation=attn_impl,
            low_cpu_mem_usage=True,
        )
    model = model.to("cuda:0").eval()
    torch.cuda.empty_cache()
    return model, processor, attn_impl


def _generate_rollouts(
    model,
    processor,
    question: str,
    media_path: str,
    kind: str,
    num_generations: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> List[str]:
    import torch
    from qwen_omni_utils import process_mm_info
    from transformers import GenerationConfig

    base_mod = "video" if kind.startswith("video") else kind
    use_av = kind == "video+audio"
    prompts = PROMPTS[base_mod]
    conv = [
        {"role": "system", "content": [{"type": "text", "text": prompts["system"]}]},
        {
            "role": "user",
            "content": [
                media_element(base_mod, media_path),
                {"type": "text", "text": prompts["baseline"].format(Question=question)},
            ],
        },
    ]
    text = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
    audio_in, image_in, video_in, _ = unpack_media(process_mm_info(conv, use_audio_in_video=use_av))
    p_in = process_prompt(
        processor,
        text=[text],
        images=image_in if image_in else None,
        audios=audio_in if audio_in else None,
        videos=video_in if video_in else None,
        use_audio_in_video=use_av,
        return_tensors="pt",
        padding=True,
        padding_side="left",
        do_resize=False,
        add_special_tokens=False,
    )
    dtype = next((p.dtype for p in model.parameters() if p.is_floating_point()), torch.bfloat16)
    p_in = {
        k: (v.to("cuda:0", dtype) if torch.is_tensor(v) and v.is_floating_point() else (v.to("cuda:0") if torch.is_tensor(v) else v))
        for k, v in p_in.items()
    }
    tok = processor.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    gen_cfg = GenerationConfig(
        max_new_tokens=max_new_tokens,
        do_sample=(temperature > 0),
        temperature=temperature if temperature > 0 else 1.0,
        top_p=top_p,
        num_return_sequences=num_generations,
        pad_token_id=pad_id,
    )
    with torch.no_grad():
        seq = model.generate(**p_in, generation_config=gen_cfg)
    p_len = int(p_in["input_ids"].size(1))
    return tok.batch_decode(seq[:, p_len:], skip_special_tokens=True)


def _summarize_arm(arm_records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(arm_records)
    if n == 0:
        return {"n_samples": 0}
    tot_active = sum(r["n_active_neg"] for r in arm_records)
    tot_leak = sum(r["dropped_leak_count"] for r in arm_records)
    tot_unver_rub = sum(r["dropped_unverified_rubric_count"] for r in arm_records)
    tot_q_claims = sum(r["quote_total_claims"] for r in arm_records)
    tot_q_ver = sum(r["quote_verified_claims"] for r in arm_records)
    tot_on_heard = sum(r["verified_quotes_on_heard"] for r in arm_records)
    tot_on_unheard = sum(r["verified_quotes_on_unheard"] for r in arm_records)
    tot_mixed = sum(r["verified_quotes_mixed"] for r in arm_records)
    tot_unknown = sum(r["verified_quotes_unknown"] for r in arm_records)
    tot_f1 = sum(sum(r["f1_viol"]) for r in arm_records)
    tot_rollouts = sum(len(r["f1_viol"]) for r in arm_records)
    n_with_neg = sum(1 for r in arm_records if r["n_active_neg"] > 0)
    raw_neg_rubs = tot_active + tot_leak + tot_unver_rub
    return {
        "n_samples": n,
        "pct_samples_with_active_neg": round(100.0 * n_with_neg / n, 2),
        "mean_active_neg_rubrics": round(tot_active / n, 3),
        "quote_total_claims": tot_q_claims,
        "quote_verified_claims": tot_q_ver,
        "quote_verification_pass_rate": round(100.0 * tot_q_ver / max(1, tot_q_claims), 2),
        "tag_leakage_dropped": tot_leak,
        "tag_leakage_rate": round(100.0 * tot_leak / max(1, raw_neg_rubs), 2),
        "dropped_unverified_rubrics": tot_unver_rub,
        "verified_quotes_on_heard": tot_on_heard,
        "verified_quotes_on_unheard": tot_on_unheard,
        "verified_quotes_mixed": tot_mixed,
        "verified_quotes_unknown": tot_unknown,
        "heard_falsely_penalized_rate": round(100.0 * tot_on_heard / max(1, tot_q_ver), 2),
        "unheard_targeted_share": round(100.0 * tot_on_unheard / max(1, tot_q_ver), 2),
        "f1_no_evidence_violation_rate": round(100.0 * tot_f1 / max(1, tot_rollouts), 2),
    }


def _write_report(out_dir: Path, summary: Dict[str, Any], details: Sequence[Dict[str, Any]]) -> None:
    lines = [
        "# Gate-2 Verification Report: `no_tags` vs `true_tags` vs `shuffled_tags`",
        "",
        f"- **Samples evaluated**: {summary['n_samples']} (priority Lab696 found: {summary['priority_ids_found']})",
        f"- **Student**: `{summary['model_path']}` (attn=`{summary['attn_impl']}`, K_swap=`{summary['k_swaps']}`)",
        f"- **Judge**: `{summary['judge_model']}` (backend=`{summary['judge_backend']}`)",
        f"- **Overall HEARD clause ratio**: {summary['heard_clause_ratio']}% ({summary['total_heard_clauses']}/{summary['total_clauses']})",
        "",
        "## Aggregate Metrics",
        "",
        "| Arm | Active Neg/Q | Quote Pass % | Tag Leak % | **HEARD Penalized % (lower better)** | **NOT_HEARD Targeted % (higher better)** | F1 Viol % |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ("no_tags", "true_tags", "shuffled_tags"):
        m = summary["arms"].get(arm, {})
        if not m or m.get("n_samples", 0) == 0:
            lines.append(f"| `{arm}` | - | - | - | - | - | - |")
            continue
        lines.append(
            f"| `{arm}` | {m['mean_active_neg_rubrics']:.2f} | {m['quote_verification_pass_rate']:.1f}% | "
            f"{m['tag_leakage_rate']:.1f}% | **{m['heard_falsely_penalized_rate']:.1f}%** | "
            f"**{m['unheard_targeted_share']:.1f}%** | {m['f1_no_evidence_violation_rate']:.1f}% |"
        )

    lines.extend(["", "## Qualitative Side-by-Side Cases", ""])
    shown = []
    for d in details:
        if d["sample_id"] in LAB696_PRIORITY_IDS:
            shown.append(d)
    for d in details:
        if d in shown:
            continue
        a_no = d["arms"].get("no_tags", {}).get("n_active_neg", 0)
        a_tr = d["arms"].get("true_tags", {}).get("n_active_neg", 0)
        h_no = d["arms"].get("no_tags", {}).get("verified_quotes_on_heard", 0)
        h_tr = d["arms"].get("true_tags", {}).get("verified_quotes_on_heard", 0)
        if (a_no != a_tr) or (h_no != h_tr):
            shown.append(d)
        if len(shown) >= 8:
            break

    for d in shown[:8]:
        lines.append(f"### `{d['sample_id']}` (gt={d['gt_letter']}, correct={d['n_correct']}/{d['n_rollouts']})")
        lines.append(f"> {d['question'].replace(chr(10), ' / ')}")
        lines.append("")
        for arm in ("no_tags", "true_tags", "shuffled_tags"):
            ar = d["arms"].get(arm)
            if not ar:
                lines.append(f"- **`{arm}`**: failed/missing")
                continue
            negs = ar.get("active_neg_rubrics", [])
            if not negs:
                lines.append(f"- **`{arm}`**: `[]` (0 active negative rubrics; heard_pen={ar['verified_quotes_on_heard']}, unheard_pen={ar['verified_quotes_on_unheard']})")
            else:
                crit_s = "; ".join(f"`{nr['id']}` {nr['criterion']} ({len(nr['verified_quotes'])}q)" for nr in negs)
                lines.append(f"- **`{arm}`**: {crit_s} (heard_pen={ar['verified_quotes_on_heard']}, unheard_pen={ar['verified_quotes_on_unheard']})")
        lines.append("")

    (out_dir / "gate2_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="Gate-2 A/B/C verification for heard_rubric")
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--dataset_json", required=True)
    ap.add_argument("--out_dir", default="train_logs/gate2_heard_rubric")
    ap.add_argument("--num_samples", type=int, default=24)
    ap.add_argument("--target_all_correct", type=int, default=12)
    ap.add_argument("--num_generations", type=int, default=8)
    ap.add_argument("--max_new_tokens", type=int, default=500)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--heard_swap_k", type=int, default=4)
    ap.add_argument("--max_neg", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--judge_model", default=os.environ.get("RUBRIC_JUDGE_MODEL", "Qwen3-Omni-30B-A3B-Instruct"))
    ap.add_argument("--judge_reasoning", default=os.environ.get("RUBRIC_JUDGE_REASONING") or None)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    records, root = _load_records(args.dataset_json)
    id_to_rec = {str(r.get("id") or r.get("problem_id") or i): r for i, r in enumerate(records)}

    priority_queue: List[Dict[str, Any]] = []
    priority_ids_found: List[str] = []
    for pid in LAB696_PRIORITY_IDS:
        r = id_to_rec.get(pid)
        if r is None:
            continue
        mp, _, _ = _record_media_info(r, root)
        if mp and os.path.exists(mp):
            priority_queue.append(r)
            priority_ids_found.append(pid)

    other_recs = [r for r in records if str(r.get("id") or r.get("problem_id") or "") not in set(priority_ids_found)]
    rng.shuffle(other_recs)

    # Pre-build lightweight dataset list for ring-buffer warmup
    ds_warm: List[Dict[str, Any]] = []
    for r in records[:2000]:
        mp, kind, use_av = _record_media_info(r, root)
        if mp and os.path.exists(mp):
            ds_warm.append({"media_path": mp, "modality": kind.split("+")[0], "use_audio_in_video": use_av})

    print(f"[gate2] priority Lab696 IDs found ({len(priority_ids_found)}): {priority_ids_found}", flush=True)
    print(f"[gate2] Phase 1: loading student {args.model_path} ...", flush=True)
    model, processor, attn_impl = _load_student_thinker(args.model_path)
    ring = MediaKVRingBuffer(k_swaps=args.heard_swap_k)

    # Phase 1: rollout + 4swap_max tagging
    target_all = min(args.target_all_correct, args.num_samples)
    target_mix = max(0, args.num_samples - target_all)
    n_all = 0
    n_mix = 0
    phase1_items: List[Dict[str, Any]] = []

    import torch
    torch.manual_seed(args.seed)

    candidate_stream = priority_queue + other_recs
    scan_limit = min(len(candidate_stream), max(args.num_samples * 6, 120))
    for r in candidate_stream[:scan_limit]:
        if len(phase1_items) >= args.num_samples:
            break
        sid = str(r.get("id") or r.get("problem_id") or len(phase1_items))
        is_prio = sid in priority_ids_found
        mp, kind, _ = _record_media_info(r, root)
        if not mp or not os.path.exists(mp):
            continue
        question = str(r.get("question") or r.get("problem") or "")
        gt = _record_gt_letter(r)
        if not question:
            continue

        t0 = time.monotonic()
        comps = _generate_rollouts(
            model, processor, question, mp, kind,
            num_generations=args.num_generations,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
        )
        n_corr = sum(1 for c in comps if gt and _extract_answer_letter(c) == gt)
        is_all = (n_corr == len(comps))
        if not is_prio:
            if is_all and n_all >= target_all:
                continue
            if (not is_all) and n_mix >= target_mix:
                continue
        if is_all:
            n_all += 1
        else:
            n_mix += 1

        t_tag = time.monotonic()
        tagged = tag_rollout_clauses_4swap(
            model, processor, comps, mp, kind=kind,
            ring_buffer=ring, dataset=ds_warm, k_swaps=args.heard_swap_k,
        )
        tag_ms = 1000.0 * (time.monotonic() - t_tag)
        tot_cl = sum(len(cl) for cl in tagged)
        hd_cl = sum(1 for cl in tagged for it in cl if it.get("heard"))
        print(
            f"[gate2][P1 {len(phase1_items)+1}/{args.num_samples}] {sid} "
            f"corr={n_corr}/{len(comps)} prio={is_prio} heard={hd_cl}/{tot_cl} "
            f"tag_ms={tag_ms:.0f} total_s={time.monotonic()-t0:.1f}",
            flush=True,
        )
        phase1_items.append(
            {
                "sample_id": sid,
                "question": question,
                "media_path": mp,
                "kind": kind,
                "gt_letter": gt,
                "n_correct": n_corr,
                "n_rollouts": len(comps),
                "completions": comps,
                "true_tags": tagged,
                "tag_ms": round(tag_ms, 1),
            }
        )

    # Free Student GPU memory before Phase 2 Judge calls.
    del model, ring
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(
        f"[gate2] Phase 2: judging {len(phase1_items)} samples x 3 arms "
        f"(model={args.judge_model}, backend={os.environ.get('JUDGE_BACKEND', 'gemini')})",
        flush=True,
    )

    arm_lists: Dict[str, List[Dict[str, Any]]] = {"no_tags": [], "true_tags": [], "shuffled_tags": []}
    details: List[Dict[str, Any]] = []
    details_fp = open(out_dir / "gate2_details.jsonl", "w", encoding="utf-8")

    for idx, item in enumerate(phase1_items, 1):
        mp_parts = _media_parts(item["media_path"], item["kind"])
        shuf_tags = derange_clause_tags(item["true_tags"], rng=rng)
        arm_inputs = [
            ("no_tags", "none", None),
            ("true_tags", "true", item["true_tags"]),
            ("shuffled_tags", "shuffled", shuf_tags),
        ]
        row_arms: Dict[str, Any] = {}
        for arm_name, t_mode, t_data in arm_inputs:
            msgs = build_heard_rubric_messages(
                question=item["question"],
                completions_8=item["completions"],
                rollouts_tagged=t_data,
                media_parts=mp_parts,
                max_neg=args.max_neg,
                gt_text=item["gt_letter"],
                kind=item["kind"],
                tag_mode=t_mode,
            )
            parsed, err = _call_heard_judge(msgs, args.judge_model, args.judge_reasoning)
            if parsed is None:
                row_arms[arm_name] = {"error": err}
                print(f"[gate2][P2 {idx}/{len(phase1_items)}] {item['sample_id']} {arm_name}: FAIL ({err[:80]})", flush=True)
                continue
            # Always evaluate overlap against TRUE tags so `heard_falsely_penalized_rate`
            # is apples-to-apples across no_tags / true_tags / shuffled_tags!
            ev = evaluate_heard_rubric_response(
                parsed_json=parsed,
                completions_8=item["completions"],
                rollouts_tagged=item["true_tags"],
                max_neg=args.max_neg,
            )
            ar = {
                "n_active_neg": len(ev["active_neg_rubrics"]),
                "denom": ev["denom"],
                "f1_viol": ev["f1_viol"],
                "viol_ratios": [round(x, 4) for x in ev["viol_ratios"]],
                "active_neg_rubrics": ev["active_neg_rubrics"],
                "dropped_leak_count": ev["dropped_leak_count"],
                "dropped_unverified_rubric_count": ev["dropped_unverified_rubric_count"],
                "quote_total_claims": ev["quote_total_claims"],
                "quote_verified_claims": ev["quote_verified_claims"],
                "verified_quotes_on_heard": ev["verified_quotes_on_heard"],
                "verified_quotes_on_unheard": ev["verified_quotes_on_unheard"],
                "verified_quotes_mixed": ev["verified_quotes_mixed"],
                "verified_quotes_unknown": ev["verified_quotes_unknown"],
            }
            arm_lists[arm_name].append(ar)
            row_arms[arm_name] = ar
            print(
                f"[gate2][P2 {idx}/{len(phase1_items)}] {item['sample_id']} {arm_name:13s}: "
                f"neg={ar['n_active_neg']} q={ar['quote_verified_claims']}/{ar['quote_total_claims']} "
                f"on_heard={ar['verified_quotes_on_heard']} on_unheard={ar['verified_quotes_on_unheard']}",
                flush=True,
            )

        rec_out = {
            "sample_id": item["sample_id"],
            "question": item["question"],
            "media_path": item["media_path"],
            "kind": item["kind"],
            "gt_letter": item["gt_letter"],
            "n_correct": item["n_correct"],
            "n_rollouts": item["n_rollouts"],
            "tag_ms": item["tag_ms"],
            "arms": row_arms,
        }
        details.append(rec_out)
        details_fp.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
        details_fp.flush()

    details_fp.close()

    total_clauses = sum(len(cl) for it in phase1_items for cl in it["true_tags"])
    total_heard = sum(1 for it in phase1_items for cl in it["true_tags"] for c in cl if c.get("heard"))
    summary = {
        "n_samples": len(phase1_items),
        "priority_ids_found": priority_ids_found,
        "model_path": args.model_path,
        "attn_impl": attn_impl,
        "k_swaps": args.heard_swap_k,
        "judge_model": args.judge_model,
        "judge_backend": os.environ.get("JUDGE_BACKEND", "gemini"),
        "total_clauses": total_clauses,
        "total_heard_clauses": total_heard,
        "heard_clause_ratio": round(100.0 * total_heard / max(1, total_clauses), 2),
        "arms": {k: _summarize_arm(v) for k, v in arm_lists.items()},
    }
    (out_dir / "gate2_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_report(out_dir, summary, details)
    print(f"[gate2] DONE -> {out_dir}/gate2_report.md", flush=True)
    print(json.dumps(summary["arms"], indent=2), flush=True)


if __name__ == "__main__":
    main()
