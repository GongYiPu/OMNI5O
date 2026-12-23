#!/usr/bin/env python3
"""Build evidence cards offline (EvidenceResolver of the teacher-rubric design).

Per sample, run the frozen Qwen2.5-Omni thinker once on (media, question), read
the post-RoPE Q / K of selected layers / heads, form E = A_mm · A_mq (media->media
then media->question attention, as in the design document; --mma_forward runs the
model under AKI's modality-mutual attention mask), resolve image regions / video
segments / audio segments and save their crops / frames / clips. Writes the JSONL
read by `--evidence_path` of the teacher_rubric reward:

    {"id", "modality", "media_path", "use_audio_in_video", "cards": [EvidenceCard...]}

    python scripts/build_evidence_cards.py --model_path /path/to/Qwen2.5-Omni-7B \\
        --datasets_json src/datasets_evolve.json --dataset ImageQA \\
        --output evidence_imageqa.jsonl --media_dir evidence_media/imageqa
"""
import argparse
import json
import os
import sys
from dataclasses import asdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from omni_r1.evidence import (  # noqa: E402
    DEFAULT_RESOLVER, QKRecorder, attention_evidence, audio_token_counts, build_token_meta, describe_cards,
    mma_attention_mask, question_positions, resolve_cards,
)


def load_model(path, thinker_checkpoint, dtype):
    import torch
    from transformers import Qwen2_5OmniModel
    from transformers.models.qwen2_5_omni import Qwen2_5OmniThinkerForConditionalGeneration

    kw = {"torch_dtype": getattr(torch, dtype), "attn_implementation": "sdpa"}
    if thinker_checkpoint:  # e.g. a GRPO checkpoint saved from the thinker
        model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(path, **kw)
    else:
        model = Qwen2_5OmniModel.from_pretrained(path, **kw).thinker
    return model.eval().requires_grad_(False)


def main():
    p = argparse.ArgumentParser(description="Build attention evidence cards for teacher-rubric judging.")
    p.add_argument("--model_path", required=True)
    p.add_argument("--thinker_checkpoint", action="store_true", help="model_path holds a thinker-only checkpoint")
    p.add_argument("--datasets_json", default="src/datasets_evolve.json")
    p.add_argument("--dataset", required=True, help="dataset name in --datasets_json (AVQA, ImageQA, VideoR1, ...)")
    p.add_argument("--output", required=True)
    p.add_argument("--media_dir", required=True, help="where crops / frames / clips are written")
    p.add_argument("--layers", type=int, nargs="+", default=[10, 12, 14, 16])
    p.add_argument("--heads", type=int, nargs="*", default=None, help="query heads (default: all)")
    p.add_argument("--e_norm", choices=["block", "joint"], default="block",
                   help="block: the design's per-block softmax of A_mm / A_mq, weight = max_j E; "
                        "joint: AKI attention slices (one softmax over the MMA-visible keys), weight = sum_j E")
    p.add_argument("--mma_forward", action=argparse.BooleanOptionalAction, default=False,
                   help="run the frozen model under AKI's modality-mutual attention mask (meant for an "
                        "MMA-finetuned extractor); default: plain causal forward, A_mq read from its Q/K")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, default=0)
    temporal_aliases = {"audio_gap": ["--temporal_gap"], "audio_pad": ["--temporal_pad"]}
    for k, v in DEFAULT_RESOLVER.items():
        p.add_argument(f"--{k}", *temporal_aliases.get(k, []), type=type(v), default=v)
    args = p.parse_args()
    args.media_dir = os.path.abspath(args.media_dir)  # training reads the files from another cwd

    import torch
    from qwen_omni_utils import process_mm_info
    from transformers import AutoProcessor

    from omni_r1.load_datasets import MultiModalQADataset, VideoR1Dataset

    with open(args.datasets_json) as f:
        ds_path = json.load(f)[args.dataset]
    ds = VideoR1Dataset(dataset_path=ds_path) if args.dataset == "VideoR1" else \
        MultiModalQADataset(dataset_path=ds_path, use_sr1=False)
    processor = AutoProcessor.from_pretrained(args.model_path)
    processor.image_processor.do_resize = False  # qwen_omni_utils already resized, as in training
    tok = processor.tokenizer
    model = load_model(args.model_path, args.thinker_checkpoint, args.dtype).to(args.device)
    cfg_m = model.config
    token_ids = {"image": cfg_m.image_token_index, "video": cfg_m.video_token_index, "audio": cfg_m.audio_token_index}
    end_id = tok.convert_tokens_to_ids("<|im_end|>")
    resolver_cfg = {k: getattr(args, k) for k in DEFAULT_RESOLVER}
    recorder = QKRecorder(model, args.layers)

    done = set()
    if os.path.exists(args.output):
        with open(args.output) as f:
            done = {json.loads(line)["id"] for line in f if line.strip()}
    n = min(len(ds), args.limit) if args.limit else len(ds)
    with open(args.output, "a", encoding="utf-8") as out:
        for i in range(n):
            item = ds[i]
            sid = str(item["problem_id"])
            if sid in done:
                continue
            av = bool(item.get("use_audio_in_video"))
            text = processor.apply_chat_template(item["prompt"], add_generation_prompt=True, tokenize=False)
            text = text[0] if isinstance(text, list) else text
            mm = process_mm_info(item["prompt"], use_audio_in_video=av)
            audios, images, videos = mm[:3]
            meta = mm[3] if len(mm) > 3 and isinstance(mm[3], dict) else {}
            inputs = processor(text=[text], images=images, audios=audios, videos=videos,
                               use_audio_in_video=av, return_tensors="pt", padding=True,
                               do_resize=False, add_special_tokens=False)
            inputs = {k: (v.to(args.device) if torch.is_tensor(v) else v) for k, v in inputs.items()}
            inputs["use_audio_in_video"] = av

            ids = inputs["input_ids"][0].tolist()
            m_pos = [j for j, t in enumerate(ids) if t in token_ids.values()]
            q_pos = question_positions(ids, tok(item["problem"], add_special_tokens=False)["input_ids"],
                                       m_pos, end_id)
            fam = inputs.get("feature_attention_mask")
            if m_pos and q_pos and args.mma_forward:
                # TMRoPE positions from the 2D mask, then AKI's MMA mask (4D masks are used as-is).
                inputs["position_ids"], _ = model.get_rope_index(
                    inputs["input_ids"], inputs.get("image_grid_thw"), inputs.get("video_grid_thw"),
                    inputs["attention_mask"], av, fam.sum(-1) if fam is not None else None,
                    inputs.get("video_second_per_grid"))
                inputs["attention_mask"] = mma_attention_mask(len(ids), m_pos, q_pos, model.dtype, args.device)
            weights, head_weights, norms = [], None, None
            if m_pos and q_pos:
                with torch.no_grad(), recorder:
                    model(**inputs, use_cache=False)
                layers_qk = [recorder.qk[layer] for layer in sorted(recorder.qk)]
                weights, head_weights = attention_evidence(layers_qk, q_pos, m_pos, args.heads, args.e_norm)
                norms = recorder.hidden[min(recorder.hidden)][m_pos].float().norm(dim=-1).tolist()

            audio_counts = audio_token_counts(fam.sum(-1).tolist()) if fam is not None else []
            metas = build_token_meta(
                ids, token_ids,
                image_grid_thw=inputs["image_grid_thw"].tolist() if "image_grid_thw" in inputs else (),
                video_grid_thw=inputs["video_grid_thw"].tolist() if "video_grid_thw" in inputs else (),
                video_fps=meta.get("fps") or (),
                merge=processor.image_processor.merge_size,
                temporal_patch=processor.image_processor.temporal_patch_size,
                audio_token_counts=audio_counts,
            )
            cards = resolve_cards(weights, metas, head_weights, norms, resolver_cfg,
                                  provenance={"layers": args.layers, "heads": args.heads or "all",
                                              "e_norm": args.e_norm, "mma_forward": args.mma_forward})
            mod, path = item["modality"], item["media_path"]
            media = {mod: [path]}
            if av:
                media["audio"] = [path]  # the video's own audio track
            describe_cards(cards, media, os.path.join(args.media_dir, sid))
            out.write(json.dumps({"id": sid, "modality": mod, "media_path": path, "use_audio_in_video": av,
                                  "vlm_model": args.model_path, "n_question_tokens": len(q_pos),
                                  "n_media_tokens": len(m_pos), "cards": [asdict(c) for c in cards]},
                                 ensure_ascii=False) + "\n")
            out.flush()
            print(f"[{i + 1}/{n}] {sid}: {len(cards)} cards", flush=True)


if __name__ == "__main__":
    main()
