"""Replay archived *individual* Judge decisions and actual Student reasoning features.

This deliberately never uses the archived test split or generates synthetic evidence.
Run with PYTHONPATH=src and the path to the original route_a_validation directory.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from omni_r1.omnibus import Omnibus, Response, held_out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("--layer", type=int, default=25)
    p.add_argument("--site", choices=["attn", "mlp"], default="attn")
    p.add_argument("--student", type=Path, help="Optional Qwen2.5-Omni directory for CPU backward test")
    args = p.parse_args()
    src = args.archive
    criterion = json.loads((src / "criterion.json").read_text())["rubric"]
    cases = json.loads((src / "cases.json").read_text())
    labels = {}
    for line in (src / "labels.jsonl").read_text().splitlines():
        v = json.loads(line)
        if v["key"] == "path":
            labels[v["i"], v["j"]] = v["y"]
    data, y = [], []
    for i, case in enumerate(cases):
        if case["split"] != "train":
            continue
        with np.load(src / f"features/path_{i}.npz") as f:
            h = torch.from_numpy(f[args.site][:, args.layer - 1])
        for j, (reason, answer) in enumerate(case["responses"]):
            data.append(Response(case["path"], "audio", case["question"], case["gold"],
                                 answer, reason, h[j]))
            y.append([labels[i, j]])

    class ArchivedJudge:
        def propose(self, mistakes, previous):
            return [criterion]

        def label(self, rows, criteria):
            assert criteria == [criterion] and rows == data
            return y

    engine = Omnibus(ArchivedJudge(), layer=args.layer, site=args.site)
    audit = engine.refresh(data)
    assert len(audit) == 1
    active = len(engine.pool)
    assert active == int(audit[0]["reason"] == "accepted")
    backward = None
    if args.student and active:
        backward = verify_backward(args.student, engine, cases)
    print(json.dumps(dict(backward=backward, source="archived", site=args.site, layer=args.layer,
                          rows=len(data), media=len({r.media for r in data}),
                          val_media=len({r.media for r in data if held_out(r.media)}),
                          active=active, audit=audit), indent=2))


def verify_backward(path, engine, cases):
    # Use one separate development clip and its original response. No optimizer step.
    from transformers import AutoProcessor, Qwen2_5OmniModel
    from qwen_omni_utils import process_mm_info
    from omni_r1.omni_inputs import process_prompt
    from omni_r1.load_datasets.avqa import SYSTEM_PROMPT, QUESTION_TEMPLATE_BASELINE

    _, case, reason, answer = min(
        ((len(text), row, text, ans) for row in cases if row["split"] == "dev"
         for text, ans in row["responses"] if ans == row["gold"] and len(text) >= 50),
        key=lambda record: record[0],
    )
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": [
            {"type": "audio", "audio": case["path"]},
            {"type": "text", "text": QUESTION_TEMPLATE_BASELINE.format(Question=case["question"])}
        ]},
    ]
    text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    audios, images, videos = process_mm_info(messages, use_audio_in_video=False)[:3]
    inputs = process_prompt(processor, text=[text], audios=audios,
                       images=images, videos=videos, padding=True, return_tensors="pt",
                       add_special_tokens=False, use_audio_in_video=False)
    inputs.pop("second_per_grid_ts", None)
    completion = f"<think>\n{reason}\n</think>\n<answer>{answer}</answer>"
    ids = processor.tokenizer(completion, return_tensors="pt", add_special_tokens=False).input_ids
    inputs["input_ids"] = torch.cat((inputs["input_ids"], ids), dim=1)
    inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
    model = Qwen2_5OmniModel.from_pretrained(
        path, local_files_only=True, torch_dtype=torch.float32,
        device_map="cpu", attn_implementation="sdpa",
    ).thinker.eval().requires_grad_(False)
    block = model.model.layers[engine.layer-1]
    projection = block.self_attn.o_proj if engine.site == "attn" else block.mlp.down_proj
    projection.weight.requires_grad_(True)
    # Only the gradient route under test is enabled to limit CPU memory.
    with engine.reader(model, processor, ids, torch.ones_like(ids)) as reader:
        model(**inputs, use_cache=False)
    assert reader.texts == [reason], (reader.texts, reason)
    sample = dict(media_path=case["path"], modality="audio", problem=case["question"], answer=case["gold"])
    loss, count = engine.auxiliary(reader, [sample], [completion], 1)
    loss.backward()
    norm = projection.weight.grad.norm().item()
    assert count > 0 and 0 < norm < float("inf")
    return dict(sample=case["id"], tokens=ids.numel(), terms=count,
                loss=loss.item(), projection_grad_norm=norm)


if __name__ == "__main__":
    main()
