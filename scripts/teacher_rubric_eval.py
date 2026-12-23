#!/usr/bin/env python3
"""Score candidate answers with the teacher rubric (evaluation / best-of-n
selection; nothing is trained).

    python scripts/teacher_rubric_eval.py --datasets_json src/datasets_evolve.json --dataset ImageQA \\
        --rubric_path rubrics_imageqa_train.jsonl --evidence_path evidence_imageqa.jsonl \\
        --answers candidates.jsonl --output scored.jsonl [--memory_dir <run>/rubric_memory]

candidates.jsonl lines: {"id": ..., "answers": ["<think>...</think><answer>B</answer>", ...]}
(or a single "answer" / "response"). Output lines add the rubric version used, the
rubric reward of every candidate, the best candidate and all criterion verdicts.
"""
import argparse
import json
import os
import sys
from dataclasses import asdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from omni_r1 import rubric_reward as rr  # noqa: E402
from omni_r1.teacher_rubric import RubricMemory, TeacherJudge, evaluate_sample, load_evidence, static_items  # noqa: E402


def main():
    p = argparse.ArgumentParser(description="Teacher-rubric scoring of candidate answers.")
    p.add_argument("--datasets_json", default="src/datasets_evolve.json")
    p.add_argument("--dataset", required=True, help="dataset name in --datasets_json (AVQA, ImageQA, VideoR1, ...)")
    p.add_argument("--rubric_path", required=True)
    p.add_argument("--evidence_path", default=None)
    p.add_argument("--memory_dir", default=None, help="use the latest evolved checklists of a training run")
    p.add_argument("--answers", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--model", default="gemini-3.1-pro-preview")
    p.add_argument("--reasoning_effort", default=None)
    p.add_argument("--evidence_mode", default="cards+full", choices=["cards+full", "cards"])
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--neutral", type=float, default=0.5)
    args = p.parse_args()

    from omni_r1.load_datasets import MultiModalQADataset, VideoR1Dataset

    with open(args.datasets_json) as f:
        ds_path = json.load(f)[args.dataset]
    ds = VideoR1Dataset(dataset_path=ds_path) if args.dataset == "VideoR1" else \
        MultiModalQADataset(dataset_path=ds_path, use_sr1=False)
    with open(args.answers) as f:
        candidates = [json.loads(line) for line in f if line.strip()]
    wanted = {str(c["id"]) for c in candidates}
    samples = {}
    for i in range(len(ds)):
        item = ds[i]
        if str(item["problem_id"]) in wanted:
            samples[str(item["problem_id"])] = item

    rr._load_rubrics(args.rubric_path)
    evidence = load_evidence(args.evidence_path)
    memory = RubricMemory(args.memory_dir) if args.memory_dir else None
    judge = TeacherJudge(args.model, args.reasoning_effort, args.evidence_mode)
    with open(args.output, "w", encoding="utf-8") as out:
        for c in candidates:
            sid = str(c["id"])
            answers = c.get("answers") or [c.get("answer") or c.get("response") or ""]
            sample = samples.get(sid)
            checklist = memory.get_active(sid) if memory else []
            version = memory.version(sid) if checklist else 0
            if not checklist and rr._rubric_store.get(sid):
                checklist = static_items(rr._rubric_store[sid], (sample or {}).get("modality", ""))
            if sample is None or not checklist or not any(answers):
                print(f"skip {sid}: {'unknown id' if sample is None else 'no rubric' if not checklist else 'no answer'}")
                continue
            res = evaluate_sample(sample, answers, checklist, evidence.get(sid, {}).get("cards", []),
                                  judge, args.neutral, args.workers)
            scores = res["rubric_rewards"]
            out.write(json.dumps({
                "id": sid, "rubric_version": version, "rubric_rewards": [round(s, 4) for s in scores],
                "best": max(range(len(scores)), key=scores.__getitem__),
                "verdicts": {cid: [asdict(v) for v in vs] for cid, vs in res["verdicts"].items()},
                "evidence_cards": res["evidence_cards"],
            }, ensure_ascii=False) + "\n")
            out.flush()
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
