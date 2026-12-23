#!/usr/bin/env python3
"""Generate the 5 weighted static rubrics per sample (audio / image / video).

Writes the JSONL read by `--rubric_path` (omni_r1.rubric_reward._load_rubrics):

    {"id", "modality", "media_path",
     "rubric": {"question_domain", "rubrics": [{"category", "criterion", "weight"} x 5]}}

Samples are read with the training loaders, so ids and media paths match
training. The judge client is the training one (GEMINI_API_KEY(S) or
JUDGE_BACKEND=trapi). Re-running resumes; failed samples are retried.

    python scripts/generate_static_rubrics.py --datasets_json src/datasets_evolve.json \\
        --dataset ImageQA --output rubrics_imageqa_train.jsonl
"""
import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from omni_r1.load_datasets import MultiModalQADataset, VideoR1Dataset  # noqa: E402
from omni_r1.rubric_reward import JUDGE_WORDS, _create_kwargs, _get_client, _media_of, _media_parts  # noqa: E402

# The five categories of the released AVQA rubrics (S1..S5), per modality.
CATEGORIES = {
    "audio": ["Auditory Evidence Identification & Grounding",
              "Cross-Cue Verification & Distractor Elimination",
              "Reasoning Clarity & Flow", "Reasoning Focus & Efficiency",
              "Domain-Specific Audio Techniques"],
    "image": ["Visual Evidence Identification & Grounding",
              "Cross-Cue Verification & Distractor Elimination",
              "Reasoning Clarity & Flow", "Reasoning Focus & Efficiency",
              "Domain-Specific Visual Techniques"],
    "video": ["Visual & Temporal Evidence Identification & Grounding",
              "Cross-Cue Verification & Distractor Elimination",
              "Reasoning Clarity & Flow", "Reasoning Focus & Efficiency",
              "Domain-Specific Video Techniques"],
}
EVIDENCE = {
    "audio": "specific sounds, words, speakers, prosody or timing cues",
    "image": "specific objects, attributes, counts, spatial relations, text or values visible in the image",
    "video": "specific events and actions, their order and timing (and sounds or speech when the audio track is given)",
}

PROMPT = """You are an expert evaluator writing grading rubrics for {noun} reasoning. {perceive}, read the question and its reference answer, then write exactly 5 binary criteria (each checkable as Yes/No) that a high-quality response to THIS sample satisfies, one per category, in this order:
1. {c1}: the response identifies the {evidence} that actually decide the answer.
2. {c2}: the response checks that evidence against the competing options or interpretations and rules out the distractors for a stated reason.
3. {c3}: the reasoning moves in clear steps from the observed evidence to the chosen answer, and the final answer matches it.
4. {c4}: the reasoning stays on the evidence relevant to the question, without padding, repetition or irrelevant details.
5. {c5}: the response applies the domain knowledge or technique this sample calls for, with correct terminology.

Rules:
- Make every criterion specific to this sample and verifiable against the attached {noun}; never base it on the question wording alone.
- Describe the decisive evidence itself, not just the option letter.
- Give each criterion a positive weight; the 5 weights sum to 1.0, with more weight on criteria closer to the decisive evidence.

[Question]: {question}

[Reference answer]: {answer}

Return strictly JSON (no code fences):
{{"question_domain": "<short domain label>", "rubrics": [{{"category": "<category>", "criterion": "<criterion>", "weight": <float>}}, ...5 items]}}"""


def load_dataset(datasets_json, name):
    with open(datasets_json) as f:
        path = json.load(f)[name]
    if name == "VideoR1":
        return VideoR1Dataset(dataset_path=path)
    return MultiModalQADataset(dataset_path=path, use_sr1=False)


def reference_answer(item):
    if item.get("answer_full"):
        return str(item["answer_full"])
    m = re.search(r"<answer>\s*(.*?)\s*</answer>", item.get("solution") or "", re.DOTALL)
    return m.group(1) if m else str(item.get("answer", ""))


def generate_one(item, model, reasoning_effort, max_retries=4):
    media_path, kind = _media_of(item)
    modality = kind.split("+")[0]
    record = {"id": str(item["problem_id"]), "modality": modality, "media_path": media_path}
    w, cats = JUDGE_WORDS[kind], CATEGORIES[modality]
    prompt = PROMPT.format(
        noun=w["noun"], perceive=w["perceive"], evidence=EVIDENCE[modality],
        c1=cats[0], c2=cats[1], c3=cats[2], c4=cats[3], c5=cats[4],
        question=item["problem"], answer=reference_answer(item),
    )
    try:
        content = [*_media_parts(media_path, kind), {"type": "text", "text": prompt}]
    except Exception as e:
        record["rubric"] = {"_error": f"media: {str(e)[:200]}"}
        return record
    err = ""
    for attempt in range(max_retries):
        try:
            resp = _get_client().chat.completions.create(
                model=model, messages=[{"role": "user", "content": content}],
                timeout=180, **_create_kwargs(reasoning_effort),
            )
            txt = (resp.choices[0].message.content or "").strip()
            txt = re.sub(r"\s*```\s*$", "", re.sub(r"^```(?:json)?\s*", "", txt))
            rubric = json.loads(txt)
            if len(rubric.get("rubrics", [])) != 5:
                raise ValueError("expected exactly 5 rubrics")
            record["rubric"] = rubric
            return record
        except Exception as e:
            err = str(e)[:200]
            rate_limited = any(k in err for k in ("429", "503", "UNAVAILABLE", "RESOURCE_EXHAUSTED"))
            time.sleep(min(30, 2 * (2 ** attempt)) if rate_limited else 2)
    record["rubric"] = {"_error": err}  # skipped by _load_rubrics; retried on re-run
    return record


def main():
    p = argparse.ArgumentParser(description="Generate static rubrics for audio / image / video QA.")
    p.add_argument("--datasets_json", default="src/datasets_evolve.json")
    p.add_argument("--dataset", required=True, help="dataset name in --datasets_json (AVQA, ImageQA, VideoR1, ...)")
    p.add_argument("--output", required=True)
    p.add_argument("--model", default="gemini-3.1-pro-preview")
    p.add_argument("--reasoning_effort", default=None)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=0, help="only the first N samples (debug)")
    args = p.parse_args()

    ds = load_dataset(args.datasets_json, args.dataset)
    done = set()
    if os.path.exists(args.output):
        with open(args.output) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if "_error" not in r.get("rubric", {}):
                    done.add(r["id"])
    n = min(len(ds), args.limit) if args.limit else len(ds)
    todo = [item for item in (ds[i] for i in range(n)) if str(item["problem_id"]) not in done]
    print(f"{len(done)} done, {len(todo)} to generate")

    errors = 0
    with open(args.output, "a", encoding="utf-8") as out, ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(generate_one, item, args.model, args.reasoning_effort) for item in todo]
        for k, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            errors += "_error" in rec["rubric"]
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            print(f"  [{k}/{len(todo)}] errors={errors}", end="\r")
    print(f"\nwrote {args.output} ({errors} errors)")


if __name__ == "__main__":
    main()
