#!/usr/bin/env python3
"""
Generate answers for the MMAR benchmark using the vllm OpenAI-compatible API
with Qwen2.5-Omni. Image / video multiple-choice benchmarks in the same jsonl
format work with --modality image|video (media path from `image_path` /
`video_path` / `media_path`; serve vllm with --limit-mm-per-prompt '{"image":1}'
or '{"video":1}'). --modality text has no media; --answer_type numerical asks for
a number instead of a letter (records: question, answer = the number) and writes
`correct` per record.

Workflow
--------
1. Start the vllm server in one terminal:
       bash start_vllm_server.sh Qwen/Qwen2.5-Omni-7B-Instruct 8000 1

2. Run this script in another terminal (no special env activation needed):
       python generate_answers_vllm.py \\
           --input   datasets/MMAR-meta.jsonl \\
           --audio_dir datasets/audio \\
           --output  outputs/MMAR_qwen25omni_preds.jsonl

   Optional flags:
       --base_url    http://localhost:8000/v1   (vllm server address)
       --model       qwen2.5-omni               (must match --served-model-name)
       --max_workers 4                          (concurrent API requests)
       --max_new_tokens 64
       --temperature 0.0
       --limit 10                               (debug: first N samples only)
"""

import argparse
import base64
import io
import json
import mimetypes
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

LETTERS = [chr(ord("A") + i) for i in range(26)]


# --------------------------------------------------------------------------- #
# Audio helpers                                                                #
# --------------------------------------------------------------------------- #

def wav_to_base64(audio_path: Path, keep_spans=None) -> str:
    """Read a WAV/audio file and return a base64 string of its raw bytes.

    Tries soundfile first (re-encodes to PCM-16 WAV for consistency);
    falls back to reading the raw file bytes if soundfile is not installed.
    keep_spans [(start, end)] in seconds (v4 latent pool, predict_rubric_spans.py):
    the audio outside them is muted, as the student heard it in training.
    """
    try:
        import soundfile as sf

        data, sr = sf.read(str(audio_path), dtype="float32")
        if data.ndim == 2:
            data = data.mean(axis=1)  # stereo → mono
        if keep_spans is not None:
            kept = data * 0
            for start, end in keep_spans:
                a, b = max(0, int(round(start * sr))), min(len(data), int(round(end * sr)))
                kept[a:b] = data[a:b]
            data = kept
        buf = io.BytesIO()
        sf.write(buf, data, sr, format="WAV", subtype="PCM_16")
        buf.seek(0)
        return base64.b64encode(buf.read()).decode("utf-8")
    except ImportError:
        if keep_spans is not None:
            raise RuntimeError("--keep_spans needs soundfile to mute the audio")
        # soundfile not installed — send raw bytes as-is (works for PCM WAV)
        return base64.b64encode(audio_path.read_bytes()).decode("utf-8")


def audio_content_block(b64: str) -> dict:
    """Build a vllm-compatible audio_url content block (data URL format)."""
    return {
        "type": "audio_url",
        "audio_url": {
            "url": f"data:audio/wav;base64,{b64}",
        },
    }


def masked_image_b64(path: Path, keep_boxes) -> str:
    """PNG of the image, black outside the (x0, y0, x1, y1) boxes (fractions of the sides)."""
    from PIL import Image

    with Image.open(path) as img:
        img = img.convert("RGB")
        w, h = img.size
        out = Image.new("RGB", (w, h))
        for x0, y0, x1, y1 in keep_boxes:
            box = (int(round(x0 * w)), int(round(y0 * h)), int(round(x1 * w)), int(round(y1 * h)))
            if box[2] > box[0] and box[3] > box[1]:
                out.paste(img.crop(box), box[:2])
    buf = io.BytesIO()
    out.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def masked_video_b64(path: Path, keep_spans, max_fps: float = 2.0, max_side: int = 448) -> str:
    """MP4 of the video at <= max_fps and <= max_side px, black outside the (start, end)
    second spans (a frame is kept when its time lies inside one)."""
    import os
    import tempfile

    import cv2

    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    if fps <= 0:
        cap.release()
        raise ValueError(f"cannot read the video {path}")
    step = max(1, int(round(fps / max_fps)))
    fd, tmp = tempfile.mkstemp(suffix=".mp4")
    os.close(fd)
    writer, i = None, 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % step == 0:
                scale = min(1.0, max_side / max(frame.shape[:2]))
                if scale < 1:
                    frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                if writer is None:
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps / step, (w, h))
                t = i / fps
                if not any(s <= t < e for s, e in keep_spans):
                    frame = frame * 0
                writer.write(frame)
            i += 1
        if writer is None:
            raise ValueError(f"no decodable frames in {path}")
        writer.release()
        return base64.b64encode(Path(tmp).read_bytes()).decode("utf-8")
    finally:
        cap.release()
        Path(tmp).unlink(missing_ok=True)


def media_content_block(path: Path, modality: str, keep_spans=None) -> dict:
    """vllm content block (data URL) for one audio / image / video file; with keep_spans
    (predict_rubric_spans.py) only what they keep, as the student got it in training."""
    if modality == "audio":
        return audio_content_block(wav_to_base64(path, keep_spans))
    key = "image_url" if modality == "image" else "video_url"
    if keep_spans is not None and modality == "image":
        return {"type": key, key: {"url": f"data:image/png;base64,{masked_image_b64(path, keep_spans)}"}}
    if keep_spans is not None:
        return {"type": key, key: {"url": f"data:video/mp4;base64,{masked_video_b64(path, keep_spans)}"}}
    mime = mimetypes.guess_type(str(path))[0] or ("image/jpeg" if modality == "image" else "video/mp4")
    b64 = base64.b64encode(path.read_bytes()).decode("utf-8")
    return {"type": key, key: {"url": f"data:{mime};base64,{b64}"}}


# Prompt wording per modality: (expert noun, verb, lead-in). Matches the
# training prompts in src/omni_r1/load_datasets/avqa.py.
MODALITY_TEXT = {
    "audio": ("audio", "Listen", "Listen to the audio"),
    "image": ("image", "Look", "Look at the image"),
    "video": ("video", "Watch", "Watch the video"),
    "text": ("text", "Read", "Read the question"),
}

# Numerical problems, as the training template (load_datasets/avqa.py NUMERICAL_QUESTION_TEMPLATE).
NUMERICAL_SYSTEM = ("You are an expert problem-solving assistant. Read carefully and answer the question. "
                    "Always think step by step inside <think> tags, then give the final answer inside <answer> tags.")
NUMERICAL_USER = (
    "Solve the following problem.\n\n"
    "Problem: {question}\n\n"
    "First, reason step by step inside <think> ... </think> tags.\n"
    "Then output ONLY the final numerical answer (a number, no units) "
    "inside <answer> ... </answer> tags.\n\n"
    "Example format:\n"
    "<think>\nYour reasoning here.\n</think>\n"
    "<answer>42</answer>"
)


# --------------------------------------------------------------------------- #
# Prompt builder                                                               #
# --------------------------------------------------------------------------- #

def build_messages(question: str, choices: list[str], media_block: dict,
                   no_think: bool = False, modality: str = "audio", answer_type: str = "mc") -> list:
    """Build the messages list for the OpenAI chat API (media_block None: text only)."""
    if answer_type == "numerical":
        content = ([media_block] if media_block is not None else []) + \
            [{"type": "text", "text": NUMERICAL_USER.format(question=question)}]
        return [{"role": "system", "content": NUMERICAL_SYSTEM}, {"role": "user", "content": content}]
    choice_lines = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(choices))
    noun, verb, lead = MODALITY_TEXT[modality]
    if no_think:
        user_text = (
            f"{lead} carefully and answer the following "
            "multiple-choice question.\n\n"
            f"Question: {question}\n\n"
            f"Choices:\n{choice_lines}\n\n"
            "Output ONLY the letter (A, B, C, …) of the correct answer "
            "inside <answer> ... </answer> tags. Do not reason or explain.\n\n"
            "Example format:\n"
            "<answer>B</answer>"
        )
        system_content = (
            f"You are an expert {noun} understanding assistant. "
            f"{verb} carefully and answer multiple-choice questions. "
            "Give the final answer letter directly inside <answer> tags."
        )
    else:
        user_text = (
            f"{lead} carefully and answer the following "
            "multiple-choice question.\n\n"
            f"Question: {question}\n\n"
            f"Choices:\n{choice_lines}\n\n"
            "First, reason step by step inside <think> ... </think> tags.\n"
            "Then output ONLY the letter (A, B, C, …) of the correct answer "
            "inside <answer> ... </answer> tags.\n\n"
            "Example format:\n"
            "<think>\nYour reasoning here.\n</think>\n"
            "<answer>B</answer>"
        )
        system_content = (
            f"You are an expert {noun} understanding assistant. "
            f"{verb} carefully and answer multiple-choice questions. "
            "Always think step by step inside <think> tags, "
            "then give the final answer letter inside <answer> tags."
        )
    return [
        {
            "role": "system",
            "content": system_content,
        },
        {
            "role": "user",
            "content": ([media_block] if media_block is not None else []) + [
                {"type": "text", "text": user_text},
            ],
        },
    ]


def extract_number(raw: str) -> str:
    """The number in the <answer> tag, else the last number of the reply ("" if none)."""
    m = re.search(r"<answer>\s*(.*?)\s*</answer>", raw or "", flags=re.DOTALL | re.IGNORECASE)
    text = m.group(1) if m else (raw or "")
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1].replace(",", "") if nums else ""


def numbers_equal(pred: str, gold) -> bool:
    try:
        return abs(float(pred) - float(str(gold).replace(",", ""))) < 1e-6
    except (TypeError, ValueError):
        return False


# --------------------------------------------------------------------------- #
# Answer extraction                                                            #
# --------------------------------------------------------------------------- #

def extract_letter(raw: str, choices: list[str]) -> str:
    """
    Map the raw model output back to a choice string.
    First tries to parse the <answer> tag, then falls back to 5 heuristics.
    """
    cleaned = raw.strip()

    # 0) Prefer explicit <answer>X</answer> tag
    m = re.search(r"<answer>\s*([A-Fa-f])\s*</answer>", cleaned, flags=re.IGNORECASE)
    if m:
        letter = m.group(1).upper()
        idx = LETTERS.index(letter) if letter in LETTERS else -1
        if 0 <= idx < len(choices):
            return choices[idx]

    # If the model wrapped the full choice text in <answer>, try that too
    m = re.search(r"<answer>\s*(.+?)\s*</answer>", cleaned, flags=re.IGNORECASE | re.DOTALL)
    if m:
        inner = m.group(1).strip()
        # check if inner IS one of the choices
        for c in choices:
            if c is not None and inner.lower() == c.lower():
                return c
        # check if it starts with a letter
        m2 = re.match(r"^([A-Fa-f])[.:\)\s]", inner)
        if m2:
            letter = m2.group(1).upper()
            idx = LETTERS.index(letter) if letter in LETTERS else -1
            if 0 <= idx < len(choices):
                return choices[idx]

    # 1) Bare single letter
    if re.fullmatch(r"[A-Fa-f]", cleaned):
        letter = cleaned.upper()
        idx = LETTERS.index(letter) if letter in LETTERS else -1
        if 0 <= idx < len(choices):
            return choices[idx]

    # 2) Letter at the very start followed by punctuation/space
    m = re.match(r"^([A-Fa-f])[\.:\)\s]", cleaned)
    if m:
        letter = m.group(1).upper()
        idx = LETTERS.index(letter) if letter in LETTERS else -1
        if 0 <= idx < len(choices):
            return choices[idx]

    # 3) "the answer is X" / "choose X" / "option X"
    m = re.search(
        r"(?:answer\s+is|answer:|choose|option|select)\s*['\"]?([A-Fa-f])['\"]?",
        cleaned, flags=re.IGNORECASE,
    )
    if m:
        letter = m.group(1).upper()
        idx = LETTERS.index(letter) if letter in LETTERS else -1
        if 0 <= idx < len(choices):
            return choices[idx]

    # 4) Any standalone uppercase letter
    m = re.search(r"\b([A-F])\b", cleaned)
    if m:
        letter = m.group(1)
        idx = LETTERS.index(letter) if letter in LETTERS else -1
        if 0 <= idx < len(choices):
            return choices[idx]

    # 5) Fall back to raw text (evaluation.py string_match will handle it)
    return cleaned


# --------------------------------------------------------------------------- #
# Per-sample inference                                                         #
# --------------------------------------------------------------------------- #

def run_sample(
    client,
    model: str,
    sample: dict,
    audio_dir: Path,
    max_new_tokens: int,
    temperature: float,
    no_think: bool = False,
    modality: str = "audio",
    keep_spans=None,
    answer_type: str = "mc",
) -> dict:
    """Run inference for one MMAR sample; returns the sample dict with results."""
    rel = sample.get(f"{modality}_path") or sample.get("media_path") or sample.get("audio_path", "")
    media_path = audio_dir / Path(rel).name if modality != "text" else None

    # Helper: build a minimal record (used for error cases)
    def _record(prediction: str, thinking: str = "") -> dict:
        # Safely handle cases where answer or choices are non-string (e.g., NaN, floats,
        # numpy types). Coerce to str for comparisons and ensure choices is a list.
        raw_answer = sample.get("answer", "")
        answer_text = "" if raw_answer is None else str(raw_answer)

        raw_choices = sample.get("choices", []) or []
        try:
            choices_list = list(raw_choices)
        except Exception:
            choices_list = [raw_choices]

        answer_letter = ""
        for i, c in enumerate(choices_list):
            try:
                if str(c).lower() == answer_text.lower():
                    answer_letter = LETTERS[i]
                    break
            except Exception:
                continue

        record = {
            "id":                sample.get("id", ""),
            "question":          sample.get("question", ""),
            "choices":           choices_list,
            "answer":            answer_letter,
            "answer_text":       answer_text,
            "thinking":          thinking,
            "answer_prediction": prediction,
            "modality":          sample.get("modality", ""),
            "category":          sample.get("category", ""),
            "sub-category":      sample.get("sub-category", ""),
            "benchmark":         sample.get("benchmark", ""),
        }
        if answer_type == "numerical":
            record["answer"] = answer_text
            record["correct"] = numbers_equal(prediction, answer_text)
        return record

    media_block = None
    if media_path is not None:
        if not media_path.exists():
            return _record(f"[ERROR: {modality} not found: {media_path}]")
        try:
            media_block = media_content_block(media_path, modality, (keep_spans or {}).get(sample.get("id")))
        except Exception as e:
            return _record(f"[ERROR reading {modality}: {e}]")

    messages = build_messages(sample["question"], sample.get("choices") or [], media_block,
                              no_think=no_think, modality=modality, answer_type=answer_type)

    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=max_new_tokens,
                temperature=temperature,
            )
            if not resp.choices:
                raise ValueError(f"Empty choices in response: {resp}")
            raw_text = resp.choices[0].message.content or ""
            break
        except Exception as e:
            if attempt == 2:
                return _record(f"[ERROR API: {e}]")
            time.sleep(2 ** attempt)

    think_m = re.search(r"<think>\s*(.*?)\s*</think>", raw_text, flags=re.DOTALL | re.IGNORECASE)
    thinking = think_m.group(1).strip() if think_m else ""
    if answer_type == "numerical":
        return _record(extract_number(raw_text), thinking)
    return _record(extract_letter(raw_text, sample["choices"]), thinking)


# --------------------------------------------------------------------------- #
# CLI                                                                          #
# --------------------------------------------------------------------------- #

def parse_args():
    p = argparse.ArgumentParser(
        description="MMAR inference via vllm OpenAI-compatible API"
    )
    p.add_argument("--base_url", default="http://localhost:8000/v1",
                   help="vllm server base URL")
    p.add_argument("--model", default="qwen2.5-omni",
                   help="Served model name (must match --served-model-name in vllm serve)")
    p.add_argument("--input", default="datasets/MMAR/annotation/MMAR-meta.jsonl",
                   help="Path to MMAR-meta.jsonl")
    p.add_argument("--audio_dir", "--media_dir", dest="audio_dir", default="datasets/MMAR/audio",
                   help="Directory containing the audio / image / video files")
    p.add_argument("--modality", choices=["audio", "image", "video", "text"], default="audio",
                   help="Input modality of the benchmark")
    p.add_argument("--answer_type", choices=["mc", "numerical"], default="mc",
                   help="mc: an option letter (records with choices); numerical: a number (record answer)")
    p.add_argument("--output", default="outputs/MMAR_qwen25omni_preds.jsonl",
                   help="Output JSONL path")
    p.add_argument("--max_workers", type=int, default=4,
                   help="Number of concurrent API requests")
    p.add_argument("--max_new_tokens", type=int, default=512,
                   help="Max tokens to generate (thinking + answer; use ≥512)")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--limit", type=int, default=None,
                   help="Only process first N samples (for debugging)")
    p.add_argument("--no_think", action="store_true",
                   help="直接输出 <answer>X</answer>, 不用 <think> 推理")
    p.add_argument("--keep_spans", default=None,
                   help="v4 latent pool: JSONL {id, spans} from predict_rubric_spans.py; the media outside "
                        "each sample's spans is muted / blacked out (samples without an entry are sent unchanged)")
    return p.parse_args()


def main():
    args = parse_args()

    try:
        from openai import OpenAI
    except ImportError:
        print("[ERROR] openai package not found.  pip install openai")
        sys.exit(1)

    # ------------------------------------------------------------------ #
    # Connect to the vllm server                                          #
    # ------------------------------------------------------------------ #
    client = OpenAI(base_url=args.base_url, api_key="EMPTY")
    print(f"Connecting to vllm server at {args.base_url} …")

    try:
        available = [m.id for m in client.models.list().data]
        print(f"Available models: {available}")
        if args.model not in available:
            print(f"[WARN] '{args.model}' not in {available}. "
                  f"Check --model or start the server with the correct --served-model-name.")
    except Exception as e:
        print(f"[ERROR] Cannot reach vllm server: {e}")
        print("  → Start the server first:  bash start_vllm_server.sh")
        sys.exit(1)

    # ------------------------------------------------------------------ #
    # Load dataset                                                        #
    # ------------------------------------------------------------------ #
    input_path = Path(args.input)
    with open(input_path) as f:
        if str(input_path).endswith(".json"):
            samples = json.load(f)
        else:
            samples = [json.loads(l) for l in f if l.strip()]

    if args.limit:
        samples = samples[: args.limit]
    print(f"Loaded {len(samples)} samples")

    # ------------------------------------------------------------------ #
    # Output file — support resume                                        #
    # ------------------------------------------------------------------ #
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    done_ids: set[str] = set()
    if output_path.exists():
        with open(output_path) as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    if "id" in rec:
                        done_ids.add(rec["id"])
                except Exception:
                    pass
        print(f"Resuming – {len(done_ids)} already done")

    todo = [s for s in samples if s.get("id") not in done_ids]
    print(f"Remaining: {len(todo)}")

    audio_dir = Path(args.audio_dir)
    keep_spans = None
    if args.keep_spans:
        with open(args.keep_spans) as f:
            keep_spans = {r["id"]: r["spans"] for r in map(json.loads, filter(str.strip, f)) if r.get("spans")}
        print(f"Keeping only the rubric spans of {len(keep_spans)} samples ({args.keep_spans})")

    # ------------------------------------------------------------------ #
    # Run inference with thread pool                                      #
    # ------------------------------------------------------------------ #
    out_f = open(output_path, "a", encoding="utf-8")
    completed = errors = 0

    with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        futures = {
            executor.submit(
                run_sample, client, args.model, sample,
                audio_dir, args.max_new_tokens, args.temperature, args.no_think,
                args.modality, keep_spans, args.answer_type,
            ): sample
            for sample in todo
        }

        for future in as_completed(futures):
            result = future.result()
            pred = result.get("answer_prediction", "")
            if str(pred).startswith("[ERROR"):
                errors += 1
                print(f"\n[WARN] {result.get('id')}: {pred}")
            else:
                completed += 1
            out_f.write(json.dumps(result, ensure_ascii=False) + "\n")
            out_f.flush()
            total_done = completed + errors
            print(
                f"  [{total_done}/{len(todo)}] done "
                f"(ok={completed}, err={errors})",
                end="\r",
            )

    out_f.close()
    print(f"\n\nDone! {completed} predictions → {output_path}")
    if errors:
        print(f"Errors / skipped: {errors}")
    print(f"\nEvaluate:\n  python evaluation.py --input {output_path}")


if __name__ == "__main__":
    main()
