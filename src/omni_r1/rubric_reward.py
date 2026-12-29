"""Rubric-as-rewards (RaR) reward function for GRPO.

For each rollout (completion + the sample's audio / image / video), look up the
precomputed 5-criterion rubric for that prompt (keyed by problem_id), call an
LLM judge to decide which criteria are satisfied (binary), and return
S(x, y) = Σ w_k · 1[Yes_k]  ∈ [0, 1].

Usage:
    --reward_funcs accuracy format rubric \\
    --rubric_path /home/jovyan/Audio_reason/outputs/rubrics_avqa_train.jsonl \\
    --rubric_judge_model gemini-2.5-flash \\
    --rubric_workers 8

Combined with the existing accuracy + format rewards via the standard reward
registry. Reward weight is independently controllable via the existing alpha_*
script args (this function multiplies its output by `reward_weight`).
"""
from __future__ import annotations

import base64
import functools
import hashlib
import json
import mimetypes
import os
import sys
import threading
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from omni_r1.bottleneck import (
    INTUITION_READOUT_GUIDE,
    format_intuition_readout_block,
    format_rollout_attention_tag,
)

# Lazy import of OpenAI client to avoid hard dep at module load.
_client_cache: Optional[Any] = None
_rubric_store: Dict[str, Dict[str, Any]] = {}
_rubric_path_loaded: Optional[str] = None
_score_cache: Dict[str, float] = {}  # (id, hash(completion)) -> score


# Seconds to wait for one judge request. A request that has used them up is not sent again: its reply
# probably never ends, and every GPU stands still meanwhile. The caller falls back instead.
JUDGE_TIMEOUT = float(os.environ.get("JUDGE_TIMEOUT") or 120)

_client_pool = None
_client_iter = None
_client_lock = threading.Lock()


def _get_client():
    """Round-robin over one or more Gemini keys to spread quota/rate load.

    Reads GEMINI_API_KEYS (comma-separated) if set, else GEMINI_API_KEY.
    max_retries=0: the callers retry themselves; the client would send each timed-out request twice more.
    """
    global _client_pool, _client_iter
    if _client_pool is None:
        import itertools
        backend = os.environ.get("JUDGE_BACKEND", "gemini").lower()
        if backend == "trapi":
            from openai import AzureOpenAI
            tok_file = os.environ["TRAPI_TOKEN_FILE"]  # required for the azure backend
            endpoint = os.environ["TRAPI_ENDPOINT"]  # your Azure OpenAI endpoint
            apiver = os.environ.get("TRAPI_API_VERSION", "2025-04-01-preview")
            def _tok():
                return open(tok_file).read().strip()
            _client_pool = [AzureOpenAI(azure_endpoint=endpoint, azure_ad_token_provider=_tok, api_version=apiver,
                                        max_retries=0)]
            _client_iter = itertools.cycle(_client_pool)
            print(f"[rubric] TRAPI judge backend (token file {tok_file})")
        elif backend == "openai":
            from openai import OpenAI
            base_url = (
                os.environ.get("OPENAI_BASE_URL")
                or os.environ.get("JUDGE_BASE_URL")
                or "http://127.0.0.1:8000/v1"
            ).rstrip("/")
            raw = os.environ.get("OPENAI_API_KEY", "") or os.environ.get("JUDGE_API_KEY", "")
            keys = [k.strip() for k in raw.split(",") if k.strip()] or ["EMPTY"]
            _client_pool = [OpenAI(api_key=k, base_url=base_url, max_retries=0) for k in keys]
            _client_iter = itertools.cycle(_client_pool)
            print(f"[rubric] OpenAI-compatible judge backend ({base_url}, {len(_client_pool)} key(s))")
        else:
            from openai import OpenAI
            raw = os.environ.get("GEMINI_API_KEYS", "") or os.environ.get("GEMINI_API_KEY", "")
            keys = [k.strip() for k in raw.split(",") if k.strip()] or [""]
            _client_pool = [
                OpenAI(api_key=k, base_url="https://generativelanguage.googleapis.com/v1beta/openai/", max_retries=0)
                for k in keys
            ]
            _client_iter = itertools.cycle(_client_pool)
            print(f"[rubric] Gemini client pool: {len(_client_pool)} key(s) round-robin")
    with _client_lock:
        return next(_client_iter)


# Backend-aware create kwargs: TRAPI(gpt-audio) doesn't take temperature/reasoning_effort,
# uses max_completion_tokens; OpenAI/vLLM (e.g., local 30B-Omni) gets explicit max_tokens
# and optional chat_template_kwargs.enable_thinking=false; Gemini uses temperature (+optional reasoning_effort).
def _create_kwargs(reasoning_effort=None, temperature: float = 0.0):
    backend = os.environ.get("JUDGE_BACKEND", "gemini").lower()
    if backend == "trapi":
        return {"max_completion_tokens": int(os.environ.get("TRAPI_MAX_TOKENS", "3000"))}
    kw: Dict[str, Any] = {"temperature": float(temperature)}
    raw_max_tokens = os.environ.get("JUDGE_MAX_TOKENS", "").strip()
    if raw_max_tokens:
        kw["max_tokens"] = int(raw_max_tokens)
    elif backend == "openai":
        kw["max_tokens"] = 8192
    if reasoning_effort:
        kw["reasoning_effort"] = reasoning_effort
    if backend == "openai" and os.environ.get("JUDGE_DISABLE_THINKING", "").strip().lower() in ("1", "true", "yes"):
        kw["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
    return kw


def _parse_json_response(txt: Optional[str]) -> Optional[Dict[str, Any]]:
    """Parse a JSON object from judge text, stripping optional <think>...</think> and fences."""
    cleaned = (txt or "").strip()
    cleaned = cleaned.rsplit("</think>", 1)[-1].strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```\s*$", "", cleaned).strip()
    if not cleaned:
        return None
    try:
        val = json.loads(cleaned)
        return val if isinstance(val, dict) else None
    except Exception:
        m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if m:
            try:
                val = json.loads(m.group(0))
                return val if isinstance(val, dict) else None
            except Exception:
                return None
    return None


def _load_rubrics(path: str) -> None:
    """Load JSONL of rubrics into the global store, keyed by sample id."""
    global _rubric_store, _rubric_path_loaded
    if _rubric_path_loaded == path:
        return
    store: Dict[str, Dict[str, Any]] = {}
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            rb = r.get("rubric", {})
            if not isinstance(rb, dict) or "_error" in rb:
                continue
            rubrics = rb.get("rubrics", [])
            if not rubrics or len(rubrics) != 5:
                continue
            # Normalize weights to sum to 1.0 in case Gemini drift slightly
            total_w = sum(c.get("weight", 0.0) for c in rubrics)
            if total_w <= 0:
                continue
            norm_rubrics = [
                {"category": c.get("category", ""),
                 "criterion": c.get("criterion", ""),
                 "weight": c.get("weight", 0.0) / total_w}
                for c in rubrics
            ]
            store[str(r["id"])] = {
                "media_path": r.get("media_path") or r.get("audio_path", ""),
                "modality": r.get("modality", ""),
                "rubrics": norm_rubrics,
                "question_domain": rb.get("question_domain", ""),
            }
    _rubric_store = store
    _rubric_path_loaded = path
    print(f"[rubric_reward] loaded {len(store)} rubrics from {path}", flush=True)


# --- how the judge sees a sample ---------------------------------------------
# kind = audio | image | video | video+audio (a video whose audio track the policy
# also hears). Chat-completions endpoints (Gemini's OpenAI layer, Azure OpenAI)
# take audio and images but no raw video, so a video is sent as
# JUDGE_VIDEO_FRAMES uniformly sampled, timestamped frames (+ its audio track).
_JUDGE_VIDEO_FRAMES = int(os.environ.get("JUDGE_VIDEO_FRAMES", "8"))
_JUDGE_FRAME_SIDE = int(os.environ.get("JUDGE_FRAME_SIDE", "768"))

# Modality wording for the judge prompts; the audio entry reproduces the
# original audio-only prompts verbatim.
JUDGE_WORDS = {
    "audio": {"noun": "audio", "item": "an audio clip", "unit": "clip",
              "perceive": "Listen to the attached audio",
              "perceive_short": "Listen to the audio", "grounding": "acoustic"},
    "image": {"noun": "image", "item": "an image", "unit": "image",
              "perceive": "Look at the attached image",
              "perceive_short": "Look at the image", "grounding": "visual"},
    "video": {"noun": "video", "item": "a video (uniformly sampled, timestamped frames)",
              "unit": "video", "perceive": "Watch the attached video frames",
              "perceive_short": "Watch the video frames", "grounding": "visual-temporal"},
    "video+audio": {"noun": "video",
                    "item": "a video (uniformly sampled, timestamped frames plus its audio track)",
                    "unit": "video",
                    "perceive": "Watch the attached video frames and listen to its audio track",
                    "perceive_short": "Watch the video frames and listen to its audio",
                    "grounding": "audio-visual"},
}


def _media_of(kw: Dict[str, Any], rec: Optional[Dict[str, Any]] = None) -> Tuple[str, str]:
    """(media_path, kind) of a sample, falling back to its rubric record."""
    rec = rec or {}
    path = kw.get("media_path") or kw.get("audio_path") or rec.get("media_path", "")
    kind = kw.get("modality") or rec.get("modality") or "audio"
    if kind == "video" and kw.get("use_audio_in_video"):
        kind = "video+audio"
    return path, (kind if kind in JUDGE_WORDS else "audio")


def _b64_file(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def _video_frames_b64(path: str, n: int) -> List[Tuple[float, str]]:
    """n uniformly spaced frames of a video as (timestamp_s, JPEG base64)."""
    import cv2

    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frames = []
    for i in range(n):
        idx = int((i + 0.5) * total / n)
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        scale = _JUDGE_FRAME_SIDE / max(frame.shape[:2])
        if scale < 1:
            frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", frame)
        if ok:
            t = idx / fps if fps > 0 else float(i)
            frames.append((t, base64.b64encode(buf.tobytes()).decode()))
    cap.release()
    if not frames:
        raise ValueError(f"no decodable frames in {path}")
    return frames


def _video_audio_b64(path: str) -> str:
    """The video's own audio track as 16 kHz mono WAV (same loader as qwen_omni_utils)."""
    import io

    import librosa
    import soundfile as sf

    wav, sr = librosa.load(path, sr=16000)
    buf = io.BytesIO()
    sf.write(buf, wav, sr, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode()


@functools.lru_cache(maxsize=32)
def _media_parts(path: str, kind: str = "audio") -> Tuple[Dict[str, Any], ...]:
    """OpenAI-compatible content parts that show the sample's media to the judge.

    Cached: the static judge scores all rollouts of a prompt against the same file.
    """
    if kind == "image":
        mime = mimetypes.guess_type(path)[0] or "image/jpeg"
        return ({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{_b64_file(path)}"}},)
    if kind.startswith("video"):
        parts = []
        for t, b64 in _video_frames_b64(path, _JUDGE_VIDEO_FRAMES):
            parts.append({"type": "text", "text": f"[frame at {t:.1f}s]"})
            parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        if kind == "video+audio":
            parts.append({"type": "input_audio",
                          "input_audio": {"data": _video_audio_b64(path), "format": "wav"}})
        return tuple(parts)
    fmt = "mp3" if path.lower().endswith(".mp3") else "wav"
    return ({"type": "input_audio", "input_audio": {"data": _b64_file(path), "format": fmt}},)


def _judge_prompt(question: str, response: str, rubrics: List[Dict[str, Any]],
                  kind: str = "audio", intuition: Optional[Dict[str, Any]] = None,
                  rollout_summary: Optional[Dict[str, Any]] = None) -> str:
    rubric_text = "\n".join(
        f"R{i+1} ({c['category']}, weight {c['weight']:.2f}): {c['criterion']}"
        for i, c in enumerate(rubrics)
    )
    readout_block = format_intuition_readout_block(intuition)
    attn_tag = format_rollout_attention_tag(rollout_summary)
    if readout_block:
        intuition_section = (
            f"\n[Student Internal Perceptual Readouts — Reference Only, NOT Grading Criteria]:\n"
            f"{INTUITION_READOUT_GUIDE}\n\n"
            f"{readout_block}\n"
        )
    elif attn_tag:
        if isinstance(rollout_summary, dict) and rollout_summary.get("mode") == "cpmi":
            intuition_section = (
                "\n[Student Perceptual PMI Attribution — Diagnostic Context Only, NOT a Grading Criterion]:\n"
                "(Positive PMI indicates words triggered by perceiving the media rather than text priors, "
                "NOT guaranteed accuracy — verify against the attached media; negative PMI indicates text-prior drift.)\n"
                f"{attn_tag}\n"
            )
        else:
            intuition_section = (
                f"\n[Student Attended Spans During Reasoning — Diagnostic Context Only, NOT a Grading Criterion]:\n"
                f"{attn_tag}\n"
            )
    else:
        intuition_section = ""
    w = JUDGE_WORDS[kind]
    return f"""You are an expert {w['noun']} response evaluator. {w['perceive']}, read the question, candidate response, and {len(rubrics)} binary rubrics. For each rubric, decide whether the candidate response satisfies it (Yes) or not (No).

[Question]: {question}
{intuition_section}
[Candidate Response]:
{response}

[Rubrics to evaluate]:
{rubric_text}

Return strictly JSON (no code fences):
{{{", ".join(f'"R{i+1}": "Yes|No"' for i in range(len(rubrics)))}}}"""


def _judge_one(
    sample_id: str,
    completion_text: str,
    question: str,
    media_path: str,
    rubrics: List[Dict[str, Any]],
    model: str,
    max_retries: int = 4,
    reasoning_effort: Optional[str] = None,
    kind: str = "audio",
    intuition: Optional[Dict[str, Any]] = None,
    rollout_summary: Optional[Dict[str, Any]] = None,
) -> Optional[float]:
    """Run the judge on one (sample, completion) pair. Returns Σ w_k · 1[Yes_k] or None on failure."""
    readout_block = format_intuition_readout_block(intuition)
    attn_tag = format_rollout_attention_tag(rollout_summary)
    sig_src = readout_block or attn_tag
    readout_sig = hashlib.sha1(sig_src.encode("utf-8")).hexdigest()[:8] if sig_src else ""
    cache_key = f"{sample_id}|{readout_sig}|{hash(completion_text)}"
    if cache_key in _score_cache:
        return _score_cache[cache_key]
    if not Path(media_path).exists():
        return None
    try:
        media_parts = _media_parts(media_path, kind)
    except Exception:
        return None
    prompt = _judge_prompt(
        question, completion_text, rubrics, kind,
        intuition=intuition, rollout_summary=rollout_summary,
    )
    client = _get_client()
    start = time.monotonic()
    temps = (0.0, 0.2, 0.4, 0.6)
    for attempt in range(max_retries):
        temp = temps[min(attempt, len(temps) - 1)]
        extra_kwargs = _create_kwargs(reasoning_effort, temperature=temp)
        finish_reason = None
        raw_txt = ""
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": [
                    *media_parts,
                    {"type": "text", "text": prompt},
                ]}],
                timeout=JUDGE_TIMEOUT,
                **extra_kwargs,
            )
            choice = resp.choices[0]
            finish_reason = getattr(choice, "finish_reason", None)
            raw_txt = choice.message.content or ""
            verdicts = _parse_json_response(raw_txt)
            if verdicts is None:
                raise ValueError("unparseable JSON response")
            score = 0.0
            for i, c in enumerate(rubrics, 1):
                v = verdicts.get(f"R{i}", "No")
                if isinstance(v, str) and v.strip().lower().startswith("y"):
                    score += c["weight"]
            _score_cache[cache_key] = score
            return score
        except Exception as e:
            waited = time.monotonic() - start
            msg = str(e)[:120]
            tail = raw_txt[-120:].replace("\n", "\\n")
            print(
                f"[rubric] attempt={attempt + 1}/{max_retries} finish_reason={finish_reason} "
                f"len={len(raw_txt)} waited={waited:.0f}s err={msg} tail={tail!r}",
                file=sys.stderr, flush=True,
            )
            if attempt + 1 == max_retries or waited > JUDGE_TIMEOUT - 1:
                break
            if any(k in msg for k in ("429", "503", "UNAVAILABLE", "RESOURCE_EXHAUSTED")):
                time.sleep(min(30, 2 * (2**attempt)))
                continue
            # transient parse / network — short backoff
            time.sleep(2)
    print(f"[rubric] gave up on an answer to {sample_id} after {waited:.0f}s: neutral score",
          file=sys.stderr, flush=True)
    return None


def rubric_reward(
    completions: List[List[Dict[str, str]]],
    kwargs_list: List[Dict[str, Any]],
    ref_generate=None,
    log_dir=None,
    reward_weight: float = 1.0,
    rubric_path: Optional[str] = None,
    rubric_judge_model: str = "gemini-2.5-flash",
    rubric_workers: int = 8,
    rubric_neutral: float = 0.5,
    rubric_judge_reasoning: Optional[str] = None,
    **_,
) -> List[float]:
    """Top-level reward function compatible with the trainer's registry."""
    if rubric_path is None:
        return [0.0] * len(completions)
    _load_rubrics(rubric_path)
    # Auto-pick reasoning_effort=low for gemini-3 series unless explicit override
    eff_reasoning = rubric_judge_reasoning
    if eff_reasoning is None and "gemini-3" in rubric_judge_model:
        eff_reasoning = "low"

    # Build judging tasks; samples without a rubric get the neutral fallback.
    tasks = []  # list of (i, fn_args) for those needing judging
    rewards: List[float] = [0.0] * len(completions)
    for i, kw in enumerate(kwargs_list):
        sample_id = str(kw.get("problem_id"))
        rec = _rubric_store.get(sample_id)
        if rec is None:
            rewards[i] = rubric_neutral * reward_weight
            continue
        completion_text = completions[i][0]["content"]
        media_path, kind = _media_of(kw, rec)
        tasks.append((i, sample_id, completion_text, kw.get("problem", ""),
                      media_path, kind, rec["rubrics"], kw.get("spacetime_pid_intuition"),
                      kw.get("rollout_attention_summary")))

    if not tasks:
        return rewards

    with ThreadPoolExecutor(max_workers=rubric_workers) as ex:
        fut_to_idx = {
            ex.submit(_judge_one, sid, ct, q, mp, rb, rubric_judge_model,
                      4, eff_reasoning, kind, intuition, rollout_summary): i
            for (i, sid, ct, q, mp, kind, rb, intuition, rollout_summary) in tasks
        }
        for fut in as_completed(fut_to_idx):
            idx = fut_to_idx[fut]
            try:
                s = fut.result()
            except Exception:
                s = None
            rewards[idx] = (s if s is not None else rubric_neutral) * reward_weight

    return rewards
