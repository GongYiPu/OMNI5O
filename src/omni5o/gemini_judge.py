"""OMNI5O Gemini-3.1-Pro Judge & Per-Question Rubric Designer (Methods 3A & 3B).

Supports both:
  - JUDGE_BACKEND=gemini (default): Native Google GenAI REST API (`generateContent`
    with inlineData base64 WAV audio), using `GEMINI_API_KEYS` or `GEMINI_API_KEY`.
  - JUDGE_BACKEND=openai: OpenAI-compatible chat completions proxy endpoint
    (`GEMINI_BASE_URL` / `OPENAI_BASE_URL`) using `input_audio` base64 WAV.

Implements Method 3A strict scoring-time decoupling:
  - Factuality head (`score_factuality_batch`): sees ONLY clean raw audio + Q + Ans
    (zero Ch2 caption contamination, preserving ~0.93+ factual accuracy).
  - Process/Grounding head (`grade_process_batch`): sees raw audio + <think> +
    Ch2 `(z_all, z_focus, [z_speech])` + the question's own rubrics, but no ground truth.
    It answers Yes/No per rubric, and the process score comes from those answers alone;
    `use_judge_overall=True` also asks for an overall 0-1 score and averages it in.
Method 3B (`propose_rubrics`) also sees the ground truth, and only writes new rubrics.
"""
from __future__ import annotations

import base64
import functools
import http.client
import itertools
import json
import os
import re
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


DEFAULT_GEMINI_MODEL = "gemini-3.1-pro-preview"
DEFAULT_EVOLVING_SYSTEM_PROMPT_PATH = Path(__file__).resolve().parents[2] / "data" / "evolving_rubric_system_prompt.md"


def load_evolving_rubric_system_prompt(path: Optional[str] = None) -> str:
    """Load the AudioRubrics-aligned evolving rubric system prompt markdown."""
    env_path = os.environ.get("EVOLVING_SYSTEM_PROMPT_PATH", "").strip()
    if path:
        target = Path(path)
        if not target.is_file():
            raise FileNotFoundError(f"Evolving rubric system prompt not found: {target}")
        return target.read_text(encoding="utf-8").strip()
    if env_path:
        target = Path(env_path)
        if not target.is_file():
            raise FileNotFoundError(f"EVOLVING_SYSTEM_PROMPT_PATH not found: {target}")
        return target.read_text(encoding="utf-8").strip()
    if DEFAULT_EVOLVING_SYSTEM_PROMPT_PATH.is_file():
        return DEFAULT_EVOLVING_SYSTEM_PROMPT_PATH.read_text(encoding="utf-8").strip()
    return ""

INTUITION_READOUT_GUIDE = (
    "[How to Read Student Internal Perceptual Readouts]:\n"
    "These are question-free self-captions decoded from the student's middle-layer (L_mid) hidden "
    "states by a frozen reference model (on blank/muted carriers, without seeing the question or options):\n"
    "- z_all (Full Audio or Joint Fusion): what the student perceived across the full clip before reasoning. "
    "Use it to spot missed cues, hallucinations, or post-hoc prior fabrication.\n"
    "- Audio Timeline (Segmented H_A, when shown): time-windowed local audio perceptions with QK attention share "
    "for each window, capturing temporal order and concurrent sounds.\n"
    "- z_v / z_a (PID Unimodal Tracks, when shown for Omni inputs): visual-only (z_v, plus z_v_focus or per-frame "
    "timeline) and audio-only (z_a) perceptions decoded independently so one modality cannot hijack the other.\n"
    "- z_focus (Top-35% Attended Focus): what the student perceived ONLY in the top-35% time frames "
    "highlighted by its question-to-audio cross-attention (the other 65% of frames are muted). "
    "Use it to check whether attention stayed on the decisive event or drifted onto irrelevant noise. "
    "(Because 65% of frames are muted, z_focus may omit continuous speech words or rhythm—do not penalize "
    "a sound solely for being absent from z_focus.)\n"
    "- z_speech (On-Demand Speech Probe, when shown): spoken-content/tone readout triggered when audio readouts "
    "mention speech or vocals.\n"
    "These readouts are extra reference information for you, NOT grading criteria. They are very brief and may be "
    "incomplete or wrong: a sound or visual detail missing from a readout does not prove the student missed it, "
    "and when a readout conflicts with the original media, the original media is right."
)
DEFAULT_GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"
_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL | re.IGNORECASE)


def _strip_code_fences(text: str) -> str:
    txt = (text or "").strip()
    txt = txt.rsplit("</think>", 1)[-1].strip()
    txt = re.sub(r"^```(?:json)?\s*", "", txt)
    txt = re.sub(r"\s*```\s*$", "", txt)
    return txt.strip()


def _parse_json_safe(text: str) -> Optional[Dict[str, Any]]:
    cleaned = _strip_code_fences(text)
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


@functools.lru_cache(maxsize=64)
def _audio_b64_and_mime(audio_path: str) -> Tuple[str, str]:
    p = Path(audio_path)
    data = p.read_bytes()
    b64 = base64.b64encode(data).decode("ascii")
    ext = p.suffix.lower().lstrip(".")
    mime = {"mp3": "audio/mp3", "flac": "audio/flac", "ogg": "audio/ogg", "m4a": "audio/mp4"}.get(ext, "audio/wav")
    return b64, mime


def _extract_think(text: str, limit: int = 800) -> str:
    m = _THINK_RE.search(text or "")
    s = (m.group(1) if m else (text or "")).strip()
    return (s[:limit] + " ...[truncated]") if len(s) > limit else s


def _extract_answer(text: str) -> str:
    m = _ANSWER_RE.search(text or "")
    return m.group(1).strip() if m else ""


def _readout_block(intuition: Dict[str, Any]) -> str:
    l_mid = intuition.get("l_mid", "?")
    spans = intuition.get("kept_spans") or []
    spans_str = ", ".join(f"[{s:.2f}s-{e:.2f}s]" for s, e in spans) if spans else "n/a"
    aud_tl = intuition.get("audio_timeline") or []
    vis_tl = intuition.get("visual_timeline") or []
    speech_line = (
        f"\n- L_mid On-Demand Speech Probe (z_speech): {intuition['z_speech']}"
        if intuition.get("z_speech")
        else ""
    )

    if intuition.get("z_v") or vis_tl:
        lines = [f"[Student Internal L{l_mid} Spacetime PID Omni Readouts (Question-Free)]:"]
        if "alpha_v" in intuition or "alpha_a" in intuition:
            av = float(intuition.get("alpha_v", 0.0)) * 100.0
            aa = float(intuition.get("alpha_a", 0.0)) * 100.0
            lines.append(f"- QK Modality Share: visual={av:.0f}%, audio={aa:.0f}%")
        if intuition.get("z_v"):
            lines.append(f"- Visual Perception (z_v): {intuition['z_v']}")
        if vis_tl:
            lines.append("- Visual Frame Timeline:")
            for f in vis_tl:
                lines.append(f"  * F{f.get('frame', '?')} (QK {float(f.get('qk', 0.0))*100:.0f}%): {f.get('text', '')}")
        elif intuition.get("z_v_focus"):
            lines.append(f"- Visual Top-35% Focus (z_v_focus): {intuition['z_v_focus']}")
        if intuition.get("z_a"):
            lines.append(f"- Audio Perception (z_a): {intuition['z_a']}")
        if aud_tl:
            lines.append("- Audio Timeline (Segmented H_A):")
            for seg in aud_tl:
                lines.append(
                    f"  * [{float(seg.get('start', 0.0)):.2f}s-{float(seg.get('end', 0.0)):.2f}s] "
                    f"(QK {float(seg.get('qk', 0.0))*100:.0f}%): {seg.get('text', '')}"
                )
        if intuition.get("z_focus"):
            lines.append(f"- Attended Top-35% Focus (z_focus, spans {spans_str}): {intuition['z_focus']}")
        if intuition.get("z_all"):
            lines.append(f"- Joint Fusion (z_all): {intuition['z_all']}")
        return "\n".join(lines) + speech_line

    seg_lines = ""
    if aud_tl:
        items = "\n".join(
            f"  * [{float(seg.get('start', 0.0)):.2f}s-{float(seg.get('end', 0.0)):.2f}s] "
            f"(QK {float(seg.get('qk', 0.0))*100:.0f}%): {seg.get('text', '')}"
            for seg in aud_tl
        )
        seg_lines = f"\n- Audio Timeline (Segmented H_A):\n{items}"
    return (
        f"[Student Internal L{l_mid} Audio-Bottleneck Readouts (Question-Free)]:\n"
        f"- Full Audio Perception (z_all): {intuition.get('z_all', '')}"
        f"{seg_lines}\n"
        f"- Attended Top-35% Focus (z_focus, spans {spans_str}): {intuition.get('z_focus', '')}"
        f"{speech_line}"
    )


def _candidate_block(completions: Sequence[str], correct: Optional[Sequence[bool]] = None) -> str:
    blocks = []
    for i, c in enumerate(completions, 1):
        mark = "" if correct is None else (", correct" if correct[i - 1] else ", wrong")
        blocks.append(f"--- C{i} [Answer: {_extract_answer(c) or '?'}{mark}] ---\n{_extract_think(c)}")
    return "\n\n".join(blocks)


def _rubric_marks(rubrics: Any) -> Dict[str, bool]:
    """Read one candidate's Yes/No map; accepts keys such as "r1" or "R1 (Grounding)"."""
    marks: Dict[str, bool] = {}
    for key, value in rubrics.items() if isinstance(rubrics, dict) else ():
        m = re.match(r"\s*(R\d+)\b", str(key), re.IGNORECASE)
        if m:
            marks[m.group(1).upper()] = str(value).strip().lower().startswith(("y", "true", "1"))
    return marks


def _unit_score(value: Any) -> Optional[float]:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return max(0.0, min(1.0, x)) if x == x else None


def combine_decoupled_scores(s_fact: float, s_proc: float, lam: float = 0.3) -> float:
    """Pareto-optimal Method 3A combination: (1 - lam) * s_fact + lam * s_proc."""
    lam = max(0.0, min(1.0, float(lam)))
    return (1.0 - lam) * float(s_fact) + lam * float(s_proc)


class GeminiJudgeClient:
    """Multi-key client for Gemini-3.1-Pro multimodal audio judging & rubric updates."""

    def __init__(
        self,
        model: Optional[str] = None,
        backend: Optional[str] = None,
        api_keys: Optional[Sequence[str]] = None,
        base_url: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        timeout: int = 90,
        max_retries: int = 4,
        rubric_system_prompt_path: Optional[str] = None,
        use_judge_overall: bool = False,
        max_tokens: Optional[int] = None,
        disable_thinking: Optional[bool] = None,
    ):
        self.model = model or os.environ.get("JUDGE_MODEL") or DEFAULT_GEMINI_MODEL
        self.backend = (backend or os.environ.get("JUDGE_BACKEND") or "gemini").lower()
        self.reasoning_effort = reasoning_effort if reasoning_effort is not None else os.environ.get("JUDGE_REASONING", "low")
        if api_keys is not None:
            keys = [k.strip() for k in api_keys if k and k.strip()]
        else:
            raw = os.environ.get("GEMINI_API_KEYS", "") or os.environ.get("GEMINI_API_KEY", "") or os.environ.get("OPENAI_API_KEY", "")
            keys = [k.strip() for k in raw.split(",") if k.strip()]
        self.api_keys = keys or [""]
        self._key_cycle = itertools.cycle(self.api_keys)
        self._key_lock = threading.Lock()
        self.base_url = (
            base_url
            or os.environ.get("GEMINI_API_BASE")
            or os.environ.get("GEMINI_BASE_URL")
            or (DEFAULT_GEMINI_BASE if self.backend == "gemini" else "https://generativelanguage.googleapis.com/v1beta/openai/")
        ).rstrip("/")
        self.timeout = int(timeout)
        self.max_retries = int(max_retries)
        self.use_judge_overall = bool(use_judge_overall)
        self.max_tokens = int(max_tokens if max_tokens is not None else os.environ.get("JUDGE_MAX_TOKENS", "4096"))
        if disable_thinking is not None:
            self.disable_thinking = bool(disable_thinking)
        else:
            self.disable_thinking = os.environ.get("JUDGE_DISABLE_THINKING", "").strip().lower() in ("1", "true", "yes")
        self.rubric_system_prompt = load_evolving_rubric_system_prompt(rubric_system_prompt_path)

    def _next_key(self) -> str:
        with self._key_lock:
            return next(self._key_cycle)

    def build_gemini_payload(
        self,
        prompt_text: str,
        audio_paths: Sequence[str] = (),
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
    ) -> Dict[str, Any]:
        """Build native Google GenAI `generateContent` JSON payload with inline WAV bytes."""
        parts: List[Dict[str, Any]] = []
        for ap in audio_paths:
            if ap and Path(ap).is_file():
                b64, mime = _audio_b64_and_mime(str(ap))
                parts.append({"inlineData": {"mimeType": mime, "data": b64}})
        parts.append({"text": prompt_text})
        gen_cfg: Dict[str, Any] = {
            "temperature": float(temperature),
            "maxOutputTokens": self.max_tokens,
            "responseMimeType": "application/json",
        }
        eff = (self.reasoning_effort or "").strip().lower()
        if eff:
            if "gemini-3" in self.model:
                gen_cfg["thinkingConfig"] = {"thinkingLevel": eff.upper()}
            elif "gemini-2.5" in self.model:
                budgets = {"low": 1024, "medium": 4096, "high": 8192}
                if eff in budgets:
                    gen_cfg["thinkingConfig"] = {"thinkingBudget": budgets[eff]}
        payload: Dict[str, Any] = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": gen_cfg,
        }
        sys_txt = (system_prompt or "").strip()
        if sys_txt:
            payload["systemInstruction"] = {"parts": [{"text": sys_txt}]}
        return payload

    def build_openai_payload(
        self,
        prompt_text: str,
        audio_paths: Sequence[str] = (),
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
    ) -> Dict[str, Any]:
        """Build OpenAI-compatible chat completions payload with `input_audio` WAV."""
        content: List[Dict[str, Any]] = []
        for ap in audio_paths:
            if ap and Path(ap).is_file():
                b64, mime = _audio_b64_and_mime(str(ap))
                fmt = mime.split("/")[-1]
                content.append({"type": "input_audio", "input_audio": {"data": b64, "format": fmt}})
        content.append({"type": "text", "text": prompt_text})
        messages: List[Dict[str, Any]] = []
        sys_txt = (system_prompt or "").strip()
        if sys_txt:
            messages.append({"role": "system", "content": sys_txt})
        messages.append({"role": "user", "content": content})
        payload: Dict[str, Any] = {
            "model": self.model,
            "temperature": float(temperature),
            "max_tokens": self.max_tokens,
            "messages": messages,
        }
        eff = (self.reasoning_effort or "").strip().lower()
        if eff:
            payload["reasoning_effort"] = eff
        if self.disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        return payload

    def _post_json(self, url: str, payload: Dict[str, Any], headers: Dict[str, str]) -> Dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json", **headers}, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _call_json(
        self,
        prompt_text: str,
        audio_paths: Sequence[str] = (),
        system_prompt: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        last_reason: Optional[str] = None
        last_txt = ""
        for attempt in range(self.max_retries):
            key = self._next_key()
            temp = 0.0 if attempt == 0 else min(0.6, 0.2 * attempt)
            try:
                if self.backend == "openai":
                    url = f"{self.base_url}/chat/completions"
                    payload = self.build_openai_payload(
                        prompt_text, audio_paths, system_prompt=system_prompt, temperature=temp
                    )
                    data = self._post_json(url, payload, {"Authorization": f"Bearer {key}"})
                    choice = data["choices"][0]
                    last_reason = choice.get("finish_reason")
                    msg = choice.get("message") or {}
                    txt = msg.get("content") or ""
                else:
                    url = f"{self.base_url}/models/{self.model}:generateContent?key={key}"
                    payload = self.build_gemini_payload(
                        prompt_text, audio_paths, system_prompt=system_prompt, temperature=temp
                    )
                    data = self._post_json(url, payload, {})
                    cand = data["candidates"][0]
                    last_reason = cand.get("finishReason")
                    txt = cand["content"]["parts"][0].get("text") or ""
                last_txt = txt
                parsed = _parse_json_safe(txt)
                if parsed is not None:
                    return parsed
            except (OSError, http.client.HTTPException, KeyError, IndexError, TypeError, ValueError) as exc:
                last_reason = type(exc).__name__
            time.sleep(min(2.0 ** attempt, 8.0))
        tail = last_txt[-120:].replace("\n", "\\n")
        print(
            f"[OMNI5O Judge] JSON parse/call failed after {self.max_retries} attempts "
            f"(finish_reason={last_reason}, len={len(last_txt)}, tail={tail!r})",
            file=sys.stderr,
        )
        return None

    # --- Method 3A: Decoupled Head 1 (Clean Raw-Audio Factuality) ------------

    def build_factuality_prompt(self, question: str, completions: Sequence[str]) -> str:
        """Factuality prompt sees ONLY raw audio + question + candidate answers (zero Ch2!)."""
        lines = [
            f"C{i}: [Answer: {_extract_answer(c) or '?'}] {_extract_think(c, 500)}"
            for i, c in enumerate(completions, 1)
        ]
        cand_block = "\n".join(lines)
        return (
            "You are an objective audio factuality judge. Listen ONLY to the attached original audio and read the "
            "question and candidate answers.\n"
            f"[Question]: {question}\n\n"
            f"[Candidate Responses]:\n{cand_block}\n\n"
            f"Score each candidate C1..C{len(completions)} on factual correctness relative to the audio in [0.0, 1.0].\n"
            "Return strict JSON (no markdown fences): {\"scores\": [float, ...]}"
        )

    def score_factuality_batch(
        self,
        audio_path: str,
        question: str,
        completions: Sequence[str],
    ) -> List[float]:
        n = len(completions)
        if n == 0 or not audio_path:
            return [0.5] * n
        prompt = self.build_factuality_prompt(question, completions)
        res = self._call_json(prompt, audio_paths=[audio_path])
        scores = (res or {}).get("scores")
        if isinstance(scores, list) and len(scores) == n:
            try:
                return [max(0.0, min(1.0, float(x))) for x in scores]
            except (TypeError, ValueError):
                pass
        return [0.5] * n

    # --- Method 3A: Decoupled Head 2 (Ch2 Intuition + Dynamic Rubric Process) --

    def build_process_prompt(
        self,
        question: str,
        completions: Sequence[str],
        intuition: Dict[str, Any],
        rubrics: Sequence[Dict[str, Any]],
    ) -> str:
        rubric_lines = "\n".join(
            f"- {r['id']} ({r.get('title', '')}, w={float(r.get('weight', 0.0)):.2f}): {r['criterion']}"
            for r in rubrics
        )
        ask, own_score = "binary Yes/No for every rubric ID", ""
        if self.use_judge_overall:
            ask, own_score = "binary Yes/No per rubric ID and a process grounding score in [0.0, 1.0]", "\"score\": float, "
        return (
            "You are an expert multimodal grounding and process-rubric judge. Listen to the attached original audio and "
            f"grade EACH candidate C1..C{len(completions)} against the dynamic rubrics. The student's question-free L_mid "
            "audio-bottleneck readouts are provided only as extra reference information.\n"
            "IMPORTANT (Asymmetric Judging Rule):\n"
            "- The original audio decides what is true. Use z_all/z_focus only to understand what the student perceived "
            "before reasoning and where a candidate's reasoning went wrong.\n"
            "- Penalize any candidate whose <think> relies on guessing/stereotypes or hallucinates sounds absent from "
            "the original audio, even if its final letter looks plausible.\n"
            "- Do NOT penalize a candidate solely because its <think> differs from z_all/z_focus. If the original audio "
            "supports the <think>, disagreeing with a readout or adding finer-grained acoustic details that it omitted "
            "is valid (deeper-layer refinement).\n\n"
            f"{INTUITION_READOUT_GUIDE}\n\n"
            f"[Question]: {question}\n\n"
            f"{_readout_block(intuition)}\n\n"
            f"[Active Dynamic Rubrics]:\n{rubric_lines}\n\n"
            f"[Candidate Rollouts]:\n{_candidate_block(completions)}\n\n"
            f"For each candidate, return {ask}.\n"
            "Return strict JSON (no fences):\n"
            "{\"verdicts\": [{\"id\": \"C1\", \"rubrics\": {\"R1\": \"Yes|No\", ...}, "
            f"{own_score}\"note\": \"<=6 words\"}}, ...]}}"
        )

    def _grade_process_single(
        self,
        audio_path: str,
        question: str,
        completions: Sequence[str],
        intuition: Dict[str, Any],
        rubrics: Sequence[Dict[str, Any]],
    ) -> Optional[Tuple[Dict[str, List[bool]], List[Optional[float]], List[str]]]:
        n = len(completions)
        prompt = self.build_process_prompt(question, completions, intuition, rubrics)
        audios = [audio_path] if (audio_path and Path(audio_path).is_file()) else []
        verdicts = (self._call_json(prompt, audio_paths=audios) or {}).get("verdicts")
        if not isinstance(verdicts, list) or len(verdicts) != n or not all(isinstance(v, dict) for v in verdicts):
            return None
        # Match by candidate ID, since the judge may reorder them; without usable IDs, trust the order.
        by_id = {str(v.get("id", "")).strip().upper(): v for v in verdicts}
        if all(f"C{i}" in by_id for i in range(1, n + 1)):
            verdicts = [by_id[f"C{i}"] for i in range(1, n + 1)]
        marks = [_rubric_marks(v.get("rubrics")) for v in verdicts]
        # A rubric counts only if the judge graded every candidate on it.
        passes = {r["id"]: [m[r["id"]] for m in marks] for r in rubrics if all(r["id"] in m for m in marks)}
        overall = [_unit_score(v.get("score")) if self.use_judge_overall else None for v in verdicts]
        if not passes and all(s is None for s in overall):
            return None
        return passes, overall, [str(v.get("note") or "")[:160] for v in verdicts]

    def grade_process_batch(
        self,
        audio_path: str,
        question: str,
        completions: Sequence[str],
        intuition: Dict[str, Any],
        rubrics: Sequence[Dict[str, Any]],
    ) -> Optional[Tuple[Dict[str, List[bool]], List[Optional[float]], List[str]]]:
        """Grade every candidate on every rubric, splitting into smaller batches if truncated.

        Returns (passes, overall, notes): passes[rubric_id][i] is candidate i's Yes/No and overall[i]
        is the judge's own grounding score (None if missing, and always None unless use_judge_overall).
        Returns None if the reply is unusable.
        """
        out = self._grade_process_single(audio_path, question, completions, intuition, rubrics)
        if out is not None or len(completions) <= 2:
            return out
        mid = len(completions) // 2
        left = self.grade_process_batch(audio_path, question, completions[:mid], intuition, rubrics)
        if left is None:
            return None
        right = self.grade_process_batch(audio_path, question, completions[mid:], intuition, rubrics)
        if right is None:
            return None
        left_p, left_o, left_n = left
        right_p, right_o, right_n = right
        passes = {rid: left_p[rid] + right_p[rid] for rid in left_p if rid in right_p}
        overall = left_o + right_o
        if not passes and all(s is None for s in overall):
            return None
        return passes, overall, left_n + right_n

    # --- Method 3B: Per-Question Rubric Evolution ----------------------------

    def build_rubric_proposal_prompt(
        self,
        question: str,
        gt: str,
        completions: Sequence[str],
        correct: Optional[Sequence[bool]],
        intuition: Dict[str, Any],
        current_rubrics: Sequence[Dict[str, Any]],
        max_new: int = 3,
    ) -> str:
        """Ask for new rubrics for ONE question, based on the student's current answers to it."""
        cur_block = "\n".join(f"- {r['id']} ({r.get('title', '')}): {r['criterion']}" for r in current_rubrics)
        return (
            "You are an expert Rubric Designer improving an audio-reasoning RL student. Listen to the attached original "
            "audio. You get ONE training question, its Ground Truth, its current rubrics, and the student's "
            f"{len(completions)} current answers to it.\n"
            "First diagnose what separates the better reasoning from the worse reasoning among these answers "
            "(perception_blindness, acoustic_hallucination, attention_drift, or lucky_prior_guess), scanning the "
            "8 audio-reasoning dimensions in your system instructions (acoustic grounding, temporal/sequential "
            "reasoning, multi-source disentanglement, paralinguistic cues, non-speech acoustics, counting, causal "
            "inference, cross-modal integration).\n"
            f"Then propose AT MOST {max_new} concise new rubric criteria for THIS question. Every new criterion must:\n"
            "- separate these answers: some of them should pass it and some should fail it;\n"
            "- be specific to this question and its audio, and cover something that the current rubrics do not;\n"
            "- be checkable from the candidate's <think> and the original audio, and be phrased so that 'Yes' means "
            "good reasoning;\n"
            "- grade the reasoning, not the final answer: never name or hint at the correct option. A correct answer "
            "can be a lucky guess, and a wrong answer can still be well grounded.\n"
            "Return an empty list only if you cannot find such a criterion.\n"
            "Use the L_mid readouts ONLY to diagnose why an answer failed; do NOT mention z_all, z_focus, z_speech, z_v, z_a, or "
            "any L_mid readout in a criterion.\n\n"
            f"{INTUITION_READOUT_GUIDE}\n\n"
            f"[Question]: {question}\n"
            f"[Ground Truth]: {gt or 'n/a'}\n\n"
            f"{_readout_block(intuition)}\n\n"
            f"[Current Rubrics of This Question]:\n{cur_block}\n\n"
            f"[Candidate Answers]:\n{_candidate_block(completions, correct)}\n\n"
            "Return strict JSON (no fences):\n"
            "{\"diagnosis\": {\"mode\": \"...\", \"reason\": \"<short>\"}, "
            "\"add_rubrics\": [{\"title\": \"...\", \"category\": \"...\", \"criterion\": \"...\", \"weight\": 0.25}]}"
        )

    def propose_rubrics(
        self,
        audio_path: str,
        question: str,
        gt: str,
        completions: Sequence[str],
        correct: Optional[Sequence[bool]],
        intuition: Dict[str, Any],
        current_rubrics: Sequence[Dict[str, Any]],
        max_new: int = 3,
    ) -> Optional[Dict[str, Any]]:
        """Returns {"diagnosis": ..., "add_rubrics": [...]}, or None if the judge gave no usable reply."""
        prompt = self.build_rubric_proposal_prompt(
            question, gt, completions, correct, intuition, current_rubrics, max_new
        )
        audios = [audio_path] if (audio_path and Path(audio_path).is_file()) else []
        return self._call_json(prompt, audio_paths=audios, system_prompt=self.rubric_system_prompt or None)
