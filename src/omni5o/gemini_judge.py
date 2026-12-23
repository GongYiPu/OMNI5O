"""OMNI5O Gemini-3.1-Pro Judge & Offline Rubric Synthesizer (Methods 3A & 3B).

Supports both:
  - JUDGE_BACKEND=gemini (default): Native Google GenAI REST API (`generateContent`
    with inlineData base64 WAV audio), using `GEMINI_API_KEYS` or `GEMINI_API_KEY`.
  - JUDGE_BACKEND=openai: OpenAI-compatible chat completions proxy endpoint
    (`GEMINI_BASE_URL` / `OPENAI_BASE_URL`) using `input_audio` base64 WAV.

Implements Method 3A strict scoring-time decoupling:
  - Factuality head (`score_factuality_batch`): sees ONLY clean raw audio + Q + Ans
    (zero Ch2 caption contamination, preserving ~0.93+ factual accuracy).
  - Process/Grounding head (`score_process_batch`): sees raw audio + <think> +
    Ch2 `(z_all, z_focus, [z_speech])` + active Dynamic Rubric Pool R_t.
    It answers Yes/No per rubric, and the process score comes from those answers alone;
    `use_judge_overall=True` also asks for an overall 0-1 score and averages it in.
"""
from __future__ import annotations

import base64
import functools
import itertools
import json
import os
import re
import sys
import threading
import time
import urllib.error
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
    "These are question-free self-captions decoded from the student's middle-layer (L_mid) audio hidden "
    "states by a frozen reference model (on a muted carrier, without seeing the question or options):\n"
    "- z_all (Full Audio): what the student actually perceived across the ENTIRE clip before reasoning. "
    "Use it to spot missed sounds, acoustic hallucinations, or post-hoc prior fabrication.\n"
    "- z_focus (Top-35% Attended Focus): what the student perceived ONLY in the top-35% time frames "
    "highlighted by its question-to-audio cross-attention (the other 65% of frames are muted). "
    "Use it to check whether attention stayed on the decisive event or drifted onto irrelevant noise. "
    "(Because 65% of frames are muted, z_focus may omit continuous speech words or rhythm—do not penalize "
    "a sound solely for being absent from z_focus.)\n"
    "- z_speech (On-Demand Speech Probe, when shown): spoken-content/tone readout triggered when z_all "
    "mentions speech or vocals.\n"
    "These readouts are extra reference information for you, NOT grading criteria. They are very brief and may be "
    "incomplete or wrong: a sound missing from a readout does not prove the student missed it, and when a readout "
    "conflicts with the original audio, the original audio is right."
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
            except (urllib.error.URLError, urllib.error.HTTPError, KeyError, IndexError, TimeoutError, TypeError, ValueError) as exc:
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
        speech_line = (
            f"\n- L_mid On-Demand Speech Probe (z_speech): {intuition['z_speech']}"
            if intuition.get("z_speech")
            else ""
        )
        spans = intuition.get("kept_spans") or []
        spans_str = ", ".join(f"[{s:.2f}s-{e:.2f}s]" for s, e in spans) if spans else "n/a"
        ch2_block = (
            f"[Student Internal L{intuition.get('l_mid', '?')} Audio-Bottleneck Readouts (Question-Free)]:\n"
            f"- Full Audio Perception (z_all): {intuition.get('z_all', '')}\n"
            f"- Attended Top-35% Focus (z_focus, spans {spans_str}): {intuition.get('z_focus', '')}"
            f"{speech_line}"
        )
        cand_block = "\n\n".join(
            f"--- C{i} [Answer: {_extract_answer(c) or '?'}] ---\n{_extract_think(c)}"
            for i, c in enumerate(completions, 1)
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
            f"{ch2_block}\n\n"
            f"[Active Dynamic Rubrics]:\n{rubric_lines}\n\n"
            f"[Candidate Rollouts]:\n{cand_block}\n\n"
            f"For each candidate, return {ask}.\n"
            "Return strict JSON (no fences):\n"
            "{\"verdicts\": [{\"id\": \"C1\", \"rubrics\": {\"R1\": \"Yes|No\", ...}, "
            f"{own_score}\"note\": \"<=6 words\"}}, ...]}}"
        )

    def score_process_batch(
        self,
        audio_path: str,
        question: str,
        completions: Sequence[str],
        intuition: Dict[str, Any],
        rubrics: Sequence[Dict[str, Any]],
    ) -> Tuple[List[float], List[str]]:
        n = len(completions)
        if n == 0:
            return [], []
        prompt = self.build_process_prompt(question, completions, intuition, rubrics)
        audios = [audio_path] if (audio_path and Path(audio_path).is_file()) else []
        res = self._call_json(prompt, audio_paths=audios)
        verdicts = (res or {}).get("verdicts")
        if not isinstance(verdicts, list) or len(verdicts) != n:
            if n > 2:
                mid = n // 2
                ls, ln = self.score_process_batch(audio_path, question, completions[:mid], intuition, rubrics)
                rs, rn = self.score_process_batch(audio_path, question, completions[mid:], intuition, rubrics)
                return ls + rs, ln + rn
            return [0.5] * n, [""] * n

        weights = {r["id"]: float(r.get("weight", 0.0)) for r in rubrics}
        scores: List[float] = []
        notes: List[str] = []
        for item in verdicts:
            if not isinstance(item, dict):
                scores.append(0.5)
                notes.append("")
                continue
            rmap = item.get("rubrics")
            own = item.get("score") if self.use_judge_overall else None
            if isinstance(rmap, dict) and rmap and weights:
                w_sum = sum(weights.get(k, 0.0) for k in rmap if str(v_yes := rmap[k]).strip().lower().startswith("y"))
                # Weighted rubric pass rate, averaged with the judge's own score only if it was asked for one
                if own is not None:
                    try:
                        s = 0.5 * w_sum + 0.5 * max(0.0, min(1.0, float(own)))
                    except (TypeError, ValueError):
                        s = w_sum
                else:
                    s = w_sum
            else:
                try:
                    s = max(0.0, min(1.0, float(own)))
                except (TypeError, ValueError):
                    s = 0.5
            scores.append(max(0.0, min(1.0, float(s))))
            notes.append(str(item.get("note", ""))[:160])
        return scores, notes

    # --- Method 3B: Offline GT-Guided Failure Diagnosis & Rubric Synthesis ---

    def build_rubric_update_prompt(
        self,
        hard_cases: Sequence[Dict[str, Any]],
        current_rubrics: Sequence[Dict[str, Any]],
        max_add: int = 2,
        max_prune: int = 2,
    ) -> str:
        cur_block = "\n".join(
            f"- {r['id']} ({r.get('category','')}, w={float(r.get('weight',0)):.2f}): {r.get('title','')}: {r['criterion']}"
            for r in current_rubrics
        )
        case_lines = []
        for idx, hc in enumerate(hard_cases, 1):
            sp_line = f" | z_speech: {hc['z_speech']}" if hc.get("z_speech") else ""
            case_lines.append(
                f"Case {idx}: Q={hc.get('question','')} | GT={hc.get('gt','')} | Pred={hc.get('pred','')} "
                f"(correct={hc.get('correct')}, s_proc={hc.get('s_proc')})\n"
                f"  Student <think>: {str(hc.get('think',''))[:350]}\n"
                f"  z_all: {hc.get('z_all','')} | z_focus: {hc.get('z_focus','')}{sp_line}"
            )
        return (
            "You are an expert Rubric Designer improving an audio-reasoning RL student.\n"
            "Analyze these recent hard training cases (failures or suspected lucky prior guesses) where we give you "
            "the Ground Truth AND the student's internal Layer-L_mid perceptual readouts.\n"
            "Diagnose whether each case reflects: perception_blindness, acoustic_hallucination, attention_drift, "
            "or lucky_prior_guess, scanning the 8 audio-reasoning dimensions in your system instructions (acoustic "
            "grounding, temporal/sequential reasoning, multi-source disentanglement, paralinguistic cues, non-speech "
            "acoustics, counting, causal inference, cross-modal integration).\n"
            f"Then propose AT MOST {max_add} concise, non-redundant new rubric criteria to add to the pool, and AT MOST "
            f"{max_prune} non-seed rubric IDs (never prune R1 or R2) to retire.\n"
            "Use the L_mid readouts ONLY to diagnose why a case failed. Phrase every new criterion in terms of the "
            "candidate's <think> and the original audio; do NOT mention z_all, z_focus, z_speech, or any L_mid readout "
            "in it.\n\n"
            f"{INTUITION_READOUT_GUIDE}\n\n"
            f"[Current Rubric Pool]:\n{cur_block}\n\n"
            f"[Recent Hard Cases ({len(hard_cases)})]:\n" + "\n\n".join(case_lines) + "\n\n"
            "Return strict JSON (no fences):\n"
            "{\"diagnoses\": [{\"case\": 1, \"mode\": \"...\", \"reason\": \"...\"}], "
            "\"add_rubrics\": [{\"title\": \"...\", \"category\": \"...\", \"criterion\": \"...\", \"weight\": 0.25}], "
            "\"prune_ids\": [\"R3\"]}"
        )

    def synthesize_rubric_update(
        self,
        hard_cases: Sequence[Dict[str, Any]],
        current_rubrics: Sequence[Dict[str, Any]],
        max_add: int = 2,
        max_prune: int = 2,
    ) -> Optional[Dict[str, Any]]:
        if not hard_cases:
            return None
        prompt = self.build_rubric_update_prompt(hard_cases, current_rubrics, max_add=max_add, max_prune=max_prune)
        # Attach up to 2 representative audio files when available locally on disk
        audios = [hc["audio_path"] for hc in hard_cases[:2] if hc.get("audio_path") and Path(hc["audio_path"]).is_file()]
        return self._call_json(prompt, audio_paths=audios, system_prompt=self.rubric_system_prompt or None)
