"""Teacher-API multimodal rubric reward (TeacherJudge / TeacherEditor /
RubricValidator / RubricMemory of the evidence-resolver design).

Per sample, every active criterion is judged on every rollout by a frozen teacher,
one criterion per call (strict JSON, evidence-cited, temperature 0). The judge sees
the full media, the question, the rollout's response and the rollout's evidence
cards: with `--policy_evidence` these come from the policy's own attention while it
read the question and wrote that response (E = A_mm · A_mr, omni_r1.evidence), and
two fixed grounding criteria (G1 / G2) check them; otherwise the offline cards of
`--evidence_path` are shared by all rollouts. Every
`update_interval` steps a teacher editor proposes structured edits (ADD / EDIT /
SPLIT / MERGE / DELETE / REWEIGHT) to the sample's checklist; the validator checks
each edit, probes new criteria on the rollout group and accepts the update only if
coverage and discrimination do not drop and redundancy does not rise. Accepted
edits become a new version in the per-sample RubricMemory and already score the
current group.

    R_rub = Σ_k w_k s_k / Σ_k w_k   (negative criteria: s = 1 - score;
                                       abstentions / judge failures: s = neutral)

Nothing is trained here; the policy is trained by the existing GRPO trainer with
R = R_acc + R_format + γ·R_rub + δ·R_overthinking.

Anti-reward-hacking: rubric dropout hides a random fraction of each prompt's
criteria per step (same subset for all its rollouts), and an optional rubric-free
holdout judge scores rollouts for monitoring only (logged, never a reward).

Deliberate deviations from the design document (see README, "Teacher-API rubric"):
the memory is keyed by sample (criteria are instance-specific); the judge sees the
full media next to the evidence cards (evidence_mode "cards+full"; "cards" is the
document's evidence-only judging); "insufficient_evidence" is a neutral abstention,
not 0 before the polarity flip; saturated criteria are not deleted.
"""
from __future__ import annotations

import base64
import functools
import hashlib
import io
import json
import os
import random
import re
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from omni_r1 import rubric_reward as _rr
from omni_r1.evidence import _iou

# --- data models (design §2) -----------------------------------------------------


@dataclass
class RubricItem:
    id: str
    criterion: str
    modality: str = "cross_modal"
    evidence_requirement: str = ""
    pass_condition: str = ""
    polarity: str = "positive"            # positive | negative (verdict 1 = flaw present)
    weight: float = 1.0
    version: int = 0
    status: str = "active"                # active | deleted | merged
    evidence_anchor: dict = field(default_factory=dict)


@dataclass
class CriterionVerdict:
    criterion_id: str
    verdict: int                          # 0 / 1: the criterion is satisfied
    score: float                          # 0.0 ~ 1.0
    evidence_ids: list
    answer_span: str
    reason: str
    judge_model: str
    raw_response: dict
    abstain: bool = False                 # insufficient evidence / judge failure -> neutral


@dataclass
class EditOperation:
    op: str                               # ADD | EDIT | SPLIT | MERGE | DELETE | REWEIGHT
    criterion_id: Optional[str] = None
    new_criterion: Optional[dict] = None
    evidence_anchor: Optional[dict] = None
    reason: str = ""
    supporting_rollouts: list = field(default_factory=list)


OPS = ("ADD", "EDIT", "SPLIT", "MERGE", "DELETE", "REWEIGHT")
_ITEM_FIELDS = ("criterion", "modality", "evidence_requirement", "pass_condition", "polarity")

# --- prompts (design §9.2, §11.3) ---------------------------------------------------

JUDGE_SYSTEM_PROMPT = """You are a strict multimodal rubric judge. Your only task is to decide whether ONE criterion is satisfied by the candidate answer.

You are given:
- M0, when attached: the full original input (audio / image / video). It is the ground truth for what the input contains.
- The question the answering model was asked, and its candidate answer (its full text response).
- Evidence cards E1, E2, ...: segments or regions of the input that the answering model itself attended to while reading the question and writing its reasoning, read from its own attention, each with its time span or box and the clip / crop. A card shows where the model looked, not what is true. A card marked "reference model" was instead selected offline by another model's attention to the question.

Rules:
1. Judge only from M0, the evidence cards, the question and the answer.
2. Do not modify the criterion and do not create new criteria.
3. If the evidence is insufficient to decide, output verdict=0, score=0, reason="insufficient_evidence".
4. Output JSON only, no Markdown.
5. Cite the evidence you used in evidence_ids (card ids such as "E1", or "M0"), or leave it empty and say in reason that no evidence was usable.
6. answer_span must be copied verbatim from the answer (empty if nothing in the answer is relevant).
7. For a criterion with polarity "negative", verdict=1 means the described flaw IS present in the answer.

Output JSON schema:
{"verdict": 0 or 1, "score": 0.0 to 1.0, "evidence_ids": ["..."], "answer_span": "...", "reason": "..."}"""

EDITOR_SYSTEM_PROMPT = """You maintain the multimodal rubric (checklist) of ONE sample (Rubric Editor). You do NOT score answers.
From the failure cases, per-criterion statistics and uncovered evidence you are given, make the minimal necessary structured edits to the current checklist.

Rules:
1. Propose edits only from the provided evidence (cards / media) and failure cases.
2. Never write the reference final answer (such as the correct option letter) into a criterion.
3. Every new criterion must be:
   - atomic: checks exactly one thing, in one sentence;
   - observable: tied to concrete media evidence or an answer span;
   - decidable: has an explicit pass_condition;
   - modality-grounded: has a modality and an evidence_anchor (card_id of an evidence card and/or start/end in seconds or bbox_norm [x0, y0, x1, y1] in 0-1);
   - non-duplicate: does not overlap existing criteria.
4. Prefer ADD for uncovered salient evidence; EDIT / SPLIT ambiguous criteria; MERGE duplicates; DELETE only undecidable criteria (never delete a criterion only because every rollout passes it).
5. At most {max_ops} operations.
6. Every operation has a reason and supporting_rollouts (rollout ids such as "r2").
7. Do not output an overall score and do not rewrite the whole rubric.
8. Output JSON only, no Markdown.

Output JSON:
{"diagnosis": {"coverage_gaps": [], "ambiguous_criteria": [], "redundant_criteria": [], "saturated_criteria": []},
 "operations": [{"op": "ADD|EDIT|SPLIT|MERGE|DELETE|REWEIGHT", "criterion_id": "...", "new_criterion": {...},
                 "evidence_anchor": {...}, "reason": "...", "supporting_rollouts": ["r1"]}]}
new_criterion fields: id, criterion, modality, evidence_requirement, pass_condition, polarity (positive|negative), weight.
SPLIT: criterion_id is the criterion to split; new_criterion = {"items": [<criterion>, <criterion>, ...]}.
MERGE: criterion_id is the criterion kept; new_criterion = {"merge_ids": ["C2", ...], <merged criterion fields>}.
REWEIGHT: new_criterion = {"weight": <non-negative number>}."""

HOLDOUT_SYSTEM_PROMPT = """You are an independent grader. No rubric is given: judge the candidate answer as a whole.
Look at the attached input, read the question, the reference final answer and the candidate answer, then rate the answer's overall quality from 0 to 10, weighing equally:
correctness of the final answer; faithfulness to what the input actually contains (no invented content); relevance and concision (no padding or checklist-style filler); soundness of the reasoning.
Output JSON only: {"score": <number from 0 to 10>, "reason": "<one sentence>"}"""

PROMPT_HASH =hashlib.sha1((JUDGE_SYSTEM_PROMPT + EDITOR_SYSTEM_PROMPT).encode()).hexdigest()[:12]
_RATE_LIMIT = ("429", "503", "UNAVAILABLE", "RESOURCE_EXHAUSTED")
_LETTER_RE = re.compile(r"<answer>\s*([A-Za-z])\s*</answer>")
_SENTENCE_SPLIT = re.compile(r"(?<=[.;!?])\s+(?=[A-Z])")
_SELECT = r"(?i:\b(?:answer|option|choice|chooses?|selects?|picks?|letter)\b)"


# --- helpers --------------------------------------------------------------------------

def _strip_fences(txt: str) -> str:
    txt = re.sub(r"^```(?:json)?\s*", "", txt.strip())
    return re.sub(r"\s*```\s*$", "", txt)


def _chat_json(model, system, content, reasoning_effort, max_retries, parse):
    """One teacher call whose JSON reply is validated by `parse`; retried on failure."""
    err = None
    for attempt in range(max_retries + 1):
        try:
            resp = _rr._get_client().chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": content}],
                timeout=180,
                **_rr._create_kwargs(reasoning_effort),
            )
            return parse(json.loads(_strip_fences(resp.choices[0].message.content or "")))
        except Exception as e:  # API error, malformed JSON or schema violation
            err = e
            if attempt < max_retries:
                time.sleep(min(30, 2 * 2 ** attempt) if any(k in str(e) for k in _RATE_LIMIT) else 1)
    raise RuntimeError(f"teacher call failed after {max_retries + 1} attempts: {err}")


def _words(s) -> set:
    return set(re.findall(r"[a-z0-9]+", str(s).lower()))


def _jaccard(a, b) -> float:
    A, B = _words(a), _words(b)
    return len(A & B) / len(A | B) if A | B else 0.0


def _pvar(xs) -> float:
    return statistics.pvariance(xs) if len(xs) > 1 else 0.0


def _adjusted(item: RubricItem, v: Optional[CriterionVerdict], neutral: float) -> float:
    """Criterion score in "higher is better" form: negative criteria flipped, abstentions neutral."""
    if v is None or v.abstain:
        return neutral
    return v.score if item.polarity == "positive" else 1.0 - v.score


def _anchor_hits(anchor: Optional[dict], card: dict) -> bool:
    """The anchor names the card or overlaps it (time span or box)."""
    if not anchor:
        return False
    if anchor.get("card_id") == card["card_id"]:
        return True
    ca = card["anchor"]
    if all(isinstance(anchor.get(k), (int, float)) for k in ("start", "end")) and "start" in ca:
        return min(anchor["end"], ca["end"]) > max(anchor["start"], ca["start"])
    box = anchor.get("bbox_norm")
    if isinstance(box, (list, tuple)) and len(box) == 4 and "bbox_norm" in ca:
        return _iou(box, ca["bbox_norm"]) > 0
    return False


def anchor_grounded(anchor, cards, allow_free: bool = True) -> bool:
    """An anchor naming / overlapping an evidence card or, when the judge also sees
    the full media (allow_free), any well-formed time span or normalized box."""
    if not isinstance(anchor, dict) or not anchor:
        return False
    if any(_anchor_hits(anchor, c) for c in cards):
        return True
    if not allow_free:
        return False
    s, e, box = anchor.get("start"), anchor.get("end"), anchor.get("bbox_norm")
    span = isinstance(s, (int, float)) and isinstance(e, (int, float)) and 0 <= s < e
    boxed = (isinstance(box, (list, tuple)) and len(box) == 4 and all(isinstance(v, (int, float)) for v in box)
             and 0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1)
    return span or boxed


def leaks_answer(text: str, gt: Optional[dict]) -> bool:
    """The criterion restates the reference final answer (its option letter, or the
    answer text itself) instead of describing evidence or reasoning."""
    if not gt:
        return False
    letter = str(gt.get("letter") or "").strip()
    if len(letter) == 1 and re.search(_SELECT + r"\W{0,12}\(?" + re.escape(letter) + r"\)?(?!\w)", text):
        return True
    answer = str(gt.get("text") or "").strip()
    return bool(answer) and _jaccard(text, answer) >= 0.8


def cards_for(item: RubricItem, cards: List[dict], k: int = 3) -> List[dict]:
    """Criterion-relevant cards (design: max_cards_per_criterion): those its anchor
    names or overlaps first, then the most confident ones."""
    return sorted(cards, key=lambda c: (not _anchor_hits(item.evidence_anchor, c),
                                        -(c.get("score", {}).get("confidence") or 0.0)))[:k]


def _card_source(c: dict) -> str:
    """"policy": the answering model's own attention; "reference": an offline card."""
    return "policy" if c.get("source") == "policy" else "reference"


def _anchor_text(modality: str, a: dict) -> str:
    parts = []
    if isinstance(a.get("start"), (int, float)) and isinstance(a.get("end"), (int, float)):
        parts.append(f"{a['start']:.2f}-{a['end']:.2f}s")
    if a.get("bbox_norm"):
        x0, y0, x1, y1 = a["bbox_norm"]
        parts.append(f"region x={x0:.2f}-{x1:.2f}, y={y0:.2f}-{y1:.2f} (fraction of width / height)")
    return f"{modality} " + ", ".join(parts)


def _card_text(c: dict) -> str:
    """Label preceding a card's media: id, span / region and whose attention chose it."""
    desc = c.get("content", {}).get("description") or _anchor_text(c["modality"], c.get("anchor", {}))
    who = "attended by the answering model" if _card_source(c) == "policy" else "reference model"
    return f"[{c['card_id']}] {c['modality']} evidence ({who}): {desc}"


def _card_json(c: dict) -> dict:
    """Card metadata for teacher prompts; the media itself is attached as content parts."""
    return {"card_id": c["card_id"], "modality": c["modality"], "anchor": c["anchor"],
            "source": _card_source(c),
            "description": c.get("content", {}).get("description", ""),
            "confidence": c.get("score", {}).get("confidence")}


@functools.lru_cache(maxsize=512)
def _cut_parts(path: str, modality: str, anchor_key: str) -> Tuple[Dict[str, Any], ...]:
    """One card's span / region cut from the media in memory (policy cards have no
    saved files): an audio clip, an image crop or frames of a video segment."""
    a = json.loads(anchor_key)
    if modality == "audio":
        import librosa
        import soundfile as sf

        start = float(a.get("start", 0.0))
        wav, sr = librosa.load(path, sr=16000, offset=start, duration=max(float(a.get("end", start)) - start, 0.05))
        buf = io.BytesIO()
        sf.write(buf, wav, sr, format="WAV", subtype="PCM_16")
        return ({"type": "input_audio",
                 "input_audio": {"data": base64.b64encode(buf.getvalue()).decode(), "format": "wav"}},)
    if modality == "image":
        from PIL import Image

        img = Image.open(path).convert("RGB")
        W, H = img.size
        x0, y0, x1, y1 = a["bbox_norm"]
        crop = img.crop((int(x0 * W), int(y0 * H), max(int(x1 * W), int(x0 * W) + 1), max(int(y1 * H), int(y0 * H) + 1)))
        crop.thumbnail((768, 768))
        buf = io.BytesIO()
        crop.save(buf, format="JPEG", quality=90)
        return ({"type": "image_url",
                 "image_url": {"url": f"data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode()}"}},)
    if modality == "video":
        import cv2

        cap, parts = cv2.VideoCapture(path), []
        start, end = float(a.get("start", 0.0)), float(a.get("end", 0.0))
        for j in range(3):
            t = start + (end - start) * (j + 0.5) / 3
            cap.set(cv2.CAP_PROP_POS_MSEC, 1000.0 * t)
            ok, frame = cap.read()
            if not ok:
                continue
            scale = 768 / max(frame.shape[:2])
            if scale < 1:
                frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            ok, jpg = cv2.imencode(".jpg", frame)
            if ok:
                parts += [{"type": "text", "text": f"[frame at {t:.1f}s]"},
                          {"type": "image_url",
                           "image_url": {"url": f"data:image/jpeg;base64,{base64.b64encode(jpg.tobytes()).decode()}"}}]
        cap.release()
        return tuple(parts)
    return ()


_CUT_WARNED: set = set()


def evidence_parts(cards: List[dict], media_path: str, kind: str, full_media: bool) -> list:
    """Content parts: the full input as M0 (when requested), then each card's crop /
    frames / audio clip (saved files, else cut from the media), each preceded by its label."""
    parts = []
    has_media = bool(media_path) and Path(media_path).exists()
    if full_media and has_media:
        parts += [{"type": "text", "text": "[M0] full input"}, *_rr._media_parts(media_path, kind)]
    for c in cards:
        ct = c.get("content", {})
        files = [(ct["crop_path"], "image")] if ct.get("crop_path") else []
        files += [(p, "image") for p in ct.get("frame_paths", [])]
        files += [(ct["clip_path"], "audio")] if ct.get("clip_path") else []
        parts.append({"type": "text", "text": _card_text(c)})
        if files:
            for p, k in files:
                if Path(p).exists():
                    parts += list(_rr._media_parts(p, k))
        elif has_media:
            try:
                parts += list(_cut_parts(media_path, c["modality"], json.dumps(c.get("anchor", {}), sort_keys=True)))
            except Exception as e:  # the label still carries the span / region
                if c["modality"] not in _CUT_WARNED:
                    _CUT_WARNED.add(c["modality"])
                    print(f"[teacher_rubric] cannot cut {c['modality']} card media ({type(e).__name__}: {e}); "
                          f"the judge gets the span only", flush=True)
    return parts


# --- TeacherJudge (design §9) -----------------------------------------------------------

_VERDICT_KEYS = ("verdict", "score", "evidence_ids", "answer_span", "reason")


def parse_verdict(raw, criterion_id: str, answer: str, evidence_ids: set, model: str) -> CriterionVerdict:
    """Validate a judge reply against the CriterionVerdict schema (design §9.3)."""
    if not isinstance(raw, dict) or any(k not in raw for k in _VERDICT_KEYS):
        raise ValueError("verdict JSON misses required keys")
    verdict, score = int(raw["verdict"]), float(raw["score"])
    if verdict not in (0, 1) or not 0.0 <= score <= 1.0 or not isinstance(raw["evidence_ids"], list):
        raise ValueError("verdict JSON out of schema")
    if (score >= 0.5) != bool(verdict):  # inconsistent pair: the binary verdict wins
        score = float(verdict)
    span, reason = str(raw["answer_span"]), str(raw["reason"])
    return CriterionVerdict(
        criterion_id, verdict, score, [e for e in raw["evidence_ids"] if e in evidence_ids],
        span if span in answer else "", reason, model, raw,
        abstain=reason.strip().lower().startswith("insufficient_evidence"),
    )


class TeacherJudge:
    """Judges ONE criterion on ONE answer: strict JSON, temperature 0, retried, cached."""

    def __init__(self, model: str, reasoning_effort: Optional[str] = None, evidence_mode: str = "cards+full",
                 max_retries: int = 2, max_cards: int = 3):
        self.model, self.reasoning_effort = model, reasoning_effort
        self.full_media = evidence_mode != "cards"
        self.max_retries, self.max_cards = max_retries, max_cards
        self.cache: Dict[str, CriterionVerdict] = {}

    def judge(self, item: RubricItem, cards: List[dict], answer: str, media_path: str = "",
              kind: str = "audio", sample_id: str = "", question: str = "") -> CriterionVerdict:
        cards = cards_for(item, cards, self.max_cards)
        key = hashlib.sha1(json.dumps(  # policy cards differ per rollout: key on their spans, not just ids
            [sample_id, question, item.id, item.criterion, item.pass_condition, item.polarity,
             item.evidence_requirement, item.evidence_anchor,
             [(c["card_id"], c.get("anchor"), _card_source(c)) for c in cards], answer, self.full_media],
            sort_keys=True, default=str).encode()).hexdigest()
        if key in self.cache:
            return self.cache[key]
        ids = {c["card_id"] for c in cards} | ({"M0"} if self.full_media else set())
        payload = {"question": question, "criterion": item.criterion, "pass_condition": item.pass_condition,
                   "evidence_requirement": item.evidence_requirement, "polarity": item.polarity,
                   "evidence_cards": [_card_json(c) for c in cards], "answer": answer}
        try:
            content = evidence_parts(cards, media_path, kind, self.full_media) + [
                {"type": "text", "text": json.dumps(payload, ensure_ascii=False)}]
            v = _chat_json(self.model, JUDGE_SYSTEM_PROMPT, content, self.reasoning_effort, self.max_retries,
                           lambda raw: parse_verdict(raw, item.id, answer, ids, self.model))
        except Exception as e:  # never fabricate a verdict: abstain (scored neutral)
            return CriterionVerdict(item.id, 0, 0.0, [], "", f"judge_failed: {str(e)[:160]}", self.model, {},
                                    abstain=True)
        if len(self.cache) > 50000:
            self.cache.clear()
        self.cache[key] = v
        return v


def judge_all(judge: TeacherJudge, items: List[RubricItem], rollouts: List[dict], cards: List[dict],
              media_path: str, kind: str, sample_id: str, workers: int = 8,
              question: str = "") -> Dict[str, List[CriterionVerdict]]:
    """Verdicts of every (criterion, rollout) pair, one teacher call each, in parallel.
    A rollout's own "cards" (policy evidence) replace the shared offline cards."""
    out: Dict[str, List[Any]] = {x.id: [None] * len(rollouts) for x in items}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = {ex.submit(judge.judge, x, r.get("cards", cards), r["answer"], media_path, kind, sample_id,
                          question): (x.id, j)
                for x in items for j, r in enumerate(rollouts)}
        for fut, (cid, j) in futs.items():
            out[cid][j] = fut.result()
    return out


# --- TeacherEditor (design §11) -------------------------------------------------------------

class TeacherEditor:
    """Proposes structured edits to one sample's checklist; never scores answers."""

    def __init__(self, model: str, reasoning_effort: Optional[str] = None, max_ops: int = 3, max_retries: int = 2):
        self.model, self.reasoning_effort = model, reasoning_effort
        self.max_ops, self.max_retries = max_ops, max_retries

    def propose(self, context: dict, media_parts: list) -> Tuple[dict, List[EditOperation]]:
        def parse(raw):
            if not isinstance(raw, dict) or not isinstance(raw.get("operations"), list):
                raise ValueError("editor JSON needs an operations list")
            ops = [EditOperation(o["op"], o.get("criterion_id"), o.get("new_criterion"), o.get("evidence_anchor"),
                                 str(o.get("reason", "")), list(o.get("supporting_rollouts") or []))
                   for o in raw["operations"] if isinstance(o, dict) and o.get("op") in OPS]
            return raw.get("diagnosis") or {}, ops[: self.max_ops]

        content = [*media_parts, {"type": "text", "text": json.dumps(context, ensure_ascii=False, default=str)}]
        system = EDITOR_SYSTEM_PROMPT.replace("{max_ops}", str(self.max_ops))
        return _chat_json(self.model, system, content, self.reasoning_effort, self.max_retries, parse)


class HoldoutJudge:
    """Rubric-free holdout grader for reward-hacking monitoring: it sees the media,
    question, reference and answer, but no rubric and no evidence cards. Its score is
    logged next to R_rub and never used as a reward."""

    def __init__(self, model: str, reasoning_effort: Optional[str] = None, max_retries: int = 2):
        self.model, self.reasoning_effort, self.max_retries = model, reasoning_effort, max_retries

    def score(self, question: str, answer: str, reference: str, media_path: str = "",
              kind: str = "audio") -> Optional[float]:
        def parse(raw):
            s = float(raw["score"])
            if not 0.0 <= s <= 10.0:
                raise ValueError("holdout score out of range")
            return s / 10.0

        try:
            media = list(_rr._media_parts(media_path, kind)) if media_path and Path(media_path).exists() else []
            payload = {"question": question, "reference_answer": reference, "answer": answer}
            return _chat_json(self.model, HOLDOUT_SYSTEM_PROMPT,
                              media + [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
                              self.reasoning_effort, self.max_retries, parse)
        except Exception:
            return None


# --- RubricValidator (design §12) -----------------------------------------------------------

def criterion_stats(items: List[RubricItem], verdicts: Dict[str, list], neutral: float = 0.5) -> dict:
    """pass rate / variance / abstention rate / cited evidence of each criterion on the group."""
    out = {}
    for x in items:
        vs = verdicts.get(x.id, [])
        dec = [_adjusted(x, v, neutral) for v in vs if v is not None and not v.abstain]
        out[x.id] = {"pass_rate": round(statistics.mean(dec), 3) if dec else None,
                     "variance": round(_pvar(dec), 4),
                     "abstain_rate": round(1 - len(dec) / len(vs), 3) if vs else 1.0,
                     "cited_evidence": sorted({e for v in vs if v is not None for e in v.evidence_ids})}
    return out


def covered_cards(items: List[RubricItem], verdicts: Dict[str, list], cards: List[dict]) -> set:
    """Card ids anchored by some criterion or cited in its verdicts."""
    ids = {c["card_id"] for c in cards}
    cov = {c["card_id"] for c in cards for x in items if _anchor_hits(x.evidence_anchor, c)}
    cov |= {e for x in items for v in verdicts.get(x.id, []) if v is not None for e in v.evidence_ids}
    return cov & ids


class RubricValidator:
    """Deterministic checks of single edits plus group-level acceptance metrics."""

    DEFAULTS = {"require_evidence_anchor": True, "reject_leakage": True, "max_words": 60,
                "dup_jaccard": 0.6, "min_items": 2}

    def __init__(self, cfg: Optional[dict] = None):
        self.cfg = {**self.DEFAULTS, **(cfg or {})}

    def check(self, op: EditOperation, current: List[RubricItem], cards: List[dict], gt: Optional[dict] = None,
              stats: Optional[dict] = None, allow_free_anchor: bool = True) -> Optional[str]:
        """Rejection reason for one operation, or None when it is acceptable."""
        by_id = {x.id: x for x in current}
        nc = op.new_criterion if isinstance(op.new_criterion, dict) else {}
        if not op.reason.strip() or not op.supporting_rollouts:
            return "unsupported"                               # design rule 6
        if op.op != "ADD" and op.criterion_id not in by_id:
            return "unknown_criterion"
        if op.op == "REWEIGHT":
            w = nc.get("weight")
            return None if isinstance(w, (int, float)) and w >= 0 else "bad_weight"
        if op.op == "DELETE":
            s = (stats or {}).get(op.criterion_id, {})
            if s.get("pass_rate") == 1.0 and s.get("abstain_rate", 0.0) < 0.5:
                return "saturated_kept"                        # constant in GRPO; deleting hides regressions
            return None if len(current) > self.cfg["min_items"] else "too_few_items"
        merge_ids = nc.get("merge_ids") or []
        if op.op == "MERGE" and (not merge_ids or not set(merge_ids) <= set(by_id)):
            return "bad_merge_ids"
        if op.op == "SPLIT":
            news = nc.get("items")
            if not isinstance(news, list) or len(news) < 2:
                return "bad_split"
            news = [{"modality": by_id[op.criterion_id].modality, **c} if isinstance(c, dict) else c for c in news]
        elif op.op in ("EDIT", "MERGE"):
            news = [{**asdict(by_id[op.criterion_id]), **nc}]
        else:
            news = [nc]
        others = [x for x in current if x.id != op.criterion_id and x.id not in merge_ids]
        for c in news:
            why = self._check_criterion(c, op.evidence_anchor, others, cards, gt, allow_free_anchor)
            if why:
                return why
        return None

    def _check_criterion(self, c, anchor, others, cards, gt, allow_free) -> Optional[str]:
        if not isinstance(c, dict) or not str(c.get("criterion", "")).strip():
            return "empty_criterion"
        text = str(c["criterion"])
        if c.get("polarity", "positive") not in ("positive", "negative"):
            return "bad_polarity"
        w = c.get("weight", 1.0)
        if not isinstance(w, (int, float)) or w < 0:
            return "bad_weight"
        if len(text.split()) > self.cfg["max_words"] or len(_SENTENCE_SPLIT.split(text.strip())) > 1:
            return "not_atomic"
        if len(str(c.get("pass_condition", "")).split()) < 3:
            return "not_decidable"
        if self.cfg["require_evidence_anchor"] and not anchor_grounded(
                anchor or c.get("evidence_anchor"), cards, allow_free):
            return "ungrounded"
        if any(_jaccard(text, o.criterion) >= self.cfg["dup_jaccard"] for o in others):
            return "duplicate"
        if self.cfg["reject_leakage"] and leaks_answer(text, gt):
            return "answer_leakage"
        return None

    @staticmethod
    def metrics(items: List[RubricItem], verdicts: Dict[str, list], cards: List[dict], neutral: float = 0.5) -> dict:
        """Group-level quality of a checklist.

        discrimination: weight-averaged variance of each criterion's score over the
        rollouts (the variance of the normalized total would fall with every added
        uncorrelated criterion); redundancy: share of criterion pairs with identical
        or complementary non-constant score vectors; coverage: share of evidence cards
        anchored or cited by some criterion.
        """
        vecs = {x.id: [_adjusted(x, v, neutral) for v in verdicts.get(x.id, [])] for x in items}
        wsum = sum(max(0.0, x.weight) for x in items) or 1.0
        disc = sum(max(0.0, x.weight) / wsum * _pvar(vecs[x.id]) for x in items)
        live = [v for v in vecs.values() if _pvar(v) > 0]
        pairs = [(a, b) for i, a in enumerate(live) for b in live[i + 1:]]
        red = sum(1 for a, b in pairs if a == b or all(abs(p + q - 1) < 1e-9 for p, q in zip(a, b)))
        cov = len(covered_cards(items, verdicts, cards)) / len(cards) if cards else 1.0
        return {"coverage": round(cov, 4), "discrimination": round(disc, 5),
                "redundancy": round(red / len(pairs), 4) if pairs else 0.0}

    @staticmethod
    def accept(old: dict, new: dict, eps: float = 1e-6) -> bool:
        return (new["coverage"] >= old["coverage"] - eps
                and new["discrimination"] >= old["discrimination"] - eps
                and new["redundancy"] <= old["redundancy"] + eps)


# --- RubricMemory (design §10, keyed by sample) ---------------------------------------------

class RubricMemory:
    """Per-sample versioned checklists.

    Every update appends a full snapshot {sample_id, version, items, ops} to this
    rank's JSONL log; nothing is overwritten. refresh() merges all ranks' logs
    incrementally. store_dir=None keeps the memory in-process only.
    """

    def __init__(self, store_dir: Optional[str] = None, rank: int = 0):
        self.dir = Path(store_dir) if store_dir else None
        self.path = self.dir / f"rubric_memory.rank{rank}.jsonl" if self.dir else None
        self._versions: Dict[str, Dict[int, dict]] = {}
        self._offsets: Dict[str, Any] = {}
        self._lock = threading.Lock()
        if self.dir:
            self.dir.mkdir(parents=True, exist_ok=True)
            self.refresh()

    def refresh(self) -> None:
        if not self.dir:
            return
        for p in sorted(self.dir.glob("rubric_memory.rank*.jsonl")):
            with open(p, encoding="utf-8") as f:
                f.seek(self._offsets.get(str(p), 0))
                while True:
                    pos = f.tell()
                    line = f.readline()
                    if not line.endswith("\n"):  # EOF, or a line another rank is still writing
                        f.seek(pos)
                        break
                    try:
                        self._ingest(json.loads(line))
                    except (ValueError, KeyError):
                        continue
                self._offsets[str(p)] = f.tell()

    def _ingest(self, rec: dict) -> None:
        self._versions.setdefault(str(rec["sample_id"]), {}).setdefault(int(rec["version"]), rec)

    def version(self, sample_id: str) -> int:
        return max(self._versions.get(sample_id, {0: None}))

    def get(self, sample_id: str) -> Tuple[int, Optional[List[RubricItem]]]:
        v = self.version(sample_id)
        if not v:
            return 0, None
        return v, [RubricItem(**x) for x in self._versions[sample_id][v]["items"]]

    def get_active(self, sample_id: str) -> List[RubricItem]:
        return [x for x in self.get(sample_id)[1] or [] if x.status == "active"]

    def history(self, sample_id: str) -> List[dict]:
        return [{"version": v, "ops": r.get("ops", [])} for v, r in sorted(self._versions.get(sample_id, {}).items())]

    def snapshot(self, sample_id: str) -> Optional[dict]:
        v = self.version(sample_id)
        return self._versions[sample_id][v] if v else None

    def apply_update(self, sample_id: str, items: List[RubricItem], ops: List[EditOperation]) -> int:
        with self._lock:
            rec = {"sample_id": sample_id, "version": self.version(sample_id) + 1, "items": [asdict(x) for x in items],
                   "ops": [asdict(o) for o in ops], "time": round(time.time(), 3)}
            if self.path:
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self._ingest(rec)
            return rec["version"]

    def rollback(self, sample_id: str, version: int) -> int:
        """Re-commit an older version as the newest one (old versions are never overwritten)."""
        old = self._versions[sample_id][version]
        return self.apply_update(sample_id, [RubricItem(**x) for x in old["items"]],
                                 [EditOperation("ROLLBACK", reason=f"rollback to v{version}")])

    def export(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            for sid in sorted(self._versions):
                f.write(json.dumps(self.snapshot(sid), ensure_ascii=False) + "\n")


# --- checklist operations, reward, update (design §13, §15) ----------------------------------

def static_items(rec: dict, modality: str = "") -> List[RubricItem]:
    """Version-0 checklist from the precomputed static rubrics (rubric_reward store)."""
    return [RubricItem(id=f"S{i}", criterion=c["criterion"], modality=modality or "cross_modal",
                       evidence_requirement=c.get("category", ""), pass_condition=c["criterion"],
                       weight=float(c["weight"]))
            for i, c in enumerate(rec["rubrics"], 1)]


# Fixed criteria that read the policy's own evidence cards. They are judged only when
# the rollouts carry policy cards and are not part of the editable checklist.
GROUNDING_CRITERIA = (
    ("G1", "The segments the answering model attended to (its evidence cards) contain the evidence in the input "
           "that decides the question.",
     "verdict 1 if at least one attended card covers the decisive content for the question, checked against M0; "
     "verdict 0 if the cards miss it or cover only irrelevant content"),
    ("G2", "The perceptual claims the answer relies on can be heard or seen in the segments the model attended to.",
     "verdict 1 if the key perceptual claims behind the answer are present in the attended cards and none is "
     "contradicted by them; verdict 0 if the answer relies on content absent from or contradicted by them"),
)


def grounding_items(weight: float) -> List[RubricItem]:
    """The fixed grounding criteria, each with `weight` (none when weight <= 0)."""
    if weight <= 0:
        return []
    return [RubricItem(id=cid, criterion=text, modality="cross_modal", evidence_requirement="policy evidence cards",
                       pass_condition=cond, weight=float(weight)) for cid, text, cond in GROUNDING_CRITERIA]


def apply_operations(items: List[RubricItem], ops: List[Tuple[int, EditOperation]],
                     version: int) -> Tuple[List[RubricItem], Dict[str, int]]:
    """Apply (op index, EditOperation) pairs; returns (all items, {ADD-created id: op index}).

    New ids depend only on the version and op index, so dropping an operation never
    renames the criteria created by the others."""
    out = {x.id: replace(x, evidence_anchor=dict(x.evidence_anchor)) for x in items}
    weights = [x.weight for x in items if x.status == "active"]
    default_w = statistics.mean(weights) if weights else 1.0
    origin: Dict[str, int] = {}

    def make(c, cid, anchor, weight):
        return RubricItem(id=cid, version=version, weight=float(c.get("weight", weight)),
                          evidence_anchor=dict(anchor or c.get("evidence_anchor") or {}),
                          **{k: str(c[k]) for k in _ITEM_FIELDS if c.get(k)})

    for k, op in ops:
        c = op.new_criterion or {}
        if op.op == "ADD":
            cid = c["id"] if c.get("id") and c["id"] not in out else f"C{version}_{k}"
            out[cid] = make(c, cid, op.evidence_anchor, default_w)
            origin[cid] = k
        elif op.op == "SPLIT":
            old = out[op.criterion_id]
            old.status = "deleted"
            for j, piece in enumerate(c["items"]):
                cid = f"C{version}_{k}_{j}"
                out[cid] = make({"modality": old.modality, "polarity": old.polarity, **piece}, cid,
                                piece.get("evidence_anchor") or op.evidence_anchor, old.weight / len(c["items"]))
        elif op.op in ("EDIT", "MERGE"):
            for mid in (c.get("merge_ids") or []) if op.op == "MERGE" else []:
                if mid != op.criterion_id:
                    out[mid].status = "merged"
            x = out[op.criterion_id]
            for f_ in _ITEM_FIELDS:
                if c.get(f_):
                    setattr(x, f_, str(c[f_]))
            if "weight" in c:
                x.weight = float(c["weight"])
            if op.evidence_anchor:
                x.evidence_anchor = dict(op.evidence_anchor)
            x.version = version
        elif op.op == "DELETE":
            out[op.criterion_id].status = "deleted"
        elif op.op == "REWEIGHT":
            out[op.criterion_id].weight = float(c["weight"])
    return list(out.values()), origin


def compute_rubric_reward(items: List[RubricItem], verdicts: Dict[str, Optional[CriterionVerdict]],
                          neutral: float = 0.5) -> float:
    """R_rub = Σ w_k s_k / Σ w_k over active criteria (design §13)."""
    active = [x for x in items if x.status == "active"]
    total = sum(max(0.0, x.weight) for x in active)
    if total <= 0:
        return neutral
    return sum(max(0.0, x.weight) / total * _adjusted(x, verdicts.get(x.id), neutral) for x in active)


def compute_total_reward(r_out: float, r_rub: float, r_len: float, gamma: float = 0.5, delta: float = 0.15) -> float:
    return r_out + gamma * r_rub + delta * r_len


def rubric_dropout(items: List[RubricItem], p: float, rng: random.Random) -> List[RubricItem]:
    """Rubric dropout: hide round(p * n) of the criteria (at least one is kept), so
    the policy cannot keep optimizing a fixed checklist. The caller draws one subset
    per prompt and step and shares it across that prompt's rollouts."""
    n_drop = min(len(items) - 1, int(p * len(items) + 0.5)) if p > 0 else 0
    if n_drop <= 0:
        return list(items)
    hidden = set(rng.sample(range(len(items)), n_drop))
    return [x for i, x in enumerate(items) if i not in hidden]


def _ground_truth(kw: dict) -> dict:
    letter = str(kw.get("answer") or "").strip()
    if len(letter) != 1:
        m = _LETTER_RE.search(str(kw.get("solution") or ""))
        letter = m.group(1) if m else ""
    return {"letter": letter.upper(), "text": str(kw.get("answer_full") or "")}


def _final_letter(text: str) -> str:
    m = _LETTER_RE.search(text or "")
    return m.group(1).upper() if m else ""


def update_rubric(sid: str, question: str, items_all: List[RubricItem], verdicts: Dict[str, list],
                  rollouts: List[dict], cards: List[dict], media_path: str, kind: str, gt: dict,
                  judge: TeacherJudge, editor: TeacherEditor, validator: RubricValidator, memory: RubricMemory,
                  workers: int = 8, neutral: float = 0.5):
    """One editor round on a rollout group (design §15).

    Returns (items_all, verdicts covering the active checklist, log fields)."""
    active = [x for x in items_all if x.status == "active"]
    stats = criterion_stats(active, verdicts, neutral)
    covered = covered_cards(active, verdicts, cards)
    letters = [_final_letter(r["answer"]) for r in rollouts]
    context = {
        "sample": {"sample_id": sid, "question": question},
        "current_rubric": [asdict(x) for x in active],
        "rollouts": [{"id": r["id"], "response": r["answer"][-1500:], "final_answer": a,
                      "correct": (a == gt["letter"]) if gt.get("letter") and a else None,
                      **({"attended": [_card_json(c) for c in r["cards"]]} if "cards" in r else {})}
                     for r, a in zip(rollouts, letters)],
        "criterion_verdicts": {x.id: [{"rollout": rollouts[j]["id"], "verdict": v.verdict, "abstain": v.abstain,
                                       "reason": v.reason[:160]} for j, v in enumerate(verdicts.get(x.id, [])) if v]
                               for x in active},
        "criterion_stats": [{"criterion_id": cid, **s} for cid, s in stats.items()],
        "uncovered_evidence": [_card_json(c) for c in cards if c["card_id"] not in covered],
        "failure_cases": [r["id"] for r, a in zip(rollouts, letters) if gt.get("letter") and a != gt["letter"]],
        "human_feedback": [],
        "edit_history": memory.history(sid)[-5:],
        "max_ops": editor.max_ops,
    }
    log: Dict[str, Any] = {"accepted_edit_ops": [], "rejected_edit_ops": []}
    try:
        log["diagnosis"], ops = editor.propose(context, evidence_parts(cards, media_path, kind, judge.full_media))
    except RuntimeError as e:
        log["editor_error"] = str(e)[:200]
        return items_all, verdicts, log

    version = memory.version(sid) + 1
    ok = []
    for k, op in enumerate(ops):
        why = validator.check(op, active, cards, gt, stats, allow_free_anchor=judge.full_media or not cards)
        if why:
            log["rejected_edit_ops"].append({**asdict(op), "rejected": why})
        else:
            ok.append((k, op))
    if not ok:
        return items_all, verdicts, log

    # Probe new / changed criteria on the group; these verdicts also score this step.
    cand, origin = apply_operations(items_all, ok, version)
    changed = [x for x in cand if x.status == "active" and x.version == version]
    probe = judge_all(judge, changed, rollouts, cards, media_path, kind, sid, workers, question)
    dead = {origin[x.id] for x in changed if x.id in origin and _pvar([_adjusted(x, v, neutral) for v in probe[x.id]]) <= 0}
    if dead:  # design §12: an added criterion that does not separate the rollouts is dropped
        log["rejected_edit_ops"] += [{**asdict(op), "rejected": "zero_variance"} for k, op in ok if k in dead]
        ok = [(k, op) for k, op in ok if k not in dead]
        if not ok:
            return items_all, verdicts, log
        cand, _ = apply_operations(items_all, ok, version)

    new_active = [x for x in cand if x.status == "active"]
    merged = {**verdicts, **probe}
    old_m = validator.metrics(active, verdicts, cards, neutral)
    new_m = validator.metrics(new_active, merged, cards, neutral)
    log["validation_metrics"] = {"old": old_m, "new": new_m}
    if not validator.accept(old_m, new_m):
        log["rejected_edit_ops"] += [{**asdict(op), "rejected": "rubric_metrics"} for _, op in ok]
        return items_all, verdicts, log
    memory.apply_update(sid, cand, [op for _, op in ok])
    log["accepted_edit_ops"] = [asdict(op) for _, op in ok]
    return cand, merged, log


def evaluate_sample(sample: dict, answers: List[str], items: List[RubricItem], cards: List[dict],
                    judge: TeacherJudge, neutral: float = 0.5, workers: int = 8) -> dict:
    """Rubric rewards and verdicts of candidate answers for one sample (design §14:
    evaluation / best-candidate selection, no training involved)."""
    media_path, kind = _rr._media_of(sample)
    rollouts = [{"id": f"r{j + 1}", "answer": a} for j, a in enumerate(answers)]
    verdicts = judge_all(judge, items, rollouts, cards, media_path, kind, str(sample.get("problem_id", "")), workers,
                         str(sample.get("problem", "")))
    scores = [compute_rubric_reward(items, {cid: vs[j] for cid, vs in verdicts.items()}, neutral)
              for j in range(len(rollouts))]
    return {"rubric_rewards": scores, "verdicts": verdicts, "evidence_cards": [c["card_id"] for c in cards]}


# --- GRPO reward function -------------------------------------------------------------

_EVIDENCE: Dict[str, Dict[str, dict]] = {}
_COMPONENTS: Dict[tuple, tuple] = {}
_STEP = 0
_STEP_LOCK = threading.Lock()
_LOG_LOCK = threading.Lock()
_LOG_FPS: Dict[str, Any] = {}


def load_evidence(path: Optional[str]) -> Dict[str, dict]:
    """Evidence-card JSONL (scripts/build_evidence_cards.py) keyed by sample id.

    Card provenance (token indices, often hundreds per video segment) stays on disk
    for tracing; the reward never reads it, so it is dropped from memory."""
    if not path:
        return {}
    if path not in _EVIDENCE:
        store = {}
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    for c in r.get("cards", []):
                        c.pop("provenance", None)
                    store[str(r["id"])] = r
                except (ValueError, KeyError):
                    continue
        _EVIDENCE[path] = store
        print(f"[teacher_rubric] loaded evidence cards for {len(store)} samples from {path}", flush=True)
    return _EVIDENCE[path]


def _components(model, reasoning, mode, max_ops, store_dir):
    key = (model, reasoning, mode, max_ops, store_dir)
    if key not in _COMPONENTS:
        rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))
        _COMPONENTS[key] = (TeacherJudge(model, reasoning, mode), TeacherEditor(model, reasoning, max_ops),
                            RubricValidator(), RubricMemory(store_dir, rank))
    return _COMPONENTS[key]


def _log(output_dir: Optional[str], record: dict) -> None:
    if not output_dir:
        return
    try:
        with _LOG_LOCK:
            fp = _LOG_FPS.get(output_dir)
            if fp is None:
                Path(output_dir).mkdir(parents=True, exist_ok=True)
                fp = _LOG_FPS[output_dir] = open(Path(output_dir) / "teacher_rubric_log.jsonl", "a",
                                                 buffering=1, encoding="utf-8")
            fp.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    except Exception:
        pass


def _effort(model: str, explicit: Optional[str]) -> Optional[str]:
    """reasoning_effort: the explicit value, else "low" for gemini-3 models."""
    return explicit if explicit is not None or "gemini-3" not in model else "low"


def _pearson(xs, ys) -> Optional[float]:
    pairs = [(x, y) for x, y in zip(xs, ys) if y is not None]
    try:
        return round(statistics.correlation(*zip(*pairs)), 4) if len(pairs) >= 3 else None
    except statistics.StatisticsError:  # constant scores
        return None


def holdout_monitor(holdout: HoldoutJudge, kw: dict, rollouts: List[dict], rubric_scores: List[float],
                    media_path: str, kind: str, workers: int = 8) -> dict:
    """Rubric-free holdout scores of one rollout group (monitoring only). A rising
    rubric reward with a flat or falling holdout score signals rubric hacking."""
    gt = _ground_truth(kw)
    reference = " ".join(x for x in (gt["letter"], gt["text"]) if x)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        hs = list(ex.map(lambda r: holdout.score(kw.get("problem", ""), r["answer"], reference, media_path, kind),
                         rollouts))
    out = {"holdout_model": holdout.model, "holdout_scores": [None if h is None else round(h, 4) for h in hs],
           "rubric_holdout_corr": _pearson(rubric_scores, hs)}
    valid = [h for h in hs if h is not None]
    if valid:
        print(f"[teacher_rubric] holdout {holdout.model}: rubric={statistics.mean(rubric_scores):.3f} "
              f"holdout={statistics.mean(valid):.3f} corr={out['rubric_holdout_corr']}", flush=True)
    return out


def teacher_rubric_reward(
    completions: List[List[Dict[str, str]]],
    kwargs_list: List[Dict[str, Any]],
    ref_generate=None,
    log_dir=None,
    reward_weight: float = 1.0,
    rubric_path: Optional[str] = None,
    evidence_path: Optional[str] = None,
    rubric_judge_model: str = "gemini-2.5-flash",
    rubric_workers: int = 8,
    rubric_neutral: float = 0.5,
    rubric_judge_reasoning: Optional[str] = None,
    teacher_update_interval: int = 100,
    teacher_max_ops: int = 3,
    teacher_evidence_mode: str = "cards+full",
    teacher_rubric_dropout: float = 0.0,
    teacher_holdout_model: Optional[str] = None,
    teacher_holdout_interval: int = 10,
    teacher_grounding_weight: float = 0.2,
    output_dir: Optional[str] = None,
    **_,
) -> List[float]:
    """reward_weight · R_rub per rollout (reward registry name "teacher_rubric").

    A rollout's kwargs may carry "policy_cards" (trainer, --policy_evidence): its own
    attention cards, judged with it in place of the offline cards, plus the fixed
    grounding criteria G1 / G2 weighted teacher_grounding_weight each."""
    global _STEP
    if rubric_path:
        _rr._load_rubrics(rubric_path)
    evidence = load_evidence(evidence_path)
    store = os.path.join(output_dir, "rubric_memory") if output_dir else None
    judge, editor, validator, memory = _components(
        rubric_judge_model, _effort(rubric_judge_model, rubric_judge_reasoning), teacher_evidence_mode,
        teacher_max_ops, store)
    with _STEP_LOCK:
        _STEP += 1
        step = _STEP
    update = teacher_update_interval > 0 and step % teacher_update_interval == 0
    if update:
        memory.refresh()
    holdout = None
    if teacher_holdout_model and teacher_holdout_interval > 0 and step % teacher_holdout_interval == 0:
        holdout = HoldoutJudge(teacher_holdout_model, _effort(teacher_holdout_model, rubric_judge_reasoning))

    groups: Dict[str, List[int]] = {}
    for i, kw in enumerate(kwargs_list):
        groups.setdefault(str(kw.get("problem_id", f"_idx{i}")), []).append(i)

    rewards = [rubric_neutral * reward_weight] * len(completions)
    for sid, idxs in groups.items():
        kw0 = kwargs_list[idxs[0]]
        rec = _rr._rubric_store.get(sid)
        version, items_all = memory.get(sid)
        if items_all is None:
            if rec is None:
                continue                                   # no checklist for this sample: neutral
            items_all = static_items(rec, kw0.get("modality", ""))
        ev = evidence.get(sid, {})
        cards = ev.get("cards", [])
        media_path, kind = _rr._media_of(kw0, rec)
        question = str(kw0.get("problem", ""))
        rollouts = []
        for j, i in enumerate(idxs):
            r = {"id": f"r{j + 1}", "answer": completions[i][0]["content"]}
            if kwargs_list[i].get("policy_cards") is not None:
                r["cards"] = kwargs_list[i]["policy_cards"]  # where this rollout itself looked
            rollouts.append(r)
        has_policy = any("cards" in r for r in rollouts)
        grounding = grounding_items(teacher_grounding_weight) if has_policy else []
        active = [x for x in items_all if x.status == "active"]
        do_update = update and len(rollouts) > 1
        rng = random.Random(f"{step}:{sid}")          # one dropout subset per prompt and step
        kept = active if do_update else rubric_dropout(active, teacher_rubric_dropout, rng)
        verdicts = judge_all(judge, kept + grounding, rollouts, cards, media_path, kind, sid, rubric_workers, question)
        log: Dict[str, Any] = {}
        if do_update:  # the editor sees every criterion; dropout then applies to the reward only
            items_all, verdicts, log = update_rubric(
                sid, question, items_all, verdicts, rollouts, cards, media_path, kind,
                _ground_truth(kw0), judge, editor, validator, memory, rubric_workers, rubric_neutral)
            version = memory.version(sid)
            active = [x for x in items_all if x.status == "active"]
            kept = rubric_dropout(active, teacher_rubric_dropout, rng)
        judged = kept + grounding
        scores = [compute_rubric_reward(judged, {x.id: verdicts[x.id][j] for x in judged if x.id in verdicts},
                                        rubric_neutral) for j in range(len(rollouts))]
        for j, i in enumerate(idxs):
            rewards[i] = scores[j] * reward_weight
        if holdout is not None:
            log.update(holdout_monitor(holdout, kw0, rollouts, scores, media_path, kind, rubric_workers))
        if has_policy:
            log["policy_cards"] = [[{"id": c["card_id"], **c.get("anchor", {}),
                                     "conf": c.get("score", {}).get("confidence")} for c in r.get("cards", [])]
                                   for r in rollouts]
        kept_ids = {x.id for x in kept}
        _log(output_dir, {
            "step": step, "sample_id": sid, "rubric_version": version, "vlm_model": ev.get("vlm_model"),
            "teacher_model": judge.model, "teacher_prompt_hash": PROMPT_HASH,
            "evidence_cards": [c["card_id"] for c in cards],
            "criterion_verdicts": {x.id: [[v.verdict, round(v.score, 3), int(v.abstain), v.evidence_ids]
                                          for v in verdicts[x.id] if v] for x in active + grounding if x.id in verdicts},
            "dropped_criteria": [x.id for x in active if x.id not in kept_ids],
            "rubric_reward": [round(s, 4) for s in scores],
            **log,
        })
    return rewards
