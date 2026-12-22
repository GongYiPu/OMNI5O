"""OMNI5O per-question evolving rubrics (Method 3B, slow-version).

Every training question owns a rubric set that starts from SEED_RUBRICS. Each time the
question is sampled, the judge proposes new rubrics from the student's current answers and
then grades those answers on the old and new rubrics. Only rubrics that separate the answers
count in the reward, and they are kept for the next time the same question comes up.

All sets live in one append-only JSONL file (one line per visit) that every rank reads and
writes under an fcntl lock, so a set survives both a change of rank and a restart.
"""
from __future__ import annotations

try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None
import json
import re
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


SEED_RUBRICS: List[Dict[str, Any]] = [
    {
        "id": "R1",
        "title": "Auditory Evidence Identification & Grounding",
        "category": "perception",
        "criterion": (
            "The candidate's <think> cites concrete foreground/background sounds, temporal order, or acoustic "
            "cues that are actually present in the original audio; finer details that the audio supports "
            "must NOT be penalized."
        ),
        "weight": 0.35,
        "origin": "seed",
    },
    {
        "id": "R2",
        "title": "Cross-Cue Verification & Anti-Prior Consistency",
        "category": "anti_prior",
        "criterion": (
            "The candidate's <think> checks acoustic evidence against competing options or interpretations "
            "rather than guessing from question/option stereotypes or inventing sounds absent from the "
            "original audio."
        ),
        "weight": 0.25,
        "origin": "seed",
    },
    {
        "id": "R3",
        "title": "Reasoning Focus on Decisive Evidence",
        "category": "focus",
        "criterion": (
            "The candidate's <think> stays focused on the event, speech content, or musical attribute in the "
            "original audio that decides the question, without drifting onto irrelevant background noise, "
            "repetition, or unsupported acoustic hallucinations."
        ),
        "weight": 0.20,
        "origin": "seed",
    },
    {
        "id": "R4",
        "title": "Reasoning Clarity, Flow & Answer Consistency",
        "category": "coherence",
        "criterion": (
            "The candidate's <think> moves in clear logical steps from the observed acoustic evidence to "
            "its conclusion, and the final <answer> strictly matches that reasoning without contradiction."
        ),
        "weight": 0.20,
        "origin": "seed",
    },
]


def _normalize_weights(rubrics: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    total = sum(max(0.0, float(r.get("weight", 0.0))) for r in rubrics)
    if total <= 0:
        w = 1.0 / max(1, len(rubrics))
        return [{**r, "weight": w} for r in rubrics]
    return [{**r, "weight": max(0.0, float(r.get("weight", 0.0))) / total} for r in rubrics]


# Carried over on every visit, so the core grounding and anti-prior checks are never lost.
ANCHOR_IDS = ("R1", "R2")
# The z readouts are reference information for the judge, never a rubric.
_READOUT_MENTION = re.compile(
    r"z_all|z_focus|z_speech|z_v|z_a|z_v_focus|z_a_focus|z_joint|audio_timeline|visual_timeline|l_mid|readout",
    re.IGNORECASE,
)


def accept_new_rubrics(
    proposals: Any,
    current: Sequence[Dict[str, Any]],
    next_id: int,
    max_new: int,
    step: int = 0,
) -> List[Dict[str, Any]]:
    """Turn the judge's proposals into rubrics, skipping malformed, repeated or readout-based ones."""
    seen = {str(r.get(k, "")).strip().lower() for r in current for k in ("title", "criterion")}
    accepted: List[Dict[str, Any]] = []
    for item in proposals if isinstance(proposals, list) else []:
        if len(accepted) >= max_new:
            break
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "").strip()
        criterion = str(item.get("criterion") or "").strip()
        if not criterion or criterion.lower() in seen or (title and title.lower() in seen):
            continue
        if _READOUT_MENTION.search(f"{title} {criterion}"):
            continue
        try:
            weight = float(item.get("weight", 0.25))
        except (TypeError, ValueError):
            weight = 0.25
        rid = f"R{next_id + len(accepted)}"
        accepted.append(
            {
                "id": rid,
                "title": title or f"Criterion {rid}",
                "category": str(item.get("category") or "adaptive").strip(),
                "criterion": criterion,
                "weight": min(weight, 0.5) if weight > 0 else 0.25,
                "origin": f"step_{step}",
            }
        )
        seen.update((title.lower(), criterion.lower()))
    return accepted


def select_discriminative(
    rubrics: Sequence[Dict[str, Any]], passes: Dict[str, List[bool]], top_k: int
) -> List[Dict[str, Any]]:
    """Rubrics that some answers pass and others fail, most even split first, at most top_k."""

    def variance(r: Dict[str, Any]) -> float:
        marks = passes.get(r["id"]) or [False]
        p = sum(marks) / len(marks)
        return p * (1.0 - p)

    varied = [r for r in rubrics if variance(r) > 0]
    return sorted(varied, key=lambda r: (-variance(r), -float(r["weight"])))[:top_k]


def process_scores(
    rubrics: Sequence[Dict[str, Any]], passes: Dict[str, List[bool]], overall: Sequence[Optional[float]]
) -> List[float]:
    """Per answer: weighted rubric pass rate, averaged with the judge's own score only if it was asked for one."""
    graded = [r for r in rubrics if r["id"] in passes]
    total = sum(float(r["weight"]) for r in graded)
    scores = []
    for i, own in enumerate(overall):
        rate = sum(float(r["weight"]) for r in graded if passes[r["id"]][i]) / total if total > 0 else None
        parts = [x for x in (rate, own) if x is not None]
        scores.append(sum(parts) / len(parts) if parts else 0.5)
    return scores


class QuestionRubricStore:
    """Rubric sets keyed by question, shared by all ranks through one append-only JSONL file."""

    STAT_KEYS = ("questions", "new_rubrics", "used_rubrics", "propose_failed", "score_failed")

    def __init__(self, path: str, top_k: int = 5, max_new: int = 3):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.top_k = max(1, int(top_k))
        self.max_new = max(0, int(max_new))
        self._lock = threading.Lock()
        self._records: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self._offset = 0
        self._stats = dict.fromkeys(self.STAT_KEYS, 0)

    def _read_new_lines(self) -> None:
        """Load what any rank appended since the last read; an unfinished last line waits."""
        if not self.path.exists():
            return
        with open(self.path, "rb") as f:
            f.seek(self._offset)
            chunk = f.read()
        chunk = chunk[: chunk.rfind(b"\n") + 1]
        self._offset += len(chunk)
        for line in chunk.splitlines():
            try:
                rec = json.loads(line)
                self._records[(rec["problem_id"], rec["question"])] = {
                    k: rec[k] for k in ("rubrics", "visit", "next_id")
                }
            except (ValueError, KeyError, TypeError):
                continue

    def _append(self, record: Dict[str, Any]) -> None:
        line = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
        with open(self.path, "ab") as f:
            if fcntl is not None:
                fcntl.flock(f, fcntl.LOCK_EX)
            try:
                f.write(line)
                f.flush()  # before the lock is released
            finally:
                if fcntl is not None:
                    fcntl.flock(f, fcntl.LOCK_UN)

    def rubrics_for(self, problem_id: str, question: str) -> Tuple[List[Dict[str, Any]], int, int]:
        """This question's (rubrics, past visits, next free rubric number); the seeds if it is new."""
        with self._lock:
            self._read_new_lines()
            rec = self._records.get((problem_id, question))
        if rec is None:
            return _normalize_weights([dict(r) for r in SEED_RUBRICS]), 0, len(SEED_RUBRICS) + 1
        return [dict(r) for r in rec["rubrics"]], int(rec["visit"]), int(rec["next_id"])

    def evolve_and_score(
        self,
        judge: Any,
        problem_id: str,
        question: str,
        audio_path: str,
        gt: str,
        completions: Sequence[str],
        correct: Optional[Sequence[bool]],
        intuition: Dict[str, Any],
        step: int = 0,
    ) -> Dict[str, Any]:
        """Evolve one question's rubrics on the student's current answers and score those answers.

        Two judge calls: the first sees the ground truth and proposes new rubrics; the second grades
        every answer on the old and new rubrics without seeing the ground truth.
        """
        current, visits, next_id = self.rubrics_for(problem_id, question)
        proposal = judge.propose_rubrics(
            audio_path, question, gt, completions, correct, intuition, current, self.max_new
        )
        new = accept_new_rubrics((proposal or {}).get("add_rubrics"), current, next_id, self.max_new, step)
        rubrics = _normalize_weights([*current, *new])

        graded = judge.grade_process_batch(audio_path, question, completions, intuition, rubrics)
        if graded is None:  # neutral scores, and the question keeps the set it had
            self._count(questions=1, propose_failed=proposal is None, score_failed=1)
            n = len(completions)
            return {"scores": [0.5] * n, "notes": [""] * n, "visit": visits, "judge_ok": False}

        passes, overall, notes = graded
        used = select_discriminative(rubrics, passes, self.top_k)
        kept = current
        if used:
            kept_ids = {*ANCHOR_IDS, *(r["id"] for r in used)}
            kept = _normalize_weights([r for r in rubrics if r["id"] in kept_ids])
        self._append(
            {
                "step": int(step),
                "problem_id": problem_id,
                "question": question,
                "visit": visits + 1,
                "next_id": next_id + len(new),
                "diagnosis": (proposal or {}).get("diagnosis"),
                "new_rubrics": new,
                "used_ids": [r["id"] for r in used],
                "correct": None if correct is None else [bool(c) for c in correct],
                "passes": {rid: [int(m) for m in marks] for rid, marks in passes.items()},
                "rubrics": kept,
            }
        )
        self._count(
            questions=1, new_rubrics=len(new), used_rubrics=len(used), propose_failed=proposal is None
        )
        if used:
            score_ids = {*ANCHOR_IDS, *(r["id"] for r in used)}
            scored = [r for r in rubrics if r["id"] in score_ids]
        else:
            scored = rubrics
        return {
            "scores": process_scores(scored, passes, overall),
            "notes": notes,
            "visit": visits + 1,
            "judge_ok": True,
        }

    def _count(self, **increments: int) -> None:
        with self._lock:
            for key, value in increments.items():
                self._stats[key] += int(value)

    def pop_stats(self) -> List[int]:
        """Counts since the last call, in STAT_KEYS order."""
        with self._lock:
            out = [self._stats[k] for k in self.STAT_KEYS]
            self._stats = dict.fromkeys(self.STAT_KEYS, 0)
        return out
