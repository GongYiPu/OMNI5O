"""OMNI5O Dynamic Rubric Pool (Method 3B).

Persists the active rubric pool R_t atomically to JSON, buffers informative
hard cases (lucky prior-guess candidates and incorrect rollouts) via fcntl-locked
JSONL, and coordinates rank-0 Gemini-3.1-Pro updates + cross-rank reloads.
"""
from __future__ import annotations

try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None
import json
import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


SEED_RUBRICS: List[Dict[str, Any]] = [
    {
        "id": "R1",
        "title": "Auditory Evidence Identification & Grounding",
        "category": "perception",
        "criterion": (
            "The candidate's <think> cites concrete foreground/background sounds, temporal order, or acoustic "
            "cues supported by the original audio without contradicting the student's Layer-L_mid readout "
            "(z_all); finer audio-supported details omitted by z_all are valid deeper-layer refinements and "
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
            "(including audio-supported refinements beyond coarse z_all) rather than guessing from "
            "question/option stereotypes, inventing absent sounds, or contradicting the student's L_mid readout."
        ),
        "weight": 0.25,
        "origin": "seed",
    },
    {
        "id": "R3",
        "title": "Reasoning Focus & Attention Alignment",
        "category": "focus",
        "criterion": (
            "The candidate's <think> stays focused on the decisive event, speech content, or musical "
            "attribute highlighted by z_focus (when consistent with the original audio) without drifting "
            "onto irrelevant background noise, repetition, or unsupported acoustic hallucinations."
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


class DynamicRubricPool:
    """Thread-safe, multi-rank-safe evolving rubric pool for OMNI5O."""

    def __init__(
        self,
        pool_path: str,
        hard_cases_path: Optional[str] = None,
        capacity: int = 8,
    ):
        self.pool_path = Path(pool_path)
        self.hard_cases_path = Path(hard_cases_path) if hard_cases_path else self.pool_path.with_name("hard_cases.jsonl")
        self.history_path = self.pool_path.with_name("rubric_history.jsonl")
        self.capacity = max(3, int(capacity))
        self._lock = threading.Lock()
        self.version: int = 0
        self.next_id: int = len(SEED_RUBRICS) + 1
        self.rubrics: List[Dict[str, Any]] = _normalize_weights([dict(r) for r in SEED_RUBRICS])
        self._last_update_case_count: int = 0
        self._ensure_initialized()

    def _ensure_initialized(self) -> None:
        self.pool_path.parent.mkdir(parents=True, exist_ok=True)
        if self.pool_path.exists() and self.pool_path.stat().st_size > 0:
            self.refresh()
        else:
            self._atomic_save()

    def _atomic_save(self) -> None:
        payload = {
            "version": self.version,
            "next_id": self.next_id,
            "last_update_case_count": self._last_update_case_count,
            "rubrics": _normalize_weights(self.rubrics),
        }
        tmp = self.pool_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
        os.replace(tmp, self.pool_path)

    def refresh(self) -> None:
        """Reload latest pool state from disk (called across ranks after barrier)."""
        with self._lock:
            if not self.pool_path.exists():
                return
            try:
                data = json.loads(self.pool_path.read_text())
            except Exception:
                return
            rubrics = data.get("rubrics")
            if isinstance(rubrics, list) and rubrics:
                self.version = int(data.get("version", self.version))
                self.next_id = int(data.get("next_id", self.next_id))
                self._last_update_case_count = int(data.get("last_update_case_count", 0))
                self.rubrics = _normalize_weights([dict(r) for r in rubrics])

    def active_rubrics(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [dict(r) for r in self.rubrics]

    @staticmethod
    def is_hard_case(correct: bool, s_proc: float, prior_thresh: float = 0.6) -> bool:
        """Select informative cases for offline rubric updates.

        Includes wrong rollouts and suspected lucky prior guesses (correct answer
        despite low process/grounding score).
        """
        return (not bool(correct)) or (float(s_proc) < float(prior_thresh))

    def record_hard_case(self, record: Dict[str, Any], force: bool = False) -> bool:
        """Append a hard case safely across workers/ranks using fcntl file lock."""
        if not force and not self.is_hard_case(record.get("correct", True), record.get("s_proc", 1.0)):
            return False
        self.hard_cases_path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with open(self.hard_cases_path, "a", encoding="utf-8") as f:
            if fcntl is not None:
                fcntl.flock(f, fcntl.LOCK_EX)
            try:
                f.write(line)
            finally:
                if fcntl is not None:
                    fcntl.flock(f, fcntl.LOCK_UN)
        return True

    def load_recent_hard_cases(self, limit: int = 16, only_new: bool = True) -> List[Dict[str, Any]]:
        if not self.hard_cases_path.exists():
            return []
        lines = [ln.strip() for ln in self.hard_cases_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if only_new:
            lines = lines[self._last_update_case_count :]
        if limit > 0 and len(lines) > limit:
            lines = lines[-limit:]
        out = []
        for ln in lines:
            try:
                out.append(json.loads(ln))
            except Exception:
                continue
        return out

    def total_hard_cases(self) -> int:
        if not self.hard_cases_path.exists():
            return 0
        with open(self.hard_cases_path, encoding="utf-8") as f:
            return sum(1 for ln in f if ln.strip())

    def apply_updates(
        self,
        add_rubrics: Sequence[Dict[str, Any]],
        prune_ids: Sequence[str] = (),
        step: int = 0,
        diagnoses: Any = None,
    ) -> Dict[str, Any]:
        """Apply Gemini-synthesized add/prune updates within capacity and persist."""
        with self._lock:
            prune_set = {str(pid).strip() for pid in prune_ids if str(pid).strip()}
            # Keep seed R1/R2 anchored so core grounding + anti-prior never get pruned away.
            protected = {"R1", "R2"}
            kept = [r for r in self.rubrics if (r["id"] not in prune_set) or (r["id"] in protected)]
            pruned_count = len(self.rubrics) - len(kept)

            existing_titles = {r.get("title", "").strip().lower() for r in kept}
            existing_criteria = {r.get("criterion", "").strip().lower() for r in kept}
            added = []
            for item in add_rubrics:
                title = str(item.get("title", "")).strip()
                criterion = str(item.get("criterion", "")).strip()
                if not criterion or criterion.lower() in existing_criteria:
                    continue
                if title and title.lower() in existing_titles:
                    continue
                if len(kept) >= self.capacity:
                    # Drop oldest non-protected dynamic criterion to respect capacity
                    drop_idx = next((i for i, r in enumerate(kept) if r["id"] not in protected), None)
                    if drop_idx is None:
                        break
                    kept.pop(drop_idx)
                rid = f"R{self.next_id}"
                self.next_id += 1
                new_r = {
                    "id": rid,
                    "title": title or f"Criterion {rid}",
                    "category": str(item.get("category", "adaptive")).strip() or "adaptive",
                    "criterion": criterion,
                    "weight": float(item.get("weight", 0.25) or 0.25),
                    "origin": f"step_{step}",
                }
                kept.append(new_r)
                added.append(new_r)
                existing_titles.add(new_r["title"].lower())
                existing_criteria.add(criterion.lower())

            self.rubrics = _normalize_weights(kept)
            self.version += 1
            self._last_update_case_count = self.total_hard_cases()
            self._atomic_save()

            event = {
                "step": int(step),
                "version": self.version,
                "pruned": pruned_count,
                "added": [a["id"] for a in added],
                "active_ids": [r["id"] for r in self.rubrics],
                "diagnoses": diagnoses,
            }
            with open(self.history_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(event, ensure_ascii=False) + "\n")
            return event

    def maybe_update_with_judge(
        self,
        step: int,
        judge_client: Any,
        min_cases: int = 4,
        limit: int = 16,
    ) -> Optional[Dict[str, Any]]:
        """Rank-0 offline rubric pool update driven by Gemini-3.1-Pro failure diagnosis."""
        cases = self.load_recent_hard_cases(limit=limit, only_new=True)
        if len(cases) < min_cases:
            return None
        proposal = judge_client.synthesize_rubric_update(cases, self.active_rubrics())
        if not proposal:
            return None
        return self.apply_updates(
            add_rubrics=proposal.get("add_rubrics", []),
            prune_ids=proposal.get("prune_ids", []),
            step=step,
            diagnoses=proposal.get("diagnoses"),
        )
