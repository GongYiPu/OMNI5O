"""Reward functions for OMNI5O GRPO training."""
from __future__ import annotations

try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path as pth
from typing import Any, Dict, List, Optional

from omni5o.gemini_judge import GeminiJudgeClient, _extract_think, combine_decoupled_scores
from omni5o.load_datasets import video_r1_reward
from omni5o.rubric_pool import QuestionRubricStore

QUESTION_TYPE = {
    "VideoR1": ["multiple choice", "numerical", "OCR", "free-form", "regression"],
}


def extract_answer(text: str) -> str:
    m = re.search(r"<answer>\s*(.*?)\s*</answer>", text or "", re.DOTALL)
    return m.group(1).strip() if m else ""


_file_locks: Dict[str, threading.Lock] = {}
_file_locks_lock = threading.Lock()


def output_training_log(
    completion: str,
    gt: str,
    reward: float,
    raw_input: dict,
    output_path: Optional[pth] = None,
) -> None:
    if output_path is None:
        return
    output_path.mkdir(parents=True, exist_ok=True)
    log_file_path = pth(output_path) / "info.txt"

    with _file_locks_lock:
        if str(log_file_path) not in _file_locks:
            _file_locks[str(log_file_path)] = threading.Lock()
        file_lock = _file_locks[str(log_file_path)]

    with file_lock:
        with open(log_file_path, "a", encoding="utf-8") as f:
            if fcntl is not None:
                fcntl.flock(f, fcntl.LOCK_EX)
            try:
                f.write(f"------------- {raw_input['problem_type']} Accuracy reward: {reward} -------------\n")
                f.write(f"Problem: {raw_input['problem']}\n")
                f.write(f"Content: {completion}\n")
                if gt:
                    f.write(f"Solution: {gt}\n")
            finally:
                if fcntl is not None:
                    fcntl.flock(f, fcntl.LOCK_UN)


def accuracy_reward(
    completions: List[Any],
    kwargs_list: List[Dict[str, Any]],
    ref_generate=None,
    log_dir=None,
    reward_weight: float = 1.0,
    **alphas,
) -> List[float]:
    log_dir = pth(log_dir).resolve() / "train_logs" if log_dir else None
    rewards: List[float] = []
    for i, kwarg in enumerate(kwargs_list):
        question_type = kwarg["problem_type"]
        content = completions[i][0]["content"]
        sol = kwarg.get("solution", None)
        reward = 0.0
        try:
            if question_type in QUESTION_TYPE["VideoR1"]:
                output_ans = extract_answer(content)
                gt_ans = extract_answer(sol or "")
                reward = video_r1_reward(
                    question_type=question_type,
                    output_ans=output_ans,
                    gt_ans=gt_ans,
                    **kwarg,
                )
            else:
                print(f"Unexpected question type: {question_type}")
        except Exception as e:
            print(f"Error in accuracy_reward for '{question_type}': {e}")
            reward = 0.0
        rewards.append(float(reward) * float(reward_weight))
        if os.getenv("LOG_MODE") == "true" and log_dir is not None:
            output_training_log(content, sol or "", reward, kwarg, log_dir / f"{kwarg.get('problem_id', i)}")
    return rewards


def format_reward(
    completions,
    kwargs_list=None,
    ref_generate=None,
    reward_weight: float = 1.0,
    **kwargs,
) -> List[float]:
    """Require <think>...</think> followed by trailing <answer>...</answer>."""
    rewards: List[float] = []
    for completion in completions:
        c = (completion[0]["content"] or "").strip()
        has_think = bool(re.search(r"<think>.*?</think>", c, re.DOTALL))
        ends_answer = bool(re.search(r"<answer>.*?</answer>\s*$", c, re.DOTALL))
        rewards.append(float(reward_weight) if (has_think and ends_answer) else 0.0)
    return rewards


_overthink_tok = None


def _get_overthink_tokenizer():
    global _overthink_tok
    if _overthink_tok is None:
        from transformers import AutoTokenizer

        mp = os.environ.get("MODEL_PATH", "")
        if not mp:
            _overthink_tok = False
        else:
            try:
                _overthink_tok = AutoTokenizer.from_pretrained(mp, trust_remote_code=True)
            except Exception:
                _overthink_tok = False
    return _overthink_tok


def _think_token_len(content: str) -> int:
    m = re.search(r"<think>(.*?)</think>", content or "", re.DOTALL)
    think = m.group(1) if m else (content or "")
    tok = _get_overthink_tokenizer()
    if tok:
        try:
            return len(tok.encode(think, add_special_tokens=False))
        except Exception:
            pass
    return int(len(think.split()) / 0.75)


def overthinking_penalty_reward(
    completions,
    kwargs_list=None,
    ref_generate=None,
    reward_weight: float = 1.0,
    l_max: int = 256,
    **kwargs,
) -> List[float]:
    """Dead-zone overthinking penalty: 0 for n <= l_max, penalize only excess length."""
    rewards: List[float] = []
    denom = float(max(1, l_max))
    for c in completions:
        n = _think_token_len(c[0]["content"])
        if n <= l_max:
            rewards.append(0.0)
        else:
            excess = min(1.0, (n - l_max) / denom)
            rewards.append(-float(reward_weight) * excess)
    return rewards


def compute_accuracy_gate(reward_kwargs: List[Dict[str, Any]]) -> List[float]:
    """Per-rollout gate in [0.5, 1.0] from Head 2 process score `s_proc`."""
    return [
        0.5 + 0.5 * float(kw["_omni5o_s_proc"]) if "_omni5o_s_proc" in kw else 1.0
        for kw in reward_kwargs
    ]


def omni5o_decoupled_reward(
    completions: List[Any],
    kwargs_list: List[Dict[str, Any]],
    ref_generate=None,
    judge_client: Optional[GeminiJudgeClient] = None,
    rubric_store: Optional[QuestionRubricStore] = None,
    reward_weight: float = 0.3,
    decoupled_lambda: float = 0.3,
    use_judge_factuality: bool = False,
    judge_workers: int = 8,
    output_dir: Optional[str] = None,
    **kwargs,
) -> List[float]:
    """Method 3A + 3B OMNI5O reward backed by Gemini-3.1-Pro and L_mid intuition.

    Groups completions by prompt key (`problem_id` + prompt index) and evaluates:
      - Head 2 (Process/Grounding): Gemini-3.1-Pro first proposes new rubrics for
        this question from its current rollouts, then grades <think> on the raw
        audio and the question's old + new rubrics (see QuestionRubricStore).
        L_mid `(z_all, z_focus, [z_speech])` is extra reference information in
        both calls, not a grading criterion.
      - Head 1 (Factuality): Exact GT `accuracy_reward` already runs separately,
        or optionally Gemini clean-raw-audio `score_factuality_batch` when
        `use_judge_factuality=True`.
    """
    n_total = len(completions)
    if n_total == 0 or not kwargs_list:
        return []
    if judge_client is None:
        judge_client = GeminiJudgeClient()
    if rubric_store is None:
        rubric_store = QuestionRubricStore(str(pth(output_dir or ".") / "question_rubrics.jsonl"))

    # Group rollouts by prompt sample
    groups: Dict[Any, List[int]] = {}
    for idx, kw in enumerate(kwargs_list):
        key = kw.get("_omni5o_group_key", kw.get("problem_id", 0))
        groups.setdefault(key, []).append(idx)

    rewards = [0.5 * float(reward_weight)] * n_total
    log_records: List[Dict[str, Any]] = []

    def eval_group(indices: List[int]) -> None:
        kw0 = kwargs_list[indices[0]]
        audio_path = str(kw0.get("audio_path") or kw0.get("media_path") or "")
        question = str(kw0.get("problem", ""))
        sol = str(kw0.get("solution", ""))
        gt_ans = extract_answer(sol)
        intuition = kw0.get("omni5o_intuition") or {}
        comp_texts = [str(completions[j][0]["content"]) for j in indices]
        preds = [extract_answer(text) for text in comp_texts]

        if use_judge_factuality and audio_path:
            s_fact_list = judge_client.score_factuality_batch(
                audio_path=audio_path,
                question=question,
                completions=comp_texts,
            )
        else:
            s_fact_list = None
        if gt_ans:
            correct = [pred.upper() == gt_ans.upper() for pred in preds]
        elif s_fact_list is not None:
            correct = [s >= 0.5 for s in s_fact_list]
        else:
            correct = None

        judged = rubric_store.evolve_and_score(
            judge_client,
            problem_id=str(kw0.get("problem_id", "")),
            question=question,
            audio_path=audio_path,
            gt=gt_ans,
            completions=comp_texts,
            correct=correct,
            intuition=intuition,
            step=int(kw0.get("omni5o_step", 0)),
        )
        s_proc_list, notes = judged["scores"], judged["notes"]

        for local_i, global_i in enumerate(indices):
            s_proc = float(s_proc_list[local_i])
            kwargs_list[global_i]["_omni5o_s_proc"] = s_proc
            if s_fact_list is not None:
                val = combine_decoupled_scores(s_fact_list[local_i], s_proc, lam=decoupled_lambda)
            else:
                # When paired with exact GT `accuracy_reward`, Head 2 returns s_proc directly.
                val = s_proc
            rewards[global_i] = float(reward_weight) * val

            rec = {
                "step": int(kw0.get("omni5o_step", 0)),
                "problem_id": str(kw0.get("problem_id", "")),
                "rubric_visit": judged["visit"],
                "judge_ok": judged["judge_ok"],
                "pred": preds[local_i],
                "gt": gt_ans,
                "correct": True if correct is None else bool(correct[local_i]),
                "s_proc": round(s_proc, 4),
                "s_fact": round(s_fact_list[local_i], 4) if s_fact_list is not None else None,
                "reward": round(rewards[global_i], 4),
                "think": _extract_think(comp_texts[local_i], 500),
                "z_all": intuition.get("z_all", ""),
                "z_focus": intuition.get("z_focus", ""),
                "z_speech": intuition.get("z_speech", ""),
                "note": notes[local_i],
            }
            for opt_key in ("z_v", "z_v_focus", "z_a", "audio_timeline", "visual_timeline"):
                if intuition.get(opt_key):
                    rec[opt_key] = intuition[opt_key]
            if "alpha_v" in intuition:
                rec["alpha_v"] = intuition["alpha_v"]
            if "alpha_a" in intuition:
                rec["alpha_a"] = intuition["alpha_a"]
            log_records.append(rec)

    workers = max(1, min(int(judge_workers), len(groups)))
    if workers == 1 or len(groups) == 1:
        for idxs in groups.values():
            eval_group(idxs)
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(eval_group, groups.values()))

    if output_dir and log_records:
        out_p = pth(output_dir) / "omni5o_judge_log.jsonl"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        lock_key = str(out_p)
        with _file_locks_lock:
            if lock_key not in _file_locks:
                _file_locks[lock_key] = threading.Lock()
            file_lock = _file_locks[lock_key]
        payload = "".join(json.dumps(rec, ensure_ascii=False) + "\n" for rec in log_records)
        with file_lock:
            with open(out_p, "a", encoding="utf-8") as f:
                if fcntl is not None:
                    fcntl.flock(f, fcntl.LOCK_EX)
                try:
                    f.write(payload)
                    f.flush()
                finally:
                    if fcntl is not None:
                        fcntl.flock(f, fcntl.LOCK_UN)
    return rewards
