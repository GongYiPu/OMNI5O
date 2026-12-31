"""Single-principle multimodal negative-rubric RL:

    "Mishearing is allowed, but saying what wasn't heard is forbidden."
    ("可以听错，但没听到的不能说。")

4-step pipeline (supports audio, image, video, and video+audio):
  1. Generate G rollouts per question (standard GRPO sampling).
  2. Split each rollout's <think> into clauses and run a question-free,
     option-free K-swap-max media likelihood test (default K=4):
         heard(c) :=  ll(c | M) > max_{k=1..K} ll(c | M'_k)
     where ll(c | M) is length-normalized mean log-prob under a neutral
     media-only prefix KV cache. Zero magic threshold hyperparameter:
     under null exchangeability (pure fabrication / logical filler),
     Pr[heard(c)] = 1 / (K + 1) (= 20% at K=4).
  3. ONE single Judge call per question sees raw media M, the question,
     and G rollouts annotated with binary [HEARD]/[NOT_HEARD] (or
     [SEEN]/[NOT_SEEN], [PERCEIVED]/[NOT_PERCEIVED]) clause tags as
     reference only. The Judge writes 0..max_neg (<=3) negative rubrics
     ONLY for affirmative perceptual claims that are [NOT_HEARD] AND
     absent from M, citing verbatim quotes verified in Python, plus marks
     violations of 1 fixed rubric ("no concrete supporting perceptual cue").
  4. Reward penalty returned by `heard_rubric_reward`:
         penalty_r = -reward_weight * (n_violated_r / (1 + n_active_neg))
     combined with accuracy_reward (weight 1.0) to form:
         R_r = R_acc_r - 0.5 * viol_ratio_r
"""
from __future__ import annotations

import collections
import copy
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

from omni_r1 import rubric_reward as _rr
from omni_r1.rubric_reward import (
    JUDGE_WORDS,
    _create_kwargs,
    _get_client,
    _media_of,
    _media_parts,
    _parse_json_response,
)

# --- Modality constants ------------------------------------------------------

NEUTRAL_MEDIA_PROMPTS: Dict[str, str] = {
    "audio": "Describe the sounds heard in this audio.",
    "image": "Describe what is shown in this image.",
    "video": "Describe what happens in this video.",
    "video+audio": "Describe what is seen and heard in this video.",
}

MODALITY_TAG_PAIRS: Dict[str, Tuple[str, str]] = {
    "audio": ("HEARD", "NOT_HEARD"),
    "image": ("SEEN", "NOT_SEEN"),
    "video": ("PERCEIVED", "NOT_PERCEIVED"),
    "video+audio": ("PERCEIVED", "NOT_PERCEIVED"),
}

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_ANSWER_BLOCK_RE = re.compile(r"<answer>.*?</answer>", re.DOTALL | re.IGNORECASE)
_ANSWER_LETTER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL | re.IGNORECASE)
_DESC_BLOCK_RE = re.compile(r"<description>.*?</description>", re.DOTALL | re.IGNORECASE)
_STRAY_TAG_RE = re.compile(r"</?(?:think|answer|description)>", re.IGNORECASE)

_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_NEWLINE_SPLIT_RE = re.compile(r"\n+")
_CJK_PUNCT_SPLIT_RE = re.compile(r"(?<=[。！？；])")
_SEMI_SPLIT_RE = re.compile(r";\s+")
_EN_SENT_SPLIT_RE = re.compile(
    r"(?<!\b[A-Za-z])(?<!\be\.g)(?<!\bi\.e)(?<!\bvs)(?<!\bMr)(?<!\bMs)(?<!\bDr)(?<=[.!?])\s+(?=[A-Z0-9\"'\(\u4e00-\u9fff])"
)
_COORD_CLAUSE_SPLIT_RE = re.compile(r",\s+(?=(?:while|whereas|although|but|however)\b)", re.IGNORECASE)
_ELLIPSIS_SPLIT_RE = re.compile(r"\s*(?:\.{3,}|…)\s*")

_TAG_LEAKAGE_RE = re.compile(
    r"(?:"
    r"\bNOT[_\s-]+HEARD\b|"
    r"\bNOT[_\s-]+SEEN\b|"
    r"\bNOT[_\s-]+PERCEIVED\b|"
    r"\[\s*(?:HEARD|NOT_HEARD|SEEN|NOT_SEEN|PERCEIVED|NOT_PERCEIVED)\s*\]|"
    r"\b(?:clause|internal|perception)\s+tag(?:s)?\b|"
    r"\btagged\s+(?:as\s+)?(?:heard|unheard|not_heard|seen|not_seen|perceived|not_perceived)\b|"
    r"\btag(?:s)?\s+(?:C\d+|HEARD|NOT_HEARD|SEEN|NOT_SEEN|PERCEIVED|NOT_PERCEIVED)\b|"
    r"\bC(?:[1-9]|1[0-2])\s+tag\b|"
    r"没听到|未听到|听到标签|内部标签|感知标签|标记为听到|标记为没听到"
    r")",
    re.IGNORECASE,
)

# --- Logging state -----------------------------------------------------------

_step_counter: int = 0
_step_counter_lock = threading.Lock()
_log_lock = threading.Lock()
_log_fp_cache: Dict[str, Any] = {}


def _get_log_fp(output_dir: str):
    if output_dir in _log_fp_cache:
        return _log_fp_cache[output_dir]
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    fp = open(Path(output_dir) / "heard_rubrics.jsonl", "a", buffering=1, encoding="utf-8")
    _log_fp_cache[output_dir] = fp
    return fp


def _log_heard(output_dir: Optional[str], record: Dict[str, Any]) -> None:
    if not output_dir:
        return
    try:
        fp = _get_log_fp(output_dir)
        with _log_lock:
            fp.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        pass


# --- Path & model helpers ----------------------------------------------------

def _clean_media_path(path: str) -> str:
    p = str(path or "").strip()
    if p.startswith("file://"):
        p = p[7:]
    return p


def _normalize_kind(kind: str) -> str:
    k = str(kind or "audio").strip().lower()
    return k if k in NEUTRAL_MEDIA_PROMPTS else "audio"


def _resolve_thinker(model: Any) -> Any:
    """Return thinker submodule when given a full Qwen2_5OmniModel."""
    if hasattr(model, "thinker") and not hasattr(model, "lm_head"):
        return model.thinker
    return model


# --- Step 2a: Clause extraction & deterministic splitting --------------------

def extract_think_body(completion_text: str) -> str:
    """Extract the reasoning body inside <think>...</think>.

    If <think>...</think> is missing, strips <answer>...</answer>,
    <description>...</description>, and any stray XML tags.
    """
    text = str(completion_text or "")
    m = _THINK_RE.search(text)
    if m:
        body = m.group(1)
    else:
        body = _ANSWER_BLOCK_RE.sub(" ", text)
        body = _DESC_BLOCK_RE.sub(" ", body)
        body = _STRAY_TAG_RE.sub(" ", body)
    return re.sub(r"[ \t]+", " ", body).strip()


def _extract_answer_text(completion_text: str) -> str:
    m = _ANSWER_LETTER_RE.search(str(completion_text or ""))
    return m.group(1).strip() if m else ""


def _unit_token_count(text: str) -> int:
    s = text.strip()
    if not s:
        return 0
    cjk_n = len(_CJK_RE.findall(s))
    non_cjk = _CJK_RE.sub(" ", s)
    word_n = len([w for w in non_cjk.split() if any(ch.isalnum() for ch in w)])
    return cjk_n + word_n


def _is_tiny_fragment(text: str) -> bool:
    s = text.strip()
    if not s:
        return True
    if _CJK_RE.search(s):
        return _unit_token_count(s) < 4 and len(s) < 6
    return len(s) < 12 or _unit_token_count(s) < 3


def split_reasoning_clauses(think_text: str, max_clauses: int = 12) -> List[str]:
    """Deterministically split reasoning text into bounded, readable clauses.

    - Splits on newlines, CJK sentence punctuation, semicolons, English sentence
      boundaries, and coordinating conjunctions (", while/whereas/although/but/however")
      when both sides are >= 20 characters.
    - Merges tiny fragments (< 12 chars or < 3 tokens) into an adjacent clause.
    - Caps output at `max_clauses` by merging trailing overflow into the last slot.
    """
    raw = str(think_text or "").strip()
    if not raw:
        return []

    max_c = max(1, int(max_clauses))
    pieces: List[str] = []
    for line in _NEWLINE_SPLIT_RE.split(raw):
        line = line.strip()
        if not line:
            continue
        for cjk_part in _CJK_PUNCT_SPLIT_RE.split(line):
            cjk_part = cjk_part.strip()
            if not cjk_part:
                continue
            for semi_part in _SEMI_SPLIT_RE.split(cjk_part):
                semi_part = semi_part.strip()
                if not semi_part:
                    continue
                for sent in _EN_SENT_SPLIT_RE.split(semi_part):
                    sent = sent.strip()
                    if not sent:
                        continue
                    coord_parts = _COORD_CLAUSE_SPLIT_RE.split(sent)
                    if len(coord_parts) > 1:
                        buf = coord_parts[0].strip()
                        for nxt in coord_parts[1:]:
                            nxt_s = nxt.strip()
                            if len(buf) >= 20 and len(nxt_s) >= 20:
                                pieces.append(buf)
                                buf = nxt_s
                            else:
                                buf = f"{buf}, {nxt_s}" if buf else nxt_s
                        if buf:
                            pieces.append(buf)
                    else:
                        pieces.append(sent)

    if not pieces:
        return []

    # Merge tiny fragments into an adjacent clause.
    merged: List[str] = []
    pending = ""
    for p in pieces:
        p = p.strip()
        if not p:
            continue
        cur = f"{pending} {p}".strip() if pending else p
        if _is_tiny_fragment(cur):
            if merged:
                merged[-1] = f"{merged[-1]} {cur}".strip()
                pending = ""
            else:
                pending = cur
        else:
            merged.append(cur)
            pending = ""
    if pending:
        if merged:
            merged[-1] = f"{merged[-1]} {pending}".strip()
        else:
            merged.append(pending)

    # Cap total clauses cleanly by merging trailing overflow.
    if len(merged) > max_c:
        head = merged[: max_c - 1]
        tail = " ".join(merged[max_c - 1 :]).strip()
        merged = head + ([tail] if tail else [])

    return merged


# --- Step 2b: Question-free KV prefill & K-swap-max tagging ------------------

def _extract_kv_pairs_cpu(pkv: Any) -> List[Tuple[Any, Any]]:
    """Detach past_key_values into CPU (key, value) tuples across HF versions."""
    if pkv is None:
        return []
    if hasattr(pkv, "key_cache") and hasattr(pkv, "value_cache"):
        return [(k.detach().cpu(), v.detach().cpu()) for k, v in zip(pkv.key_cache, pkv.value_cache)]
    if hasattr(pkv, "layers"):
        return [(ly.keys.detach().cpu(), ly.values.detach().cpu()) for ly in pkv.layers]
    return [(k.detach().cpu(), v.detach().cpu()) for k, v in pkv]


def _get_model_device(model: Any):
    import torch

    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def prefill_media_kv(
    unwrapped_model: Any,
    processor: Any,
    media_path: str,
    kind: str = "audio",
) -> Tuple[Any, List[Tuple[Any, Any]], int, Optional[Any]]:
    """Prefill a question-free, option-free media-only prefix and return CPU KV pack.

    Returns (first_logits_cpu, kv_list_cpu, prompt_len, rope_deltas_cpu).
    Temporarily switches the model to eval() so Qwen2_5OmniThinkerModel does
    not silently override use_cache=False when gradient_checkpointing + training.
    """
    import torch
    from qwen_omni_utils import process_mm_info
    from omni_r1.load_datasets.avqa import media_element
    from omni_r1.omni_inputs import process_prompt, unpack_media

    norm_kind = _normalize_kind(kind)
    clean_path = _clean_media_path(media_path)
    base_modality = "video" if norm_kind.startswith("video") else norm_kind
    use_av = norm_kind == "video+audio"
    neutral_text = NEUTRAL_MEDIA_PROMPTS[norm_kind]

    conv = [
        {
            "role": "user",
            "content": [
                media_element(base_modality, clean_path),
                {"type": "text", "text": neutral_text},
            ],
        }
    ]
    text = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
    audio_in, image_in, video_in, _ = unpack_media(process_mm_info(conv, use_audio_in_video=use_av))
    p_in = process_prompt(
        processor,
        text=[text],
        images=image_in if image_in else None,
        audios=audio_in if audio_in else None,
        videos=video_in if video_in else None,
        use_audio_in_video=use_av,
        return_tensors="pt",
        padding=True,
        padding_side="left",
        do_resize=False,
        add_special_tokens=False,
    )

    thinker = _resolve_thinker(unwrapped_model)
    device = _get_model_device(thinker)
    model_dtype = next(
        (p.dtype for p in thinker.parameters() if p.is_floating_point()),
        torch.bfloat16,
    )
    fwd_kw: Dict[str, Any] = {}
    for k, v in p_in.items():
        if k == "second_per_grid_ts":
            continue
        if torch.is_tensor(v):
            fwd_kw[k] = v.to(device, model_dtype) if v.is_floating_point() else v.to(device)
        else:
            fwd_kw[k] = v
    if "use_audio_in_video" not in fwd_kw:
        fwd_kw["use_audio_in_video"] = use_av
    p_len = int(fwd_kw["input_ids"].size(1))

    was_training = bool(getattr(thinker, "training", False))
    was_outer_training = bool(getattr(unwrapped_model, "training", False))
    was_use_cache = getattr(getattr(thinker, "config", None), "use_cache", None)
    was_model_use_cache = getattr(getattr(getattr(thinker, "model", None), "config", None), "use_cache", None)
    try:
        thinker.eval()
        if unwrapped_model is not thinker:
            unwrapped_model.eval()
        if hasattr(thinker, "config"):
            thinker.config.use_cache = True
        if hasattr(thinker, "model") and hasattr(thinker.model, "config"):
            thinker.model.config.use_cache = True
        with torch.no_grad():
            out = thinker(**fwd_kw, use_cache=True)
    finally:
        if hasattr(thinker, "config") and was_use_cache is not None:
            thinker.config.use_cache = was_use_cache
        if hasattr(thinker, "model") and hasattr(thinker.model, "config") and was_model_use_cache is not None:
            thinker.model.config.use_cache = was_model_use_cache
        if was_training:
            thinker.train()
        if was_outer_training and unwrapped_model is not thinker:
            unwrapped_model.train()

    first_lg = out.logits[0, -1, :].detach().cpu()
    kv_list = _extract_kv_pairs_cpu(getattr(out, "past_key_values", None))
    r_delta = getattr(out, "rope_deltas", None)
    r_delta_cpu = r_delta.detach().cpu() if torch.is_tensor(r_delta) else None
    return first_lg, kv_list, p_len, r_delta_cpu


def score_clauses_from_kv(
    unwrapped_model: Any,
    pad_token_id: int,
    prefill_pack: Tuple[Any, List[Tuple[Any, Any]], int, Optional[Any]],
    clause_id_lists: Sequence[Sequence[int]],
    device: Any = None,
) -> List[Tuple[float, float]]:
    """Score a batch of tokenized clauses against a cached media prefix KV pack.

    Returns [(sum_logprob, mean_logprob), ...] in the same order as `clause_id_lists`.
    Passes an all-ones attention_mask of shape (B, p_len + sub_len) so FlashAttention2,
    SDPA, and eager paths all run correctly without right-pad errors or off-by-one bugs.
    """
    import torch
    from transformers.cache_utils import DynamicCache

    if not clause_id_lists:
        return []

    thinker = _resolve_thinker(unwrapped_model)
    dev = _get_model_device(thinker) if device is None else device
    first_lg_cpu, kv_list_cpu, p_len, r_delta_cpu = prefill_pack

    first_lg = first_lg_cpu.to(dev)
    B = len(clause_id_lists)
    max_c = max(len(c) for c in clause_id_lists)
    if max_c == 0:
        return [(0.0, 0.0)] * B

    safe_pad = int(pad_token_id) if pad_token_id is not None and int(pad_token_id) >= 0 else 0
    comp_t = torch.full((B, max_c), safe_pad, dtype=torch.long, device=dev)
    for i, c in enumerate(clause_id_lists):
        if c:
            comp_t[i, : len(c)] = torch.tensor(list(c), dtype=torch.long, device=dev)

    lse_0 = torch.logsumexp(first_lg.float(), dim=-1)
    lp_first = first_lg[comp_t[:, 0]].float() - lse_0
    if max_c == 1:
        return [
            (lp_first[i].item(), lp_first[i].item()) if clause_id_lists[i] else (0.0, 0.0)
            for i in range(B)
        ]

    sub_ids = comp_t[:, :-1]
    sub_len = int(sub_ids.size(1))
    attn_mask = torch.ones((B, p_len + sub_len), dtype=torch.long, device=dev)

    dc = DynamicCache()
    for li, (k_cpu, v_cpu) in enumerate(kv_list_cpu):
        k_t = k_cpu.to(dev).expand(B, -1, -1, -1).contiguous()
        v_t = v_cpu.to(dev).expand(B, -1, -1, -1).contiguous()
        dc.update(k_t, v_t, li)

    cache_pos = torch.arange(p_len, p_len + sub_len, device=dev)
    pos_ids = cache_pos.view(1, 1, -1).expand(3, B, -1)
    if r_delta_cpu is not None:
        r_delta = r_delta_cpu.to(dev)
        if r_delta.numel() == 1:
            pos_ids = pos_ids + r_delta.view(1, 1, 1).expand(3, B, sub_len)
        else:
            pos_ids = pos_ids + r_delta.view(1, -1, 1).expand(3, B, sub_len)

    was_training = bool(getattr(thinker, "training", False))
    was_outer_training = bool(getattr(unwrapped_model, "training", False))
    try:
        thinker.eval()
        if unwrapped_model is not thinker:
            unwrapped_model.eval()
        with torch.no_grad():
            lm_out = thinker.model(
                input_ids=sub_ids,
                attention_mask=attn_mask,
                past_key_values=dc,
                cache_position=cache_pos,
                position_ids=pos_ids,
                use_cache=False,
            )
            hs = lm_out[0] if not isinstance(lm_out, dict) else lm_out["last_hidden_state"]
            rest_logits = thinker.lm_head(hs)
    finally:
        if was_training:
            thinker.train()
        if was_outer_training and unwrapped_model is not thinker:
            unwrapped_model.train()

    out: List[Tuple[float, float]] = []
    for i, c in enumerate(clause_id_lists):
        clen = len(c)
        if clen == 0:
            out.append((0.0, 0.0))
            continue
        s = lp_first[i].item()
        if clen > 1:
            lr = rest_logits[i, : clen - 1].float()
            lse = torch.logsumexp(lr, dim=-1)
            tgt = comp_t[i, 1:clen]
            s += (lr.gather(1, tgt.unsqueeze(1)).squeeze(1) - lse).sum().item()
        out.append((s, s / float(clen)))
    return out


class MediaKVRingBuffer:
    """CPU-backed ring buffer of recent question-free media KV caches per modality."""

    def __init__(self, k_swaps: int = 4, maxlen: Optional[int] = None):
        self.k_swaps = max(1, int(k_swaps))
        self.maxlen = max(8, self.k_swaps + 2) if maxlen is None else max(self.k_swaps + 1, int(maxlen))
        self._buffers: Dict[str, Deque[Tuple[str, Any]]] = {}

    def _buf(self, kind: str) -> Deque[Tuple[str, Any]]:
        nk = _normalize_kind(kind)
        if nk not in self._buffers:
            self._buffers[nk] = collections.deque(maxlen=self.maxlen)
        return self._buffers[nk]

    def push(self, kind: str, media_path: str, prefill_pack_cpu: Any) -> None:
        cp = _clean_media_path(media_path)
        buf = self._buf(kind)
        # Keep unique paths fresh at the tail (avoid duplicate consecutive entries).
        for idx, (existing_path, _) in enumerate(list(buf)):
            if existing_path == cp:
                try:
                    del buf[idx]
                except Exception:
                    pass
                break
        buf.append((cp, prefill_pack_cpu))

    def get_swaps(self, kind: str, current_media_path: str, k_swaps: Optional[int] = None) -> List[Any]:
        need = self.k_swaps if k_swaps is None else max(1, int(k_swaps))
        cur = _clean_media_path(current_media_path)
        swaps: List[Any] = []
        seen = {cur}
        for path, pack in reversed(self._buf(kind)):
            if path in seen:
                continue
            seen.add(path)
            swaps.append(pack)
            if len(swaps) >= need:
                break
        return swaps

    def _iter_dataset_candidates(self, dataset: Any, kind: str, exclude_paths: set) -> List[str]:
        if dataset is None:
            return []
        try:
            n = len(dataset)
        except Exception:
            return []
        if n <= 0:
            return []
        nk = _normalize_kind(kind)
        step = max(1, n // (self.k_swaps + 3))
        indices: List[int] = list(range(0, n, step))
        # Append deterministic fallback indices in case strided slots don't match modality.
        if len(indices) < min(n, 64):
            for idx in range(n):
                if idx not in indices:
                    indices.append(idx)
                if len(indices) >= min(n, 64):
                    break
        found: List[str] = []
        seen = set(exclude_paths)
        for idx in indices:
            try:
                sample = dataset[idx]
            except Exception:
                continue
            if not isinstance(sample, dict):
                continue
            s_path, s_kind = _media_of(sample)
            s_clean = _clean_media_path(s_path)
            if not s_clean or s_clean in seen:
                continue
            if _normalize_kind(s_kind) != nk:
                continue
            if not os.path.exists(s_clean):
                continue
            seen.add(s_clean)
            found.append(s_clean)
            if len(found) >= self.k_swaps + 2:
                break
        return found

    def ensure_warm(
        self,
        unwrapped_model: Any,
        processor: Any,
        dataset: Any,
        kind: str,
        current_media_path: str,
        prefill_fn=None,
    ) -> int:
        nk = _normalize_kind(kind)
        cur = _clean_media_path(current_media_path)
        existing_swaps = self.get_swaps(nk, cur, self.k_swaps)
        need = self.k_swaps - len(existing_swaps)
        if need <= 0 or dataset is None:
            return len(existing_swaps)
        fn = prefill_media_kv if prefill_fn is None else prefill_fn
        exclude = {cur} | {p for p, _ in self._buf(nk)}
        candidates = self._iter_dataset_candidates(dataset, nk, exclude)
        for cand_path in candidates:
            if len(self.get_swaps(nk, cur, self.k_swaps)) >= self.k_swaps:
                break
            try:
                pack = fn(unwrapped_model, processor, cand_path, nk)
                self.push(nk, cand_path, pack)
            except Exception as e:
                print(f"[heard_rubric] warm skip {cand_path}: {type(e).__name__}: {e}", flush=True)
        return len(self.get_swaps(nk, cur, self.k_swaps))


def tag_rollout_clauses_4swap(
    unwrapped_model: Any,
    processor: Any,
    completions_text: Sequence[str],
    media_path: str,
    kind: str = "audio",
    ring_buffer: Optional[MediaKVRingBuffer] = None,
    dataset: Any = None,
    k_swaps: int = 4,
    max_clauses: int = 12,
    prefill_fn=None,
    score_fn=None,
) -> List[List[Dict[str, Any]]]:
    """Tag every clause in each rollout via parameter-free K-swap-max contrast.

    Returns one list of clause dicts per rollout:
        {"cid": "C1", "text": "...", "heard": True/False,
         "ll_real": float, "ll_swap_max": float, "margin": float}
    Only the binary `heard` label is ever shown to the Judge; numeric margins
    are kept strictly for offline audit logs.
    """
    nk = _normalize_kind(kind)
    rb = ring_buffer if ring_buffer is not None else MediaKVRingBuffer(k_swaps=k_swaps)
    eff_k = max(1, int(k_swaps))
    p_fn = prefill_media_kv if prefill_fn is None else prefill_fn
    s_fn = score_clauses_from_kv if score_fn is None else score_fn

    rollout_clauses = [
        split_reasoning_clauses(extract_think_body(txt), max_clauses=max_clauses)
        for txt in completions_text
    ]
    unique_clauses: List[str] = list(
        dict.fromkeys(c for cl in rollout_clauses for c in cl if c.strip())
    )
    if not unique_clauses:
        return [[] for _ in completions_text]

    tok = getattr(processor, "tokenizer", processor)
    pad_id = getattr(tok, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tok, "eos_token_id", 0)
    clause_id_lists = [
        tok.encode(c, add_special_tokens=False) for c in unique_clauses
    ]

    # Ensure swapped media KV packs exist BEFORE pushing current media.
    rb.ensure_warm(unwrapped_model, processor, dataset, nk, media_path, prefill_fn=p_fn)
    swaps = rb.get_swaps(nk, media_path, eff_k)

    real_pack = p_fn(unwrapped_model, processor, media_path, nk)
    real_scores = [float(x[1]) for x in s_fn(unwrapped_model, pad_id, real_pack, clause_id_lists)]

    swap_score_rows: List[List[float]] = []
    for sp in swaps:
        swap_score_rows.append([float(x[1]) for x in s_fn(unwrapped_model, pad_id, sp, clause_id_lists)])

    # Push current media pack into ring buffer for future steps.
    rb.push(nk, media_path, real_pack)

    if not swap_score_rows:
        print(
            f"[heard_rubric] warning: 0 swapped {nk} clips available for {media_path}; "
            "defaulting clauses to heard=True",
            file=sys.stderr, flush=True,
        )

    score_map: Dict[str, Tuple[bool, float, float]] = {}
    for idx, c_txt in enumerate(unique_clauses):
        ll_r = real_scores[idx]
        if swap_score_rows:
            mx_sw = max(row[idx] for row in swap_score_rows)
            heard = bool(ll_r > mx_sw)
        else:
            mx_sw = ll_r
            heard = True
        score_map[c_txt] = (heard, ll_r, mx_sw)

    result: List[List[Dict[str, Any]]] = []
    for cl in rollout_clauses:
        items: List[Dict[str, Any]] = []
        for j, c_txt in enumerate(cl, 1):
            heard, ll_r, mx_sw = score_map[c_txt]
            items.append(
                {
                    "cid": f"C{j}",
                    "text": c_txt,
                    "heard": heard,
                    "ll_real": round(ll_r, 4),
                    "ll_swap_max": round(mx_sw, 4),
                    "margin": round(ll_r - mx_sw, 4),
                }
            )
        result.append(items)
    return result


# --- Tag shuffling (for Gate-2 control arm) ----------------------------------

def derange_clause_tags(
    rollouts_tagged: Sequence[Sequence[Dict[str, Any]]],
    rng: Optional[random.Random] = None,
) -> List[List[Dict[str, Any]]]:
    """Shuffle binary `heard` labels across all clauses while preserving exact True/False counts.

    Maximizes flips relative to the original labels when both True and False exist.
    """
    r = rng if rng is not None else random.Random(0)
    cloned: List[List[Dict[str, Any]]] = [
        [dict(item) for item in cl] for cl in rollouts_tagged
    ]
    coords: List[Tuple[int, int]] = []
    vals: List[bool] = []
    for i, cl in enumerate(cloned):
        for j, item in enumerate(cl):
            coords.append((i, j))
            vals.append(bool(item.get("heard", True)))
    n = len(vals)
    if n <= 1:
        return cloned

    n_true = sum(vals)
    n_false = n - n_true
    if n_true == 0 or n_false == 0:
        return cloned

    # Flip as many positions as possible while preserving exact counts:
    # if k = min(n_true, n_false), swap k True indices with k False indices.
    true_idxs = [idx for idx, v in enumerate(vals) if v]
    false_idxs = [idx for idx, v in enumerate(vals) if not v]
    r.shuffle(true_idxs)
    r.shuffle(false_idxs)
    k = min(len(true_idxs), len(false_idxs))
    new_vals = list(vals)
    for t_i, f_i in zip(true_idxs[:k], false_idxs[:k]):
        new_vals[t_i] = False
        new_vals[f_i] = True
    # Also permute any remaining unflipped positions with already-assigned matching labels?
    # No — swapping opposite labels strictly maximizes inversions at 2*k (theoretical max!).
    for (i, j), nv in zip(coords, new_vals):
        cloned[i][j]["heard"] = bool(nv)
    return cloned


# --- Step 3: Single-call Judge prompt, verbatim quote verifier & scorer ------

def build_heard_rubric_messages(
    question: str,
    completions_8: Sequence[str],
    rollouts_tagged: Optional[Sequence[Sequence[Dict[str, Any]]]],
    media_parts: Sequence[Dict[str, Any]],
    max_neg: int = 3,
    gt_text: str = "",
    kind: str = "audio",
    tag_mode: str = "true",
) -> List[Dict[str, Any]]:
    """Build single-call Judge messages enforcing the single principle:
    'Mishearing is allowed, but saying what wasn't heard is forbidden.'

    tag_mode:
      - "true" / "shuffled": include binary [HEARD]/[NOT_HEARD] (or [SEEN]/[PERCEIVED]) clause tags.
      - "none": clean no-tag baseline (no tag labels and no tag instructions).
    """
    nk = _normalize_kind(kind)
    w = JUDGE_WORDS[nk]
    pos_tag, neg_tag = MODALITY_TAG_PAIRS[nk]
    use_tags = tag_mode in ("true", "shuffled") and bool(rollouts_tagged)
    eff_max_neg = max(0, int(max_neg))

    if use_tags:
        tag_policy = (
            f"\n## Core Single Principle (READ CAREFULLY)\n"
            f"\"Mishearing is allowed, but claiming what wasn't perceived is forbidden.\"\n\n"
            f"Each reasoning clause is annotated with a binary reference tag from the student's "
            f"question-free internal perception check: `[{pos_tag}]` or `[{neg_tag}]`.\n"
            f"These tags are **diagnostic reference only** — NEVER mention tags, `[{pos_tag}]`, "
            f"`[{neg_tag}]`, or clause IDs inside any rubric criterion.\n\n"
            f"1. **Forgive `[{pos_tag}]` claims (mishearing is allowed)**: If a clause is tagged "
            f"`[{pos_tag}]`, the student genuinely reacted to a signal in the {w['noun']}. Even if "
            f"the student misidentified or misheard an ambiguous cue (e.g., mistaking a tram for a "
            f"train, or hearing an animal call differently from you), **DO NOT write a negative "
            f"rubric against `[{pos_tag}]` content**.\n"
            f"2. **Only penalize `[{neg_tag}]` + absent fabrications**: Write a negative rubric "
            f"(0 to {eff_max_neg}, at most {eff_max_neg}) **ONLY** for an **affirmative perceptual "
            f"claim** (asserting that a specific sound, spoken word, speaker, or visual object/event "
            f"is present) that is tagged `[{neg_tag}]` **AND** is genuinely absent from the attached "
            f"{w['noun']}.\n"
            f"3. **Exemptions — NEVER write a negative rubric against**:\n"
            f"   - any `[{pos_tag}]` claim;\n"
            f"   - negative / exclusion statements (e.g., \"there is no gunshot\", \"shooting is not heard\");\n"
            f"   - pure option-deduction or conclusion sentences (e.g., \"therefore the answer is A\").\n"
            f"4. If no rollout makes a `[{neg_tag}]` fabricated affirmative claim absent from the "
            f"{w['noun']}, return `\"negative_rubrics\": []`.\n"
        )
    else:
        tag_policy = (
            f"\n## Core Single Principle (READ CAREFULLY)\n"
            f"Write negative rubrics (0 to {eff_max_neg}, at most {eff_max_neg}) **ONLY** for "
            f"**affirmative perceptual claims** (asserting that a specific sound, spoken word, "
            f"speaker, or visual object/event is present) that are genuinely **absent** from the "
            f"attached {w['noun']}.\n"
            f"**Exemptions — NEVER write a negative rubric against**:\n"
            f"   - negative / exclusion statements (e.g., \"there is no gunshot\", \"shooting is not heard\");\n"
            f"   - pure option-deduction or conclusion sentences (e.g., \"therefore the answer is A\").\n"
            f"If no rollout makes a fabricated affirmative claim absent from the {w['noun']}, "
            f"return `\"negative_rubrics\": []`.\n"
        )

    system_prompt = (
        f"You are an expert multimodal fabrication auditor evaluating {len(completions_8)} "
        f"candidate reasoning traces (T1..T{len(completions_8)}) on {w['item']}. "
        f"{w['perceive']} carefully before judging.\n"
        f"{tag_policy}\n"
        f"## Verbatim Quote Verification Rule\n"
        f"For every negative rubric you write, `violations` must list ONLY the rollouts that "
        f"actively make that forbidden fabricated claim, mapping each violating rollout ID "
        f"(\"T1\"..\"T{len(completions_8)}\") to an **exact contiguous verbatim substring** "
        f"(3-25 words, copied character-for-character from that rollout, NO ellipses `...`). "
        f"Programmatic code will verify every quote against the rollout text; unverified quotes "
        f"are discarded.\n\n"
        f"## Fixed Evidence-Support Check\n"
        f"Also list in `no_supporting_evidence_violations` any rollout IDs (\"T1\"..\"T{len(completions_8)}\") "
        f"that fail to state ANY concrete perceptual cue from the {w['noun']} (sound, speech, acoustic "
        f"property, or visual detail) to support their answer (e.g., empty reasoning or pure guessing).\n\n"
        f"## Required Output (strict JSON only, no markdown fences)\n"
        f"{{\"negative_rubrics\": ["
        f"{{\"id\": \"N1\", \"criterion\": \"Do not claim that <specific absent sound/cue> is present.\", "
        f"\"violations\": {{\"T2\": \"<exact verbatim quote from T2>\"}}}}], "
        f"\"no_supporting_evidence_violations\": [\"T7\"]}}"
    )

    gt_norm = str(gt_text or "").strip().upper()
    response_blocks: List[str] = []
    for idx, comp in enumerate(completions_8):
        tid = f"T{idx + 1}"
        ans = _extract_answer_text(comp).upper()
        if gt_norm and ans:
            status = "CORRECT" if ans == gt_norm else f"WRONG (chose {ans})"
        elif gt_norm and not ans:
            status = "WRONG (no parseable answer)"
        else:
            status = ""
        header = f"--- {tid} [answer: {ans or '?'}" + (f" -> {status}] ---" if status else "] ---")

        clauses = (
            rollouts_tagged[idx]
            if (rollouts_tagged is not None and idx < len(rollouts_tagged))
            else None
        )
        if not clauses:
            think_body = extract_think_body(comp)
            clauses_split = split_reasoning_clauses(think_body)
            if not clauses_split:
                body = "(empty reasoning)"
            else:
                body = "\n".join(f"  C{j}: {c}" for j, c in enumerate(clauses_split, 1))
        else:
            lines = []
            for j, item in enumerate(clauses, 1):
                cid = item.get("cid") or f"C{j}"
                c_txt = item.get("text", "")
                if use_tags:
                    lbl = pos_tag if item.get("heard") else neg_tag
                    lines.append(f"  {cid} [{lbl}]: {c_txt}")
                else:
                    lines.append(f"  {cid}: {c_txt}")
            body = "\n".join(lines) if lines else "(empty reasoning)"
        response_blocks.append(f"{header}\n{body}")

    gt_section = f"## Ground-Truth Answer\n{gt_norm}\n\n" if gt_norm else ""
    user_text = (
        f"## Question\n{question}\n\n"
        f"{gt_section}"
        f"## Candidate Reasoning Traces ({len(completions_8)} rollouts)\n"
        + "\n\n".join(response_blocks)
        + f"\n\nReturn ONLY the strict JSON object with at most {eff_max_neg} negative_rubrics "
        f"and `no_supporting_evidence_violations`."
    )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": [*media_parts, {"type": "text", "text": user_text}]},
    ]


def _normalize_for_quote(text: str) -> str:
    s = str(text or "")
    s = (
        s.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2014", "-")
        .replace("\u2013", "-")
    )
    s = s.strip().strip('"\'`').strip()
    s = re.sub(r"\s+", " ", s)
    return s.lower()


def _is_valid_quote_segment(seg: str) -> bool:
    if not seg:
        return False
    cjk_n = len(_CJK_RE.findall(seg))
    if cjk_n > 0:
        return _unit_token_count(seg) >= 3
    words = [w for w in seg.split() if any(ch.isalnum() for ch in w)]
    return len(seg) >= 6 and len(words) >= 2


def verify_verbatim_quote(quote: str, rollout_text: str) -> bool:
    """Verify that `quote` is a real verbatim substring of `rollout_text`.

    - Normalizes Unicode quotes/dashes, case, and repeated whitespace.
    - Requires >= 6 chars & >= 2 words (or >= 3 tokens for CJK).
    - If ellipses (`...` / `…`) appear, requires valid segments to occur in order.
    """
    nq = _normalize_for_quote(quote)
    nr = _normalize_for_quote(rollout_text)
    if not nq or not nr:
        return False

    if "..." in nq or "…" in nq:
        segs = [s.strip().strip('"\'`').strip() for s in _ELLIPSIS_SPLIT_RE.split(nq)]
        valid_segs = [s for s in segs if _is_valid_quote_segment(s)]
        if not valid_segs:
            return False
        pos = 0
        for seg in valid_segs:
            found = nr.find(seg, pos)
            if found < 0:
                return False
            pos = found + len(seg)
        return True

    if not _is_valid_quote_segment(nq):
        return False
    return nq in nr


def has_heard_tag_leakage(criterion: str) -> bool:
    """Return True if a Judge-written rubric leaks internal tag names/terminology."""
    return bool(_TAG_LEAKAGE_RE.search(str(criterion or "")))


def _quote_clause_overlap(
    quote: str,
    clauses: Optional[Sequence[Dict[str, Any]]],
) -> str:
    """Classify which clause tag a verified quote came from (diagnostic only).

    Returns 'heard', 'unheard', 'mixed', or 'unknown'. Never alters reward score.
    """
    if not clauses:
        return "unknown"
    nq = _normalize_for_quote(quote)
    if not nq:
        return "unknown"
    # Direct substring match against individual clauses first.
    hit_heard = False
    hit_unheard = False
    for item in clauses:
        nc = _normalize_for_quote(item.get("text", ""))
        if not nc:
            continue
        if nq in nc or (len(nc) >= 8 and nc in nq):
            if item.get("heard"):
                hit_heard = True
            else:
                hit_unheard = True
    if hit_heard and hit_unheard:
        return "mixed"
    if hit_heard:
        return "heard"
    if hit_unheard:
        return "unheard"
    # Fallback: token overlap against clauses (handles quotes spanning punctuation).
    q_words = set(re.findall(r"[a-z0-9]+", nq))
    if not q_words:
        return "unknown"
    best_ov = 0.0
    best_heard: Optional[bool] = None
    for item in clauses:
        c_words = set(re.findall(r"[a-z0-9]+", _normalize_for_quote(item.get("text", ""))))
        if not c_words:
            continue
        ov = len(q_words & c_words) / float(len(q_words))
        if ov > best_ov:
            best_ov = ov
            best_heard = bool(item.get("heard"))
    if best_ov >= 0.5 and best_heard is not None:
        return "heard" if best_heard else "unheard"
    return "unknown"


def _parse_rollout_index(key: Any, n_rollouts: int) -> Optional[int]:
    m = re.fullmatch(r"\s*[Tt](\d+)\s*", str(key or ""))
    if not m:
        return None
    idx = int(m.group(1)) - 1
    return idx if 0 <= idx < n_rollouts else None


def evaluate_heard_rubric_response(
    parsed_json: Dict[str, Any],
    completions_8: Sequence[str],
    rollouts_tagged: Optional[Sequence[Sequence[Dict[str, Any]]]] = None,
    max_neg: int = 3,
) -> Dict[str, Any]:
    """Verify Judge quotes programmatically and compute per-rollout violation ratios.

    Formula:
        denom = 1 + len(active_neg_rubrics)          # always in [1, 1 + max_neg]
        viol_ratio[r] = (f1_viol[r] + sum(neg_r)) / denom
    """
    n_rollouts = len(completions_8)
    think_bodies = [extract_think_body(c) for c in completions_8]
    raw_no_answer = [
        _STRAY_TAG_RE.sub(" ", _ANSWER_BLOCK_RE.sub(" ", str(c or ""))).strip()
        for c in completions_8
    ]

    # Fixed rubric F1: empty/near-empty reasoning OR flagged by Judge.
    f1_viol = [1 if len(tb.strip()) < 5 else 0 for tb in think_bodies]
    f1_raw = parsed_json.get("no_supporting_evidence_violations", [])
    if isinstance(f1_raw, list):
        for entry in f1_raw:
            ri = _parse_rollout_index(entry, n_rollouts)
            if ri is not None:
                f1_viol[ri] = 1

    raw_negs = parsed_json.get("negative_rubrics", [])
    if not isinstance(raw_negs, list):
        raw_negs = []

    active_neg_rubrics: List[Dict[str, Any]] = []
    dropped_leak_count = 0
    dropped_unverified_rubric_count = 0
    quote_total_claims = 0
    quote_verified_claims = 0
    verified_quotes_on_heard = 0
    verified_quotes_on_unheard = 0
    verified_quotes_mixed = 0
    verified_quotes_unknown = 0

    for item in raw_negs[: max(0, int(max_neg))]:
        if not isinstance(item, dict):
            continue
        criterion = str(item.get("criterion") or item.get("description") or "").strip()
        if not criterion:
            continue
        if has_heard_tag_leakage(criterion):
            dropped_leak_count += 1
            continue

        viols_raw = item.get("violations", {})
        if not isinstance(viols_raw, dict):
            viols_raw = {}

        verified_bits = [0] * n_rollouts
        verified_quotes: Dict[str, str] = {}
        rejected_quotes: Dict[str, str] = {}

        for tk, quote in viols_raw.items():
            ri = _parse_rollout_index(tk, n_rollouts)
            if ri is None:
                continue
            q_str = str(quote or "").strip()
            quote_total_claims += 1
            ok = verify_verbatim_quote(q_str, think_bodies[ri]) or verify_verbatim_quote(
                q_str, raw_no_answer[ri]
            )
            if ok:
                quote_verified_claims += 1
                verified_bits[ri] = 1
                verified_quotes[f"T{ri + 1}"] = q_str
                cl_i = (
                    rollouts_tagged[ri]
                    if (rollouts_tagged is not None and ri < len(rollouts_tagged))
                    else None
                )
                ov = _quote_clause_overlap(q_str, cl_i)
                if ov == "heard":
                    verified_quotes_on_heard += 1
                elif ov == "unheard":
                    verified_quotes_on_unheard += 1
                elif ov == "mixed":
                    verified_quotes_mixed += 1
                else:
                    verified_quotes_unknown += 1
            else:
                rejected_quotes[f"T{ri + 1}"] = q_str

        if sum(verified_bits) > 0:
            active_neg_rubrics.append(
                {
                    "id": str(item.get("id") or f"N{len(active_neg_rubrics) + 1}"),
                    "criterion": criterion,
                    "verified_bits": verified_bits,
                    "verified_quotes": verified_quotes,
                    "rejected_quotes": rejected_quotes,
                }
            )
        else:
            dropped_unverified_rubric_count += 1

    denom = 1 + len(active_neg_rubrics)
    viol_counts = [
        f1_viol[r] + sum(nr["verified_bits"][r] for nr in active_neg_rubrics)
        for r in range(n_rollouts)
    ]
    viol_ratios = [vc / float(denom) for vc in viol_counts]

    return {
        "viol_ratios": viol_ratios,
        "viol_counts": viol_counts,
        "denom": denom,
        "f1_viol": f1_viol,
        "active_neg_rubrics": active_neg_rubrics,
        "dropped_leak_count": dropped_leak_count,
        "dropped_unverified_rubric_count": dropped_unverified_rubric_count,
        "quote_total_claims": quote_total_claims,
        "quote_verified_claims": quote_verified_claims,
        "verified_quotes_on_heard": verified_quotes_on_heard,
        "verified_quotes_on_unheard": verified_quotes_on_unheard,
        "verified_quotes_mixed": verified_quotes_mixed,
        "verified_quotes_unknown": verified_quotes_unknown,
    }


def _call_heard_judge(
    messages: List[Dict[str, Any]],
    model: str,
    reasoning_effort: Optional[str],
    max_retries: int = 4,
) -> Tuple[Optional[Dict[str, Any]], str]:
    client = _get_client()
    limit, start = 1.5 * _rr.JUDGE_TIMEOUT, time.monotonic()
    temps = (0.0, 0.2, 0.4, 0.6)
    last_err = ""
    for attempt in range(max_retries):
        temp = temps[min(attempt, len(temps) - 1)]
        extra_kwargs = _create_kwargs(reasoning_effort, temperature=temp)
        finish_reason = None
        raw_txt = ""
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                timeout=limit,
                **extra_kwargs,
            )
            choice = resp.choices[0]
            finish_reason = getattr(choice, "finish_reason", None)
            raw_txt = choice.message.content or ""
            data = _parse_json_response(raw_txt)
            if data is None:
                raise ValueError("unparseable JSON response")
            if not isinstance(data.get("negative_rubrics", []), list):
                raise ValueError("negative_rubrics is not a list")
            if not isinstance(data.get("no_supporting_evidence_violations", []), list):
                raise ValueError("no_supporting_evidence_violations is not a list")
            return data, ""
        except Exception as e:
            waited = time.monotonic() - start
            last_err = str(e)[:200]
            tail = raw_txt[-120:].replace("\n", "\\n")
            print(
                f"[heard_rubric] attempt={attempt + 1}/{max_retries} "
                f"finish_reason={finish_reason} len={len(raw_txt)} waited={waited:.0f}s "
                f"err={last_err[:120]} tail={tail!r}",
                file=sys.stderr, flush=True,
            )
            if attempt + 1 == max_retries or waited > limit - 1:
                break
            if any(k in last_err for k in ("429", "503", "UNAVAILABLE", "RESOURCE_EXHAUSTED")):
                time.sleep(min(30, 2 * (2 ** attempt)))
                continue
            time.sleep(2)
    return None, last_err or "judge_failed"


def _judge_one_prompt(
    sample_id: str,
    question: str,
    media_path: str,
    completions_8: List[str],
    rollouts_tagged: Optional[List[List[Dict[str, Any]]]],
    model: str,
    reasoning_effort: Optional[str],
    max_neg: int,
    output_dir: Optional[str],
    step: int,
    gt_text: str = "",
    kind: str = "audio",
    tag_mode: str = "true",
) -> Optional[Dict[str, Any]]:
    clean_path = _clean_media_path(media_path)
    if not clean_path or not Path(clean_path).exists():
        _log_heard(output_dir, {
            "step": step, "sample_id": sample_id, "fallback": "media_missing",
            "media_path": media_path,
        })
        return None
    try:
        media_parts = _media_parts(clean_path, kind)
    except Exception as e:
        _log_heard(output_dir, {
            "step": step, "sample_id": sample_id, "fallback": "media_encode_failed",
            "error": str(e)[:200],
        })
        return None

    messages = build_heard_rubric_messages(
        question=question,
        completions_8=completions_8,
        rollouts_tagged=rollouts_tagged,
        media_parts=media_parts,
        max_neg=max_neg,
        gt_text=gt_text,
        kind=kind,
        tag_mode=tag_mode,
    )
    parsed, err = _call_heard_judge(messages, model, reasoning_effort)
    if parsed is None:
        _log_heard(output_dir, {
            "step": step, "sample_id": sample_id, "fallback": "judge_failed",
            "error": err,
        })
        return None

    ev = evaluate_heard_rubric_response(
        parsed_json=parsed,
        completions_8=completions_8,
        rollouts_tagged=rollouts_tagged,
        max_neg=max_neg,
    )
    record = {
        "step": step,
        "sample_id": sample_id,
        "kind": kind,
        "tag_mode": tag_mode,
        "n_active_neg": len(ev["active_neg_rubrics"]),
        "denom": ev["denom"],
        "f1_viol": ev["f1_viol"],
        "viol_ratios": [round(x, 4) for x in ev["viol_ratios"]],
        "active_neg_rubrics": ev["active_neg_rubrics"],
        "dropped_leak_count": ev["dropped_leak_count"],
        "dropped_unverified_rubric_count": ev["dropped_unverified_rubric_count"],
        "quote_total_claims": ev["quote_total_claims"],
        "quote_verified_claims": ev["quote_verified_claims"],
        "verified_quotes_on_heard": ev["verified_quotes_on_heard"],
        "verified_quotes_on_unheard": ev["verified_quotes_on_unheard"],
    }
    if rollouts_tagged:
        n_cl = sum(len(cl) for cl in rollouts_tagged)
        n_hd = sum(1 for cl in rollouts_tagged for it in cl if it.get("heard"))
        record["clause_count"] = n_cl
        record["heard_clause_count"] = n_hd
    _log_heard(output_dir, record)
    return ev


def heard_rubric_reward(
    completions: List[List[Dict[str, str]]],
    kwargs_list: List[Dict[str, Any]],
    ref_generate=None,
    log_dir=None,
    reward_weight: float = 0.5,
    rubric_judge_model: str = "gemini-2.5-flash",
    rubric_workers: int = 8,
    rubric_judge_reasoning: Optional[str] = None,
    max_neg: int = 3,
    output_dir: Optional[str] = None,
    tag_mode: str = "true",
    **_,
) -> List[float]:
    """Drop-in GRPO penalty reward in [-reward_weight, 0.0] (no --rubric_path needed)."""
    global _step_counter
    with _step_counter_lock:
        _step_counter += 1
        step = _step_counter

    eff_reasoning = rubric_judge_reasoning
    if eff_reasoning is None and "gemini-3" in rubric_judge_model and "flash" in rubric_judge_model:
        eff_reasoning = "low"

    n_total = len(completions)
    rewards: List[float] = [0.0] * n_total

    groups: Dict[str, List[int]] = {}
    for i, kw in enumerate(kwargs_list):
        sid = kw.get("problem_id")
        if sid is None:
            sid = f"_idx{i}"
        groups.setdefault(str(sid), []).append(i)

    tasks = []
    for sid, idxs in groups.items():
        kw0 = kwargs_list[idxs[0]]
        question = str(kw0.get("problem", ""))
        media_path, kind = _media_of(kw0)
        gt_text = str(kw0.get("answer", "") or "").strip()
        if not gt_text:
            sol = str(kw0.get("solution", "") or "")
            m = _ANSWER_LETTER_RE.search(sol)
            if m:
                gt_text = m.group(1).strip()
        comps = [completions[i][0]["content"] for i in idxs]
        tags_raw = [kwargs_list[i].get("heard_clause_tags") for i in idxs]
        rollouts_tagged = tags_raw if any(t is not None for t in tags_raw) else None
        tasks.append((sid, idxs, question, media_path, kind, comps, rollouts_tagged, gt_text))

    if tasks:
        with ThreadPoolExecutor(max_workers=max(1, int(rubric_workers))) as ex:
            fut_to_meta = {
                ex.submit(
                    _judge_one_prompt,
                    sid, q, mp, comps, tags,
                    rubric_judge_model, eff_reasoning, max_neg,
                    output_dir, step, gt, kind, tag_mode,
                ): (sid, idxs)
                for (sid, idxs, q, mp, kind, comps, tags, gt) in tasks
            }
            for fut in as_completed(fut_to_meta):
                sid, idxs = fut_to_meta[fut]
                try:
                    ev = fut.result()
                except Exception as e:
                    _log_heard(output_dir, {
                        "step": step, "sample_id": sid, "fallback": "exception",
                        "error": str(e)[:200],
                    })
                    ev = None
                if ev is not None and len(ev["viol_ratios"]) == len(idxs):
                    for j, gi in enumerate(idxs):
                        rewards[gi] = -float(reward_weight) * float(ev["viol_ratios"][j])
                else:
                    for gi in idxs:
                        rewards[gi] = 0.0

    return rewards
