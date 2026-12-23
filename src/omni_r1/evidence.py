"""Evidence cards from a model's own attention (the EvidenceResolver of the
teacher-rubric design, see omni_r1.teacher_rubric).

Policy cards (training, `--policy_evidence`) show where the policy being trained
looked: after each generation step the trainer runs the policy once more on every
rollout and builds that rollout's cards from E = A_mm · A_mr, r = question + the
rollout's own reasoning. Offline cards (scripts/build_evidence_cards.py) come from
a frozen model with r = the question alone. Steps:

  1. token metadata: LLM media token -> merged-grid cell / normalized bbox / time;
  2. E = A_mm · A_mr: media->r attention of selected layers / heads (post-RoPE,
     GQA-aware) composed with one media->media hop, as in the design document;
     cf. AKI's modality-mutual attention (Wang et al., "Seeing is Understanding",
     ICML 2026), where media tokens attend to the later text. Optionally the
     frozen model itself runs under the MMA mask;
  3. attention sinks (massive hidden-state norm) removed;
  4. image regions / video segments / audio segments -> EvidenceCard with
     mass / peak / entropy / head_agreement / confidence, NMS, top max_cards;
  5. offline: crops / frames / audio clips saved for the teacher (design:
     use_raw_clip); policy cards are cut from the media when they are judged.

Only `attention_evidence` and `QKRecorder` need torch; the rest is plain Python.
"""
from __future__ import annotations

import math
import os
import statistics
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

DEFAULT_RESOLVER = {
    "top_k": 10,         # hottest tokens per image / video segment / audio clip
    "top_t": 3,          # hottest temporal indices per video
    "min_mass": 0.03,    # drop cards with less attention mass
    "nms_iou": 0.5,
    "audio_gap": 0.1,    # merge audio segments closer than this (s)
    "audio_pad": 0.2,    # context added around audio segments (s)
    "context": 1,        # merged-grid cells of context around image / video boxes
    "max_cards": 5,
    "sink_factor": 8.0,  # hidden-state norm > factor * median -> attention sink
}


@dataclass
class TokenMeta:
    token_index: int                       # position in input_ids
    modality: str                          # media label; resolver accepts custom modalities
    item: int                              # which image / video / audio of the prompt
    t: int = 0                             # merged (LLM-token) grid cell
    h: int = 0
    w: int = 0
    grid: Tuple[int, int, int] = (1, 1, 1)
    bbox_norm: Optional[Tuple[float, float, float, float]] = None
    start: Optional[float] = None          # seconds (video frame pair / audio token)
    end: Optional[float] = None


@dataclass
class EvidenceCard:
    card_id: str
    modality: str                          # media label; resolver accepts custom modalities
    anchor: dict                           # item + bbox_norm and / or start / end
    content: dict = field(default_factory=dict)     # crop / frame / clip paths, description
    score: dict = field(default_factory=dict)       # mass / peak / entropy / head_agreement / confidence
    provenance: dict = field(default_factory=dict)  # layers / heads / token_indices


# --- 1. token metadata ---------------------------------------------------------

def _locate(n: int, sizes: Sequence[float]) -> Tuple[int, int]:
    """(item, index within item) of the n-th token of a modality."""
    for item, size in enumerate(sizes):
        if n < size:
            return item, n
        n -= size
    raise ValueError("more media tokens than the grids / counts describe")


def build_token_meta(input_ids, token_ids: Dict[str, int], image_grid_thw=(), video_grid_thw=(),
                     video_fps=(), merge: int = 2, temporal_patch: int = 2,
                     audio_rate: float = 25.0, audio_token_counts=()) -> List[TokenMeta]:
    """TokenMeta for every media token of one prompt, in input order.

    grid_thw rows are in 14-px patch units, so an image / video has
    t * (h / merge) * (w / merge) LLM tokens in raster order on the merged grid
    (bbox_norm is relative to that grid, i.e. to the whole image / frame). A video
    token covers `temporal_patch` sampled frames; an audio token 1 / audio_rate s.
    """
    kind = {int(v): k for k, v in token_ids.items()}
    grids = {"image": [tuple(map(int, g)) for g in image_grid_thw],
             "video": [tuple(map(int, g)) for g in video_grid_thw]}
    seen = {"image": 0, "video": 0, "audio": 0}
    metas = []
    for pos, tid in enumerate(input_ids):
        m = kind.get(int(tid))
        if m is None:
            continue
        n, seen[m] = seen[m], seen[m] + 1
        if m == "audio":
            item, idx = _locate(n, list(audio_token_counts) or [math.inf])
            metas.append(TokenMeta(pos, m, item, start=idx / audio_rate, end=(idx + 1) / audio_rate))
            continue
        item, idx = _locate(n, [t * (h // merge) * (w // merge) for t, h, w in grids[m]])
        t, h, w = grids[m][item]
        gh, gw = h // merge, w // merge
        ti, rem = divmod(idx, gh * gw)
        hi, wi = divmod(rem, gw)
        meta = TokenMeta(pos, m, item, ti, hi, wi, (t, gh, gw),
                         (wi / gw, hi / gh, (wi + 1) / gw, (hi + 1) / gh))
        if m == "video":
            fps = float(video_fps[item]) if item < len(video_fps) and video_fps[item] else 2.0
            meta.start, meta.end = ti * temporal_patch / fps, (ti + 1) * temporal_patch / fps
        metas.append(meta)
    return metas


def audio_token_counts(feature_lengths) -> List[int]:
    """LLM audio tokens per clip from its mel-frame count (feature_attention_mask.sum(-1)),
    as the Qwen2.5-Omni processor computes them."""
    return [((int(x) - 1) // 2 + 1 - 2) // 2 + 1 for x in feature_lengths]


def reasoning_span(pieces: Sequence[str]) -> Tuple[int, int]:
    """[start, end) token indices of a completion's reasoning, given the decoded text
    of each of its tokens: the inside of <think> ... </think>; without </think> (a
    truncated rollout) it runs up to <answer> or the end. Tags may span tokens."""
    text = "".join(pieces)
    i = text.find("<think>")
    lo = i + len("<think>") if i >= 0 else 0
    hi = text.find("</think>", lo)
    if hi < 0:
        hi = text.find("<answer>", lo)
    if hi < 0:
        hi = len(text)
    toks, pos = [], 0
    for n, p in enumerate(pieces):
        if pos < hi and pos + len(p) > lo:
            toks.append(n)
        pos += len(p)
    return (toks[0], toks[-1] + 1) if toks else (0, 0)


def question_positions(input_ids, question_ids, media_positions, end_id) -> List[int]:
    """Positions of the question tokens in the prompt.

    The separately tokenized question is matched inside the prompt (its first and
    last tokens may merge with the template, so the inner run is matched); else
    falls back to the text after the last media token, up to `end_id` (<|im_end|>).
    """
    ids = [int(x) for x in input_ids]
    inner = [int(x) for x in question_ids][1:-1]
    if len(inner) >= 2:
        for i in range(len(ids) - len(inner) + 1):
            if ids[i:i + len(inner)] == inner:
                return list(range(i - 1 if i > 0 else i, min(i + len(inner) + 1, len(ids))))
    start = (max(media_positions) + 1) if media_positions else 0
    end = next((i for i in range(start, len(ids)) if ids[i] == end_id), len(ids))
    return list(range(start, end))


# --- 2. attention evidence (torch) ------------------------------------------------

class StopForward(Exception):
    """Raised by QKRecorder(stop_early=True) once its last layer is recorded."""


class QKRecorder:
    """Records post-RoPE query / key states and the residual stream of selected
    decoder layers during one forward pass of the model.

    Q / K are recomputed from the attention module's own inputs, so the result
    matches the model's real attention whatever kernel (eager / sdpa / flash) runs.
    The residual stream (decoder-layer input, before RMSNorm) keeps the massive
    activations that identify attention-sink tokens.

    By default batch row 0: qk[layer] = (q [H, L, d], k [H_kv, L, d]), hidden[layer]
    = [L, D]. all_rows=True keeps every row, qk[layer] = (q [B, H, L, d],
    k [B, H_kv, L, d]), and only the residual norms, norms[layer] = [B, L].
    stop_early=True raises StopForward after the last selected layer, skipping the
    rest of the network and the logits; the caller catches it.
    """

    def __init__(self, model, layers: Sequence[int], all_rows: bool = False, stop_early: bool = False):
        self.layers = set(int(x) for x in layers)
        self.all_rows, self.stop_early = all_rows, stop_early
        self.qk: Dict[int, Tuple[Any, Any]] = {}
        self.hidden: Dict[int, Any] = {}
        self.norms: Dict[int, Any] = {}
        self._mods = [m for m in model.modules()
                      if hasattr(m, "q_proj") and hasattr(m, "rope_scaling")
                      and getattr(m, "layer_idx", None) in self.layers]
        if len(self._mods) != len(self.layers):
            raise ValueError(f"found {len(self._mods)} attention modules for layers {sorted(self.layers)}")
        self._blocks = [m for m in model.modules() if any(getattr(m, "self_attn", None) is a for a in self._mods)]
        self._handles = []

    def __enter__(self):
        self.clear()
        self._handles = [m.register_forward_pre_hook(self._hook, with_kwargs=True) for m in self._mods]
        self._handles += [m.register_forward_pre_hook(self._resid_hook, with_kwargs=True) for m in self._blocks]
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles = []

    def clear(self):
        self.qk.clear()
        self.hidden.clear()
        self.norms.clear()

    def _hook(self, module, args, kwargs):
        import torch

        hs = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
        cos, sin = kwargs["position_embeddings"]                  # [3, B, L, d]
        rope = sys.modules[type(module).__module__].apply_multimodal_rotary_pos_emb
        with torch.no_grad():
            if not self.all_rows:
                hs, cos, sin = hs[:1], cos[:, :1], sin[:, :1]
            B, L = hs.shape[:2]
            q = module.q_proj(hs).view(B, L, -1, module.head_dim).transpose(1, 2)
            k = module.k_proj(hs).view(B, L, -1, module.head_dim).transpose(1, 2)
            q, k = rope(q, k, cos, sin, module.rope_scaling["mrope_section"])
            self.qk[module.layer_idx] = (q, k) if self.all_rows else (q[0], k[0])
        if self.stop_early and module.layer_idx == max(self.layers):
            raise StopForward

    def _resid_hook(self, module, args, kwargs):
        hs = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
        if self.all_rows:
            self.norms[module.self_attn.layer_idx] = hs.detach().float().norm(dim=-1)   # [B, L]
        else:
            self.hidden[module.self_attn.layer_idx] = hs[0].detach()   # [L, D]


def mma_attention_mask(seq_len: int, media_pos, question_pos, dtype=None, device=None):
    """Additive 4D mask of AKI's modality-mutual attention (Eq. 5): causal, plus every
    media token attends to every question token. Shape [1, 1, L, L], 0 = attend,
    dtype-min = blocked; the Qwen2.5-Omni thinker uses a 4D mask as-is (eager / sdpa)."""
    import torch

    dtype = dtype or torch.float32
    allowed = torch.ones(seq_len, seq_len, dtype=torch.bool, device=device).tril()
    m = torch.as_tensor(list(media_pos), dtype=torch.long, device=device)
    q = torch.as_tensor(list(question_pos), dtype=torch.long, device=device)
    if len(m) and len(q):
        allowed[m[:, None], q[None, :]] = True
    mask = torch.zeros(seq_len, seq_len, dtype=dtype, device=device)
    return mask.masked_fill(~allowed, torch.finfo(dtype).min)[None, None]


def attention_evidence(layers_qk, r_pos, m_pos, heads=None, norm: str = "block"):
    """Evidence weights over media tokens, E = A_mm · A_mr.

    r_pos: positions of the text the media is read against. Policy cards use the
    question plus the rollout's own reasoning tokens, so each rollout gets its own
    E; offline cards use the question alone (A_mr = A_mq).
    layers_qk: [(q [H, L, d], k [H_kv, L, d])] post-RoPE for one sequence, recorded
    from the model's forward pass (plain, or under the MMA mask).
      norm="block" (design document §6): A_mm = softmax(Q_M K_M^T / sqrt d) over media
        keys, A_mr = softmax(Q_M K_R^T / sqrt d) over the r keys,
        weight_i = max_j E_ij.
      norm="joint" (AKI): one softmax per media query over every key the MMA mask
        exposes (keys at or before it plus all r keys); A_mm / A_mr are its
        media / r slices, and weight_i = Σ_j E_ij is the 2-hop attention mass
        media token i sends to r.
    E is averaged over layers / heads before the reduction. Returns (weights [n_m]
    summing to 1, per-(layer, head) weights [L*H][n_m]) as Python lists.
    """
    import torch

    def reduce(e):
        return e.sum(-1) if norm == "joint" else e.max(-1).values

    e_sum, n, per_head = 0.0, 0, []
    for q, k in layers_qk:
        H, L, d = q.shape
        hs = list(heads) if heads else list(range(H))
        rep = H // k.shape[0]                                 # GQA: query head h reads kv head h // rep
        q = q[hs].float()
        k = k[[h // rep for h in hs]].float()
        mp = torch.as_tensor(m_pos, device=q.device)
        rp = torch.as_tensor(r_pos, device=q.device)
        qm = q[:, mp]                                         # media queries [h, n_m, d]
        if norm == "joint":
            visible = torch.arange(L, device=q.device)[None, :] <= mp[:, None]
            visible[:, rp] = True                             # MMA: media tokens see the r text
            s = (qm @ k.transpose(-1, -2) / math.sqrt(d)).masked_fill(~visible, float("-inf"))
            a = torch.softmax(s, dim=-1)                      # [h, n_m, L]
            e = a[:, :, mp] @ a[:, :, rp]                     # [h, n_m, n_r]
        else:
            a_mm = torch.softmax(qm @ k[:, mp].transpose(-1, -2) / math.sqrt(d), dim=-1)
            a_mr = torch.softmax(qm @ k[:, rp].transpose(-1, -2) / math.sqrt(d), dim=-1)
            e = a_mm @ a_mr                                   # [h, n_m, n_r]
        per_head.append(reduce(e))
        e_sum, n = e_sum + e.sum(0), n + e.shape[0]
    w = reduce(e_sum / n)
    w = w / w.sum().clamp_min(1e-12)
    ph = torch.cat(per_head, 0)
    ph = ph / ph.sum(-1, keepdim=True).clamp_min(1e-12)
    return w.tolist(), ph.tolist()


# --- 3-4. resolver -------------------------------------------------------------------

def _kth(values, k: int) -> float:
    s = sorted(values, reverse=True)
    return s[min(k, len(s)) - 1] if s else 0.0


def _components(values: Dict[Tuple[int, int], float], thr: float) -> List[List[Tuple[int, int]]]:
    """4-connected components of the grid cells whose value is >= thr (and > 0)."""
    hot = {c for c, v in values.items() if v >= thr and v > 0}
    comps = []
    while hot:
        stack, comp = [hot.pop()], []
        while stack:
            h, x = stack.pop()
            comp.append((h, x))
            for nb in ((h + 1, x), (h - 1, x), (h, x + 1), (h, x - 1)):
                if nb in hot:
                    hot.remove(nb)
                    stack.append(nb)
        comps.append(comp)
    return comps


def _bbox(cells, grid_h: int, grid_w: int, context: int) -> List[float]:
    hs = [h for h, _ in cells]
    ws = [x for _, x in cells]
    h0, h1 = max(min(hs) - context, 0), min(max(hs) + 1 + context, grid_h)
    w0, w1 = max(min(ws) - context, 0), min(max(ws) + 1 + context, grid_w)
    return [round(w0 / grid_w, 4), round(h0 / grid_h, 4), round(w1 / grid_w, 4), round(h1 / grid_h, 4)]


def _stats(vals) -> dict:
    mass = sum(vals)
    p = [v / mass for v in vals if v > 0] if mass > 0 else []
    ent = -sum(x * math.log(x) for x in p) / math.log(len(p)) if len(p) > 1 else 0.0
    return {"mass": round(mass, 5), "peak": round(max(vals, default=0.0), 5), "entropy": round(ent, 4)}


def _card(modality, anchor, w, toks) -> EvidenceCard:
    return EvidenceCard("", modality, anchor, score=_stats([w[i] for i in toks]), provenance={"_idx": toks})


def _temporal_regions(w, metas, idx, cfg, spatial):
    """Aggregate by time interval, select hot intervals, then merge nearby runs."""
    by_span: Dict[Tuple[float, float], List[int]] = {}
    for i in idx:
        by_span.setdefault((metas[i].start, metas[i].end), []).append(i)
    spans = sorted(by_span)
    raw = [sum(w[i] for i in by_span[span]) for span in spans]
    # Time-only evidence uses the existing 3-tap smoothing; spatial evidence
    # already aggregates all cells of each frame interval.
    values = raw if spatial else [
        sum(raw[max(0, j - 1):j + 2]) / len(raw[max(0, j - 1):j + 2])
        for j in range(len(raw))]
    threshold = _kth(values, cfg["top_t"] if spatial else cfg["top_k"])
    gap = 0.0 if spatial else cfg.get("temporal_gap", cfg["audio_gap"])
    pad = 0.0 if spatial else cfg.get("temporal_pad", cfg["audio_pad"])
    runs: List[List[int]] = []
    for j, value in enumerate(values):
        if value < threshold or value <= 0:
            continue
        if runs and spans[j][0] - spans[runs[-1][-1]][1] <= gap + 1e-9:
            runs[-1].append(j)
        else:
            runs.append([j])
    for run in runs:
        toks = [i for span in spans[run[0]:run[-1] + 1] for i in by_span[span]]
        yield toks, {"start": round(max(0.0, spans[run[0]][0] - pad), 3),
                     "end": round(spans[run[-1]][1] + pad, 3)}


def _spatial_regions(w, metas, idx, cfg, temporal):
    """Connected hot cells; temporal segments retain their dominant focus box."""
    cells: Dict[Tuple[int, int], List[int]] = {}
    for i in idx:
        cells.setdefault((metas[i].h, metas[i].w), []).append(i)
    values = {cell: sum(w[i] for i in toks) for cell, toks in cells.items()}
    components = _components(values, _kth(values.values(), cfg["top_k"]))
    if temporal and components:
        components = [max(components, key=lambda cc: sum(values[c] for c in cc))]
    _, gh, gw = metas[idx[0]].grid
    for component in components:
        # A temporal card is scored on the whole segment, even though its box
        # highlights just the dominant spatial focus (existing video behavior).
        toks = idx if temporal else [i for cell in component for i in cells[cell]]
        yield toks, {"bbox_norm": _bbox(component, gh, gw, cfg["context"])}


def _resolve_group(w, metas, idx, cfg, item):
    """Compose time and space selection from metadata, independent of modality."""
    first = metas[idx[0]]
    spatial = first.bbox_norm is not None
    temporal = first.start is not None and first.end is not None
    if not spatial and not temporal:
        raise ValueError("media tokens need spatial coordinates and/or time intervals")
    for i in idx:
        m = metas[i]
        if ((m.bbox_norm is not None) != spatial or
                (m.start is not None) != temporal or (m.end is not None) != temporal):
            raise ValueError("tokens of a media item must share the same coordinate axes")
    regions = _temporal_regions(w, metas, idx, cfg, spatial) if temporal else [(idx, {})]
    for toks, time_anchor in regions:
        focuses = _spatial_regions(w, metas, toks, cfg, temporal) if spatial else [(toks, {})]
        for selected, space_anchor in focuses:
            yield _card(first.modality, {"item": item, **time_anchor, **space_anchor}, w, selected)


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def card_overlap(a: EvidenceCard, b: EvidenceCard) -> float:
    """IoU by anchor geometry: time span when present, otherwise spatial box."""
    if a.modality != b.modality or a.anchor.get("item") != b.anchor.get("item"):
        return 0.0
    if "start" not in a.anchor or "start" not in b.anchor:
        return _iou(a.anchor["bbox_norm"], b.anchor["bbox_norm"])
    s = max(a.anchor["start"], b.anchor["start"])
    e = min(a.anchor["end"], b.anchor["end"])
    union = max(a.anchor["end"], b.anchor["end"]) - min(a.anchor["start"], b.anchor["start"])
    return max(0.0, e - s) / union if union > 0 else 0.0


def resolve_cards(weights, metas: List[TokenMeta], head_weights=None, token_norms=None,
                  cfg: Optional[dict] = None, provenance: Optional[dict] = None) -> List[EvidenceCard]:
    """Media-token weights (aligned with `metas`) -> EvidenceCard[], best first.

    Resolution depends on coordinates, not modality names: bbox_norm enables
    spatial grid selection (h/w/grid); start/end enable temporal selection.
    Both axes compose into temporal segments with a spatial focus. New modalities
    supply the same TokenMeta coordinates without adding a resolver function.
    Time-only selection accepts temporal_gap / temporal_pad; audio_gap / audio_pad
    remain backward-compatible aliases. Spatial-temporal selection uses top_t
    for interval selection and top_k for its focus; time-only uses top_k.
    """
    cfg = {**DEFAULT_RESOLVER, **(cfg or {})}
    w = [float(x) for x in weights]
    sinks = set()
    if token_norms:  # attention sinks: massive-activation media tokens
        med = statistics.median(token_norms)
        sinks = {i for i, n in enumerate(token_norms) if med > 0 and n > cfg["sink_factor"] * med}
    w = [0.0 if i in sinks else x for i, x in enumerate(w)]
    total = sum(w)
    if not metas or total <= 0:
        return []
    w = [x / total for x in w]
    if head_weights and sinks:
        head_weights = [[0.0 if i in sinks else v for i, v in enumerate(hw)] for hw in head_weights]
        head_weights = [[v / s for v in hw] if (s := sum(hw)) > 0 else hw for hw in head_weights]

    groups: Dict[Tuple[str, int], List[int]] = {}
    for i, m in enumerate(metas):
        groups.setdefault((m.modality, m.item), []).append(i)
    cards = [c for (_, item), idx in groups.items() for c in _resolve_group(w, metas, idx, cfg, item)]

    for c in cards:
        toks = c.provenance.pop("_idx")
        share = len(toks) / len(w)
        c.score["head_agreement"] = round(
            sum(1 for hw in head_weights if sum(hw[i] for i in toks) > share) / len(head_weights), 4
        ) if head_weights else 1.0
        c.score["confidence"] = round(c.score["mass"] * c.score["head_agreement"], 5)
        c.provenance = {**(provenance or {}), "token_indices": [metas[i].token_index for i in toks]}

    kept: List[EvidenceCard] = []
    for c in sorted((c for c in cards if c.score["mass"] >= cfg["min_mass"]),
                    key=lambda c: -c.score["confidence"]):
        if all(card_overlap(c, k) < cfg["nms_iou"] for k in kept):
            kept.append(c)
    kept = kept[: cfg["max_cards"]]
    for n, c in enumerate(kept, 1):
        c.card_id = f"E{n}"
    return kept


def rollout_cards(layers_qk, m_pos, q_pos, prompt_length: int, pieces: Sequence[str], metas: List[TokenMeta],
                  token_norms=None, heads=None, norm: str = "block", cfg: Optional[dict] = None) -> List[dict]:
    """Policy cards of one rollout (prompt + completion in one sequence): E = A_mm · A_mr
    with r = the question tokens plus the rollout's reasoning tokens.

    layers_qk / token_norms come from the policy's forward pass on this sequence;
    pieces is the decoded text of each completion token (see reasoning_span).
    Returns JSON-ready cards: card_id / modality / anchor / score, source "policy".
    """
    s, e = reasoning_span(pieces)
    r_pos = list(q_pos) + list(range(prompt_length + s, prompt_length + e))
    weights, head_weights = attention_evidence(layers_qk, r_pos, m_pos, heads, norm)
    cards = resolve_cards(weights, metas, head_weights, token_norms, cfg)
    return [{"card_id": c.card_id, "modality": c.modality, "anchor": c.anchor, "score": c.score,
             "source": "policy"} for c in cards]


# --- 5. describer -------------------------------------------------------------------

def describe_cards(cards: List[EvidenceCard], media: Dict[str, List[str]], out_dir: str,
                   frames_per_card: int = 3, max_side: int = 768,
                   captioner=None, asr=None) -> List[EvidenceCard]:
    """Save a crop / frames / audio clip per card and a short description.

    media: {"image" | "video" | "audio": [path per item]}; an audio-visual video
    lists its own file under "audio". The teacher reads the saved files directly;
    `captioner(path) -> str` and `asr(path) -> str` are optional describer models.
    """
    os.makedirs(out_dir, exist_ok=True)
    for c in cards:
        src = media[c.modality][c.anchor.get("item", 0)]
        base = os.path.join(out_dir, c.card_id)
        a = c.anchor
        if c.modality == "image":
            from PIL import Image

            img = Image.open(src).convert("RGB")
            W, H = img.size
            x0, y0, x1, y1 = a["bbox_norm"]
            box = (int(x0 * W), int(y0 * H), max(int(x1 * W), int(x0 * W) + 1), max(int(y1 * H), int(y0 * H) + 1))
            crop = img.crop(box)
            crop.thumbnail((max_side, max_side))
            c.content["crop_path"] = base + ".jpg"
            crop.save(c.content["crop_path"], quality=90)
            desc = f"image region x={x0:.2f}-{x1:.2f}, y={y0:.2f}-{y1:.2f} (fraction of width / height)"
            path = c.content["crop_path"]
        elif c.modality == "video":
            import cv2

            cap, paths = cv2.VideoCapture(src), []
            for j in range(frames_per_card):
                cap.set(cv2.CAP_PROP_POS_MSEC, 1000.0 * (a["start"] + (a["end"] - a["start"]) * (j + 0.5) / frames_per_card))
                ok, frame = cap.read()
                if not ok:
                    continue
                scale = max_side / max(frame.shape[:2])
                if scale < 1:
                    frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                paths.append(f"{base}_{j}.jpg")
                cv2.imwrite(paths[-1], frame)
            cap.release()
            c.content["frame_paths"] = paths
            x0, y0, x1, y1 = a["bbox_norm"]
            desc = f"video {a['start']:.1f}-{a['end']:.1f}s, focus x={x0:.2f}-{x1:.2f}, y={y0:.2f}-{y1:.2f}"
            path = paths[0] if paths else None
        else:
            import librosa
            import soundfile as sf

            wav, sr = librosa.load(src, sr=16000, offset=a["start"], duration=max(a["end"] - a["start"], 0.05))
            c.content["clip_path"] = base + ".wav"
            sf.write(c.content["clip_path"], wav, sr)
            desc = f"audio {a['start']:.2f}-{a['end']:.2f}s"
            path = c.content["clip_path"]
            if asr is not None:
                c.content["asr"] = asr(path)
        if captioner is not None and path:
            desc += f"; {captioner(path)}"
        c.content["description"] = desc
    return cards
