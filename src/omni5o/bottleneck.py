"""OMNI5O Mid-Layer Audio-Bottleneck Self-Captioning & QK Focus Extraction.

Empirically verified architecture (see OMNI5O README):
  1. Resolve middle perception layer L_mid (~N/3: L9 for 28L 7B, L12 for 36L 3B)
     and QK attention layers L_qk (~[0.25N, 0.33N, 0.67N]: [7,9,19] for 7B).
  2. Extract H_A^(L_mid) and QK cross-attention temporal focus mask S_rho
     (top-35%, k_sink=2) in one early-stopped Student prompt forward.
  3. Decode z_all (P0 full frames), z_focus (P0 top-35% frames), and conditionally
     z_speech (on-demand Speech Probe iff z_all mentions speech/vocals) via the
     frozen reference model f_phi on a question-free muted-waveform carrier.
"""
from __future__ import annotations

import inspect
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from omni5o.evidence import (
    QKRecorder,
    StopForward,
    audio_token_counts,
    build_token_meta,
    question_positions,
    reasoning_span,
)

NEUTRAL_AUDIO_PROMPT_P0 = "Describe the exact sounds, music, or speech heard in 8 to 20 words."
SPEECH_AUDIO_PROMPT = (
    "If speech is present, transcribe key spoken words or phrases and describe "
    "each speaker's tone and emotion in 15 to 25 words."
)

_SPEECH_RE = re.compile(
    r"\b("
    r"speech|speak|speaking|speaks|spoken|talk|talking|talks|"
    r"narrat\w*|sing|singing|sings|song|vocal\w*|voice\w*|"
    r"man|woman|male|female|person|people|speaker\w*|"
    r"conversation|dialogue|words|say|saying"
    r")\b",
    re.IGNORECASE,
)


def resolve_layers(
    num_hidden_layers: int,
    l_mid: Optional[int] = None,
    l_qk: Optional[Sequence[int]] = None,
) -> Tuple[int, List[int]]:
    """Auto-scale (L_mid, L_qk) proportionally to model depth when unset.

    - Qwen2.5-Omni-7B (28 layers): L_mid=9,  L_qk=[7, 9, 19]
    - Qwen2.5-Omni-3B (36 layers): L_mid=12, L_qk=[9, 12, 24]
    """
    n = int(num_hidden_layers)
    if n <= 0:
        raise ValueError(f"num_hidden_layers must be positive, got {n}")
    clamp = lambda x: max(0, min(n - 1, int(x)))  # noqa: E731
    mid = clamp(round(n / 3.0)) if (l_mid is None or int(l_mid) < 0) else clamp(l_mid)
    if l_qk:
        raw_qk = [clamp(x) for x in l_qk]
    else:
        raw_qk = [clamp(round(f * n)) for f in (0.25, 1.0 / 3.0, 2.0 / 3.0)]
    qk = list(dict.fromkeys(raw_qk))
    return mid, qk


def should_trigger_speech_probe(z_all: str) -> bool:
    """Gate the speech-transcription probe on P0 mentioning speech/vocals.

    Prevents cross-modal speech hallucination on non-speech clips (e.g., animal
    sounds or pure instrumentals).
    """
    return bool(_SPEECH_RE.search(z_all or ""))


def _softmax_1d(vals: Sequence[float]) -> List[float]:
    if not vals:
        return []
    mx = max(vals)
    exps = [math.exp(v - mx) for v in vals]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


def compute_temporal_focus_mask(
    qk_by_layer: Sequence[Tuple[Any, Any]],
    m_pos: Sequence[int],
    r_pos: Sequence[int],
    keep_frac: float = 0.35,
    k_sink: int = 2,
) -> Tuple[List[float], List[int]]:
    """Compute smoothed, non-sink QK cross-attention weights over audio tokens.

    Supports both PyTorch tensors (training/GPU path) and plain nested Python
    sequences (lightweight unit-test path).
    Returns (normalized_weights [T_a], sorted_top_idx [k_keep]).
    """
    t_a = len(m_pos)
    if t_a == 0 or not qk_by_layer or not r_pos:
        return ([1.0 / t_a] * t_a if t_a else []), list(range(t_a))

    first_q = qk_by_layer[0][0]
    if hasattr(first_q, "detach"):
        import torch

        w_sum = torch.zeros(t_a, dtype=torch.float32, device=first_q.device)
        mp_t = torch.as_tensor(list(m_pos), dtype=torch.long, device=first_q.device)
        rp_t = torch.as_tensor(list(r_pos), dtype=torch.long, device=first_q.device)
        for q, k in qk_by_layer:
            h_q, _, d = q.shape
            h_kv = k.shape[0]
            rep = max(1, h_q // h_kv)
            kv_idx = [h // rep for h in range(h_q)]
            k_rep = k[kv_idx].float()
            scores = (q[:, rp_t, :].float() @ k_rep[:, mp_t, :].transpose(-1, -2)) / math.sqrt(d)
            probs = torch.softmax(scores, dim=-1)
            w_sum += probs.mean(dim=(0, 1))
        raw = (w_sum / float(len(qk_by_layer))).detach().cpu().tolist()
    else:
        acc = [0.0] * t_a
        for q, k in qk_by_layer:
            h_q = len(q)
            h_kv = len(k)
            rep = max(1, h_q // h_kv)
            d = len(q[0][0])
            scale = 1.0 / math.sqrt(d)
            n_r = len(r_pos)
            for h in range(h_q):
                kh = k[h // rep]
                qh = q[h]
                for rp in r_pos:
                    qr = qh[rp]
                    logits = [sum(qr[c] * kh[mp][c] for c in range(d)) * scale for mp in m_pos]
                    probs = _softmax_1d(logits)
                    denom = h_q * n_r * len(qk_by_layer)
                    for idx, p in enumerate(probs):
                        acc[idx] += p / denom
        raw = acc

    # 3-tap temporal smoothing (~120ms at 25 Hz audio tokens)
    sm = [
        sum(raw[max(0, j - 1) : min(t_a, j + 2)]) / len(raw[max(0, j - 1) : min(t_a, j + 2)])
        for j in range(t_a)
    ]
    sink_cut = min(int(k_sink), max(0, t_a - 1)) if t_a > int(k_sink) else 0
    for j in range(sink_cut):
        sm[j] = 0.0
    total = sum(sm)
    w_norm = [v / total for v in sm] if total > 0 else [1.0 / t_a] * t_a

    # Rank strictly after zeroing sinks so sinks never enter top_idx
    rank_vals = [(-1.0 if j < sink_cut else w_norm[j], j) for j in range(t_a)]
    k_keep = max(1, int(math.ceil(float(keep_frac) * t_a)))
    rank_vals.sort(key=lambda x: (x[0], x[1]))
    top_idx = sorted(idx for _, idx in rank_vals[-k_keep:])
    return w_norm, top_idx


def merge_kept_spans(spans: Sequence[Tuple[float, float]], top_idx: Sequence[int], gap: float = 0.09) -> List[Tuple[float, float]]:
    """Merge selected audio-frame time spans into concise [start, end] segments."""
    top_set = set(int(i) for i in top_idx)
    merged: List[Tuple[float, float]] = []
    cur_s: Optional[float] = None
    cur_e: Optional[float] = None
    for idx, (s, e) in enumerate(spans):
        if idx not in top_set:
            continue
        if cur_s is None:
            cur_s, cur_e = float(s), float(e)
        elif float(s) - cur_e <= gap:
            cur_e = float(e)
        else:
            merged.append((round(cur_s, 2), round(cur_e, 2)))
            cur_s, cur_e = float(s), float(e)
    if cur_s is not None:
        merged.append((round(cur_s, 2), round(cur_e, 2)))
    return merged


def register_prefill_bottleneck_hook(layer_module, tgt_indices: Sequence[int], src_hidden):
    """Patch `tgt_indices` on layer input ONLY during prefill (seq_len > 1).

    KV-cache autoregressive decode steps have seq_len == 1 and are never modified.
    Returns (hook_handle, fired_counter_list).
    """
    import torch

    fired = [0]
    tgt_list = list(int(i) for i in tgt_indices)

    def pre_hook(module, args, kwargs):
        hs = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
        if hs.shape[1] <= 1:
            return None
        fired[0] += 1
        new_hs = hs.clone()
        src_dev = src_hidden.to(device=new_hs.device, dtype=new_hs.dtype)
        idx_t = torch.as_tensor(tgt_list, dtype=torch.long, device=new_hs.device)
        new_hs[0, idx_t, :] = src_dev
        if "hidden_states" in kwargs:
            new_kw = dict(kwargs)
            new_kw["hidden_states"] = new_hs
            return args, new_kw
        return (new_hs,) + args[1:], kwargs

    handle = layer_module.register_forward_pre_hook(pre_hook, with_kwargs=True)
    return handle, fired


def _audio_kwarg_name(processor) -> str:
    try:
        params = inspect.signature(processor.__call__).parameters
        return "audios" if "audios" in params else "audio"
    except Exception:
        return "audios"


def _decoder_layers(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "layers"):
        return model.layers
    if hasattr(model, "thinker"):
        return _decoder_layers(model.thinker)
    raise AttributeError(f"Cannot locate decoder layers on {type(model).__name__}")


def decode_audio_bottleneck(
    ref_model,
    processor,
    muted_wav,
    prompt_text: str,
    l_mid: int,
    h_aud_mid,
    top_idx: Optional[Sequence[int]] = None,
    max_new_tokens: int = 40,
) -> str:
    """Decode Student Layer-L_mid audio hidden states via frozen ref_model on a muted carrier."""
    import torch

    tok = processor.tokenizer
    conv = [
        {"role": "system", "content": [{"type": "text", "text": "You are an objective audio describer."}]},
        {"role": "user", "content": [{"type": "audio", "audio": "__muted__"}, {"type": "text", "text": prompt_text}]},
    ]
    text = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
    text = text[0] if isinstance(text, list) else text
    kw_name = _audio_kwarg_name(processor)
    batch = processor(text=[text], return_tensors="pt", padding=True, **{kw_name: [muted_wav]})
    device = next(ref_model.parameters()).device
    dtype = next(ref_model.parameters()).dtype
    inputs = {
        k: (v.to(device=device, dtype=dtype) if torch.is_tensor(v) and v.is_floating_point() else (v.to(device) if torch.is_tensor(v) else v))
        for k, v in batch.items()
    }
    inputs.pop("second_per_grid_ts", None)

    cfg = ref_model.config
    audio_tid = getattr(cfg, "audio_token_index", None)
    prompt_ids = inputs["input_ids"][0].tolist()
    n_prompt = len(prompt_ids)
    m_pos_tgt = [i for i, t in enumerate(prompt_ids) if t == audio_tid]
    if len(m_pos_tgt) != h_aud_mid.shape[0]:
        raise RuntimeError(
            f"Carrier audio token count {len(m_pos_tgt)} != student audio count {h_aud_mid.shape[0]}"
        )

    if top_idx is not None and len(top_idx) > 0:
        tgt_sel = [m_pos_tgt[int(j)] for j in top_idx]
        src_sel = h_aud_mid[torch.as_tensor(list(top_idx), dtype=torch.long)]
    else:
        tgt_sel = m_pos_tgt
        src_sel = h_aud_mid

    suppress = [
        int(getattr(cfg, attr))
        for attr in ("audio_token_index", "image_token_index", "video_token_index")
        if getattr(cfg, attr, None) is not None
    ]
    stop_ids = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    layers = _decoder_layers(ref_model)
    handle, fired = register_prefill_bottleneck_hook(layers[int(l_mid)], tgt_sel, src_sel)
    try:
        with torch.no_grad():
            out = ref_model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                suppress_tokens=sorted(set(suppress)) if suppress else None,
            )
    finally:
        handle.remove()

    if fired[0] != 1:
        raise RuntimeError(f"Expected prefill bottleneck hook to fire once, fired {fired[0]} times")
    gen = out[0, n_prompt:].tolist()
    stop = next((n for n, t in enumerate(gen) if t in stop_ids), len(gen))
    return tok.decode(gen[:stop], skip_special_tokens=True).strip().replace("\n", " ")


def extract_student_bottleneck_inputs(
    student_model,
    processor,
    prompt_inputs: Dict[str, Any],
    question: str,
    l_mid: Optional[int] = None,
    l_qk: Optional[Sequence[int]] = None,
    keep_frac: float = 0.35,
    k_sink: int = 2,
) -> Dict[str, Any]:
    """Extract Student Layer-L_mid audio hidden states and temporal focus indices.

    Designed to run inside `unwrap_model_for_generation(model, ...)` BEFORE
    unwrapping `ref_model`, so ZeRO-3 never gathers two models at once.
    """
    import torch

    cfg = student_model.config
    n_layers = getattr(cfg, "num_hidden_layers", None) or len(_decoder_layers(student_model))
    mid_layer, qk_layers = resolve_layers(n_layers, l_mid, l_qk)

    tok = processor.tokenizer
    prompt_ids = prompt_inputs["input_ids"][0].tolist()
    n_prompt = len(prompt_ids)
    token_ids = {
        k: getattr(cfg, attr)
        for k, attr in (("image", "image_token_index"), ("video", "video_token_index"), ("audio", "audio_token_index"))
        if getattr(cfg, attr, None) is not None
    }
    audio_tid = token_ids["audio"]
    m_pos = [i for i, t in enumerate(prompt_ids) if t == audio_tid]
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    q_ids = tok(question or "", add_special_tokens=False)["input_ids"]
    q_pos = question_positions(prompt_ids, q_ids, m_pos, im_end) if q_ids else []
    p_end = n_prompt - 1
    r_pos = list(q_pos) + ([p_end] if p_end not in q_pos else [])

    fwd_inputs = {k: v for k, v in prompt_inputs.items() if k != "second_per_grid_ts"}
    for k, v in list(fwd_inputs.items()):
        if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] > 1 and k in ("input_ids", "attention_mask"):
            fwd_inputs[k] = v[:1]

    with QKRecorder(student_model, qk_layers, keep_hidden=[mid_layer], stop_early=True) as rec:
        with torch.no_grad():
            try:
                student_model(**fwd_inputs, use_cache=False)
            except StopForward:
                pass

    if not m_pos:
        return dict(
            h_aud_mid=None, top_idx=[],
            l_mid=mid_layer, l_qk=qk_layers, kept_spans=[],
        )

    h_aud_mid = rec.hidden[mid_layer][m_pos].detach().float().cpu()
    qk_list = [rec.qk[l] for l in qk_layers]
    _, top_idx = compute_temporal_focus_mask(qk_list, m_pos, r_pos, keep_frac=keep_frac, k_sink=k_sink)

    fam = fwd_inputs.get("feature_attention_mask")
    metas = build_token_meta(
        prompt_ids,
        token_ids,
        audio_token_counts=audio_token_counts(fam.sum(-1).tolist()) if fam is not None else (),
    )
    spans = [(float(m.start or 0.0), float(m.end or 0.0)) for m in metas]
    kept_spans = merge_kept_spans(spans, top_idx)
    return dict(
        h_aud_mid=h_aud_mid,
        top_idx=top_idx,
        l_mid=mid_layer,
        l_qk=qk_layers,
        kept_spans=kept_spans,
    )


def extract_rollout_kept_spans(
    student_model,
    processor,
    prompt_inputs: Dict[str, Any],
    prompt_completion_ids,
    prompt_length: int,
    completion_mask,
    question: str,
    l_mid: Optional[int] = None,
    l_qk: Optional[Sequence[int]] = None,
    keep_frac: float = 0.35,
    k_sink: int = 2,
) -> List[List[Tuple[float, float]]]:
    """Extract per-rollout attended audio spans (`kept_spans_i`) in ONE early-stopped QK pass.

    Designed to run inside `unwrap_model_for_generation(model, ...)` after `generate()`,
    while ZeRO-3 parameters are already gathered and under `torch.no_grad()`.
    Matches Qwen2.5-Omni's forward contract: vision keys are tiled G times, while
    `input_features` / `feature_attention_mask` stay at batch size 1.
    """
    import torch

    n_gen = int(prompt_completion_ids.size(0))
    if n_gen == 0:
        return []

    cfg = student_model.config
    n_layers = getattr(cfg, "num_hidden_layers", None) or len(_decoder_layers(student_model))
    _, qk_layers = resolve_layers(n_layers, l_mid, l_qk)

    tok = processor.tokenizer
    prompt_ids = prompt_inputs["input_ids"][0].tolist()
    token_ids = {
        k: getattr(cfg, attr)
        for k, attr in (("image", "image_token_index"), ("video", "video_token_index"), ("audio", "audio_token_index"))
        if getattr(cfg, attr, None) is not None
    }
    if "audio" not in token_ids:
        return [[] for _ in range(n_gen)]
    m_pos = [i for i, t in enumerate(prompt_ids) if t == token_ids["audio"]]
    if not m_pos:
        return [[] for _ in range(n_gen)]

    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    q_ids = tok(question or "", add_special_tokens=False)["input_ids"]
    q_pos = question_positions(prompt_ids, q_ids, m_pos, im_end) if q_ids else []

    fwd_inputs = {
        k: v
        for k, v in prompt_inputs.items()
        if k not in ("input_ids", "attention_mask", "second_per_grid_ts")
    }
    for key in ("pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw", "video_second_per_grid"):
        v = fwd_inputs.get(key)
        if v is not None:
            fwd_inputs[key] = v.repeat(n_gen, *([1] * (v.dim() - 1))) if torch.is_tensor(v) else list(v) * n_gen
    p_mask = prompt_inputs["attention_mask"]
    if p_mask.size(0) == 1 and n_gen > 1:
        p_mask = p_mask.repeat(n_gen, 1)
    fwd_inputs["input_ids"] = prompt_completion_ids
    fwd_inputs["attention_mask"] = torch.cat([p_mask, completion_mask.to(p_mask.dtype)], dim=1)

    with QKRecorder(student_model, qk_layers, all_rows=True, stop_early=True) as rec:
        with torch.no_grad():
            try:
                student_model(**fwd_inputs, use_cache=False)
            except StopForward:
                pass

    fam = prompt_inputs.get("feature_attention_mask")
    metas = build_token_meta(
        prompt_ids,
        token_ids,
        audio_token_counts=audio_token_counts(fam.sum(-1).tolist()) if fam is not None else (),
    )
    spans = [(float(m.start or 0.0), float(m.end or 0.0)) for m in metas]

    out: List[List[Tuple[float, float]]] = []
    for g in range(n_gen):
        n_valid = int(completion_mask[g].sum().item())
        comp_ids_g = prompt_completion_ids[g, prompt_length : prompt_length + n_valid].tolist()
        pieces = [tok.decode([tid], skip_special_tokens=False) for tid in comp_ids_g]
        s, e = reasoning_span(pieces)
        if e > s:
            r_pos = list(range(prompt_length + s, prompt_length + e))
        else:
            p_end = prompt_length - 1
            r_pos = list(q_pos) + ([p_end] if p_end >= 0 and p_end not in q_pos else [])
        qk_list_g = [(rec.qk[l][0][g], rec.qk[l][1][g]) for l in qk_layers]
        _, top_idx_g = compute_temporal_focus_mask(qk_list_g, m_pos, r_pos, keep_frac=keep_frac, k_sink=k_sink)
        out.append(merge_kept_spans(spans, top_idx_g))
    return out


def decode_intuition_from_bottleneck(
    decoder_model,
    processor,
    bottleneck_state: Dict[str, Any],
    audio_wav,
    speech_probe_enabled: bool = True,
    max_new_tokens: int = 40,
) -> Dict[str, Any]:
    """Decode z_all, z_focus, and conditional z_speech on frozen `decoder_model` (`ref_model`)."""
    import numpy as np

    h_aud_mid = bottleneck_state.get("h_aud_mid")
    if h_aud_mid is None:
        return dict(
            z_all="", z_focus="", z_speech="", speech_triggered=False,
            l_mid=bottleneck_state.get("l_mid", 0),
            l_qk=bottleneck_state.get("l_qk", []),
            kept_spans=[],
            rollout_kept_spans=bottleneck_state.get("rollout_kept_spans"),
        )

    mid_layer = int(bottleneck_state["l_mid"])
    top_idx = bottleneck_state.get("top_idx") or None
    muted_wav = np.zeros_like(np.asarray(audio_wav, dtype=np.float32))
    z_all = decode_audio_bottleneck(
        decoder_model, processor, muted_wav, NEUTRAL_AUDIO_PROMPT_P0,
        mid_layer, h_aud_mid, top_idx=None, max_new_tokens=max_new_tokens,
    )
    z_focus = decode_audio_bottleneck(
        decoder_model, processor, muted_wav, NEUTRAL_AUDIO_PROMPT_P0,
        mid_layer, h_aud_mid, top_idx=top_idx, max_new_tokens=max_new_tokens,
    )
    speech_trig = bool(speech_probe_enabled and should_trigger_speech_probe(z_all))
    z_speech = ""
    if speech_trig:
        z_speech = decode_audio_bottleneck(
            decoder_model, processor, muted_wav, SPEECH_AUDIO_PROMPT,
            mid_layer, h_aud_mid, top_idx=None, max_new_tokens=max_new_tokens + 10,
        )
    return dict(
        z_all=z_all,
        z_focus=z_focus,
        z_speech=z_speech,
        speech_triggered=speech_trig,
        l_mid=mid_layer,
        l_qk=bottleneck_state["l_qk"],
        kept_spans=bottleneck_state["kept_spans"],
        rollout_kept_spans=bottleneck_state.get("rollout_kept_spans"),
    )


def extract_omni5o_intuition(
    student_model,
    ref_model,
    processor,
    prompt_inputs: Dict[str, Any],
    audio_wav,
    question: str,
    l_mid: Optional[int] = None,
    l_qk: Optional[Sequence[int]] = None,
    keep_frac: float = 0.35,
    k_sink: int = 2,
    speech_probe_enabled: bool = True,
    max_new_tokens: int = 40,
) -> Dict[str, Any]:
    """Convenience wrapper running both Student extraction and frozen Ref decoding."""
    state = extract_student_bottleneck_inputs(
        student_model, processor, prompt_inputs, question,
        l_mid=l_mid, l_qk=l_qk, keep_frac=keep_frac, k_sink=k_sink,
    )
    decoder = ref_model if ref_model is not None else student_model
    return decode_intuition_from_bottleneck(
        decoder, processor, state, audio_wav,
        speech_probe_enabled=speech_probe_enabled, max_new_tokens=max_new_tokens,
    )
