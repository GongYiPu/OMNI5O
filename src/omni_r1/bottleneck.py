"""Spacetime PID Mid-Layer Latent Readouts & QK Focus Extraction (Paradigm I).

PID-inspired (not exact 4-way numeric PID decomposition) readout architecture
(`arm_p1_struct` — pure structured text, no PNG):
  1. Resolve middle perception layer L_mid (~N/3: L9 for 28L 7B, L12 for 36L 3B)
     and QK attention layers L_qk (~[0.25N, 0.33N, 0.67N]: [7,9,19] for 7B).
  2. Extract H_A^(L_mid), optional H_V^(L_mid), QK modality shares (alpha_v, alpha_a),
     and temporal/spatial focus indices in one early-stopped Student prompt forward.
  3. Decode PID-decoupled unimodal readouts (z_v / z_a), segmented audio event timeline
     (3x windows), visual focus or per-frame timeline, joint readout (z_all), and
     conditional speech probe (z_speech) on frozen `ref_model` over blank/muted carriers.
"""
from __future__ import annotations

import inspect
import math
import re
import statistics
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from omni_r1.evidence import (
    QKRecorder,
    StopForward,
    audio_token_counts,
    build_token_meta,
    question_positions,
    reasoning_span,
    resolve_cards,
)

NEUTRAL_AUDIO_PROMPT_P0 = "Describe the exact sounds, music, or speech heard in 8 to 20 words."
SEGMENT_AUDIO_PROMPT = (
    "Describe ONLY the exact sounds, music, or speech heard in this short clip in 6 to 14 words."
)
VISUAL_ONLY_PROMPT = "Describe ONLY what is visually shown in 8 to 16 words."
JOINT_OMNI_PROMPT = "Describe both what you see and what you hear in 15 to 25 concise words."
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


def split_audio_windows(
    spans: Sequence[Tuple[float, float]],
    w_norm: Sequence[float],
    n_segments: int = 3,
) -> List[Dict[str, Any]]:
    """Partition audio token spans into contiguous temporal windows with QK share."""
    total = len(spans)
    if total == 0:
        return []
    n = 1 if (int(n_segments) <= 1 or total < 12) else min(int(n_segments), total)
    windows: List[Dict[str, Any]] = []
    for wi in range(n):
        s = (wi * total) // n
        e = ((wi + 1) * total) // n
        if e <= s:
            continue
        qk_share = float(sum(w_norm[s:e])) if len(w_norm) >= e else 0.0
        windows.append(
            {
                "start_idx": s,
                "end_idx": e,
                "start": round(float(spans[s][0]), 2),
                "end": round(float(spans[e - 1][1]), 2),
                "qk": round(qk_share, 4),
            }
        )
    return windows


def compute_modality_shares(
    qk_by_layer: Sequence[Tuple[Any, Any]],
    v_pos: Sequence[int],
    a_pos: Sequence[int],
    r_pos: Sequence[int],
) -> Tuple[float, float]:
    """Compute average QK attention share (alpha_v, alpha_a) from queries `r_pos` onto [V, A]."""
    nv, na = len(v_pos), len(a_pos)
    if nv == 0 and na == 0:
        return (0.0, 0.0)
    if nv == 0:
        return (0.0, 1.0)
    if na == 0:
        return (1.0, 0.0)
    if not qk_by_layer or not r_pos:
        return (0.5, 0.5)

    mp = list(v_pos) + list(a_pos)
    first_q = qk_by_layer[0][0]
    if hasattr(first_q, "detach"):
        import torch

        mp_t = torch.as_tensor(mp, dtype=torch.long, device=first_q.device)
        rp_t = torch.as_tensor(list(r_pos), dtype=torch.long, device=first_q.device)
        av_sum = 0.0
        for q, k in qk_by_layer:
            h_q, _, d = q.shape
            h_kv = k.shape[0]
            rep = max(1, h_q // h_kv)
            kv_idx = [h // rep for h in range(h_q)]
            k_rep = k[kv_idx].float()
            scores = (q[:, rp_t, :].float() @ k_rep[:, mp_t, :].transpose(-1, -2)) / math.sqrt(d)
            probs = torch.softmax(scores, dim=-1).mean(dim=(0, 1))
            av_sum += float(probs[:nv].sum().item())
        alpha_v = av_sum / float(len(qk_by_layer))
    else:
        av_sum = 0.0
        denom = float(len(qk_by_layer))
        for q, k in qk_by_layer:
            h_q = len(q)
            h_kv = len(k)
            rep = max(1, h_q // h_kv)
            d = len(q[0][0])
            scale = 1.0 / math.sqrt(d)
            n_r = len(r_pos)
            layer_v = 0.0
            for h in range(h_q):
                kh = k[h // rep]
                qh = q[h]
                for rp in r_pos:
                    qr = qh[rp]
                    logits = [sum(qr[c] * kh[m][c] for c in range(d)) * scale for m in mp]
                    probs = _softmax_1d(logits)
                    layer_v += sum(probs[:nv]) / float(h_q * n_r)
            av_sum += layer_v / denom
        alpha_v = av_sum
    alpha_v = max(0.0, min(1.0, alpha_v))
    return (round(alpha_v, 4), round(max(0.0, 1.0 - alpha_v), 4))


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


def decode_multimodal_bottleneck(
    ref_model,
    processor,
    prompt_text: str,
    l_mid: int,
    muted_wav=None,
    blank_images: Optional[Sequence[Any]] = None,
    h_vis_mid=None,
    h_aud_mid=None,
    v_idx: Optional[Sequence[int]] = None,
    a_idx: Optional[Sequence[int]] = None,
    max_new_tokens: int = 40,
) -> str:
    """Decode Student Layer-L_mid visual/audio states via frozen ref_model on blank/muted carriers."""
    import torch

    if h_vis_mid is None and h_aud_mid is None:
        return ""

    tok = processor.tokenizer
    content: List[Dict[str, Any]] = []
    imgs = list(blank_images) if blank_images else []
    if imgs:
        content.extend({"type": "image"} for _ in imgs)
    if muted_wav is not None:
        content.append({"type": "audio", "audio": "__muted__"})
    content.append({"type": "text", "text": prompt_text})

    conv = [
        {"role": "system", "content": [{"type": "text", "text": "You are an objective multimodal describer."}]},
        {"role": "user", "content": content},
    ]
    text = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
    text = text[0] if isinstance(text, list) else text
    kw_name = _audio_kwarg_name(processor)
    proc_kw: Dict[str, Any] = {"text": [text], "return_tensors": "pt", "padding": True}
    if imgs:
        proc_kw.update(images=imgs, do_resize=False)  # already the size of the student's grid
    if muted_wav is not None:
        proc_kw[kw_name] = [muted_wav]
    batch = processor(**proc_kw)

    device = next(ref_model.parameters()).device
    dtype = next(ref_model.parameters()).dtype
    inputs = {
        k: (v.to(device=device, dtype=dtype) if torch.is_tensor(v) and v.is_floating_point() else (v.to(device) if torch.is_tensor(v) else v))
        for k, v in batch.items()
    }
    inputs.pop("second_per_grid_ts", None)

    cfg = ref_model.config
    audio_tid = getattr(cfg, "audio_token_index", None)
    img_tid = getattr(cfg, "image_token_index", None)
    vid_tid = getattr(cfg, "video_token_index", None)
    prompt_ids = inputs["input_ids"][0].tolist()
    n_prompt = len(prompt_ids)

    tgt_sel: List[int] = []
    src_parts: List[Any] = []
    if h_vis_mid is not None:
        v_pos_tgt = [i for i, t in enumerate(prompt_ids) if t in (img_tid, vid_tid) and t is not None]
        if len(v_pos_tgt) != h_vis_mid.shape[0]:
            raise RuntimeError(
                f"Carrier visual token count {len(v_pos_tgt)} != student visual count {h_vis_mid.shape[0]}"
            )
        if v_idx is not None and len(v_idx) > 0:
            tgt_sel.extend(v_pos_tgt[int(j)] for j in v_idx)
            src_parts.append(h_vis_mid[torch.as_tensor(list(v_idx), dtype=torch.long)])
        else:
            tgt_sel.extend(v_pos_tgt)
            src_parts.append(h_vis_mid)
    if h_aud_mid is not None:
        a_pos_tgt = [i for i, t in enumerate(prompt_ids) if t == audio_tid]
        if len(a_pos_tgt) != h_aud_mid.shape[0]:
            raise RuntimeError(
                f"Carrier audio token count {len(a_pos_tgt)} != student audio count {h_aud_mid.shape[0]}"
            )
        if a_idx is not None and len(a_idx) > 0:
            tgt_sel.extend(a_pos_tgt[int(j)] for j in a_idx)
            src_parts.append(h_aud_mid[torch.as_tensor(list(a_idx), dtype=torch.long)])
        else:
            tgt_sel.extend(a_pos_tgt)
            src_parts.append(h_aud_mid)

    src_sel = torch.cat(src_parts, dim=0) if len(src_parts) > 1 else src_parts[0]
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
    return decode_multimodal_bottleneck(
        ref_model,
        processor,
        prompt_text=prompt_text,
        l_mid=l_mid,
        muted_wav=muted_wav,
        blank_images=None,
        h_vis_mid=None,
        h_aud_mid=h_aud_mid,
        a_idx=top_idx,
        max_new_tokens=max_new_tokens,
    )


def _compute_frame_slices(grid_thw, n_v_tok: int, w_v: Sequence[float]) -> List[Tuple[int, int, float]]:
    if n_v_tok <= 0:
        return []
    slices: List[Tuple[int, int, float]] = []
    if grid_thw is not None:
        try:
            rows = grid_thw.tolist() if hasattr(grid_thw, "tolist") else list(grid_thw)
            cursor = 0
            for g in rows:
                t, h, w = int(g[0]), int(g[1]), int(g[2])
                per_frame = max(1, (h // 2) * (w // 2))
                for _ in range(max(1, t)):
                    end = cursor + per_frame
                    qk_f = float(sum(w_v[cursor:end])) if len(w_v) >= end else 0.0
                    slices.append((cursor, end, round(qk_f, 4)))
                    cursor = end
            if cursor == n_v_tok and slices:
                return slices
        except Exception:
            pass
    return [(0, n_v_tok, 1.0)]


def _carrier_image_sizes(grid_thw, patch: int) -> List[Tuple[int, int]]:
    """(width, height) of one blank image per time block of the student's own visual grid.

    A video merges every 2 frames into one time block and an image is one block, so the carrier
    gets exactly as many visual tokens as the student has.
    """
    rows = grid_thw.tolist() if hasattr(grid_thw, "tolist") else (grid_thw or [])
    return [(int(w) * patch, int(h) * patch) for t, h, w in rows for _ in range(int(t))]


def extract_student_bottleneck_inputs(
    student_model,
    processor,
    prompt_inputs: Dict[str, Any],
    question: str,
    l_mid: Optional[int] = None,
    l_qk: Optional[Sequence[int]] = None,
    keep_frac: float = 0.35,
    k_sink: int = 2,
    audio_segments: int = 3,
) -> Dict[str, Any]:
    """Extract Student Layer-L_mid visual/audio hidden states, modality shares, and focus indices.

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
    audio_tid = token_ids.get("audio")
    img_tid = token_ids.get("image")
    vid_tid = token_ids.get("video")
    a_pos = [i for i, t in enumerate(prompt_ids) if audio_tid is not None and t == audio_tid]
    img_pos = [i for i, t in enumerate(prompt_ids) if img_tid is not None and t == img_tid]
    vid_pos = [i for i, t in enumerate(prompt_ids) if vid_tid is not None and t == vid_tid]
    if vid_pos and not img_pos:
        v_pos, visual_kind = vid_pos, "video"
    elif img_pos:
        v_pos, visual_kind = img_pos, "image"
    else:
        v_pos, visual_kind = [], None
    all_m_pos = sorted(a_pos + v_pos)

    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    q_ids = tok(question or "", add_special_tokens=False)["input_ids"]
    q_pos = question_positions(prompt_ids, q_ids, all_m_pos, im_end) if q_ids else []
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

    if not a_pos and not v_pos:
        return dict(
            h_aud_mid=None, top_idx=[], kept_spans=[], audio_windows=[],
            h_vis_mid=None, top_v_idx=[], visual_kind=None, frame_slices=[], carrier_sizes=[],
            alpha_v=0.0, alpha_a=0.0, l_mid=mid_layer, l_qk=qk_layers,
        )

    qk_list = [rec.qk[l] for l in qk_layers]
    alpha_v, alpha_a = compute_modality_shares(qk_list, v_pos, a_pos, r_pos)

    h_aud_mid = None
    top_idx: List[int] = []
    kept_spans: List[Tuple[float, float]] = []
    audio_windows: List[Dict[str, Any]] = []
    if a_pos:
        h_aud_mid = rec.hidden[mid_layer][a_pos].detach().float().cpu()
        w_a, top_idx = compute_temporal_focus_mask(qk_list, a_pos, r_pos, keep_frac=keep_frac, k_sink=k_sink)
        fam = fwd_inputs.get("feature_attention_mask")
        aud_only_ids = [prompt_ids[i] for i in a_pos]
        metas = build_token_meta(
            aud_only_ids,
            {"audio": audio_tid},
            audio_token_counts=audio_token_counts(fam.sum(-1).tolist()) if fam is not None else (),
        )
        spans = [(float(m.start or 0.0), float(m.end or 0.0)) for m in metas]
        kept_spans = merge_kept_spans(spans, top_idx)
        audio_windows = split_audio_windows(spans, w_a, n_segments=audio_segments)

    h_vis_mid = None
    top_v_idx: List[int] = []
    frame_slices: List[Tuple[int, int, float]] = []
    carrier_sizes: List[Tuple[int, int]] = []
    if v_pos:
        h_vis_mid = rec.hidden[mid_layer][v_pos].detach().float().cpu()
        w_v, top_v_idx = compute_temporal_focus_mask(qk_list, v_pos, r_pos, keep_frac=keep_frac, k_sink=0)
        grid = fwd_inputs.get("video_grid_thw" if visual_kind == "video" else "image_grid_thw")
        frame_slices = _compute_frame_slices(grid, len(v_pos), w_v)
        carrier_sizes = _carrier_image_sizes(grid, processor.image_processor.patch_size)

    return dict(
        h_aud_mid=h_aud_mid,
        top_idx=top_idx,
        kept_spans=kept_spans,
        audio_windows=audio_windows,
        h_vis_mid=h_vis_mid,
        top_v_idx=top_v_idx,
        visual_kind=visual_kind,
        frame_slices=frame_slices,
        carrier_sizes=carrier_sizes,
        alpha_v=alpha_v,
        alpha_a=alpha_a,
        l_mid=mid_layer,
        l_qk=qk_layers,
    )


def _make_blank_images(sizes: Sequence[Tuple[int, int]]) -> List[Any]:
    from PIL import Image

    return [Image.new("RGB", size, (0, 0, 0)) for size in sizes]


def decode_intuition_from_bottleneck(
    decoder_model,
    processor,
    bottleneck_state: Dict[str, Any],
    audio_wav=None,
    speech_probe_enabled: bool = True,
    max_new_tokens: int = 40,
    audio_segments: int = 3,
) -> Dict[str, Any]:
    """Decode Paradigm I structured spacetime PID readouts (`arm_p1_struct`) on frozen `decoder_model`."""
    import numpy as np

    h_aud_mid = bottleneck_state.get("h_aud_mid")
    h_vis_mid = bottleneck_state.get("h_vis_mid")
    if h_aud_mid is None and h_vis_mid is None:
        return dict(
            z_all="", z_focus="", z_speech="", z_v="", z_v_focus="", z_a="",
            audio_timeline=[], visual_timeline=[],
            alpha_v=0.0, alpha_a=0.0, speech_triggered=False,
            l_mid=bottleneck_state.get("l_mid", 0),
            l_qk=bottleneck_state.get("l_qk", []),
            kept_spans=[],
        )

    mid_layer = int(bottleneck_state["l_mid"])
    top_idx = bottleneck_state.get("top_idx") or None
    top_v_idx = bottleneck_state.get("top_v_idx") or None
    audio_windows = bottleneck_state.get("audio_windows") or []
    frame_slices = bottleneck_state.get("frame_slices") or []
    alpha_v = float(bottleneck_state.get("alpha_v", 0.0))
    alpha_a = float(bottleneck_state.get("alpha_a", 1.0 if h_aud_mid is not None else 0.0))

    muted_wav = (
        np.zeros_like(np.asarray(audio_wav, dtype=np.float32))
        if (audio_wav is not None and h_aud_mid is not None)
        else None
    )
    blank_imgs = _make_blank_images(bottleneck_state.get("carrier_sizes") or []) if h_vis_mid is not None else []

    def _decode_audio_timeline(imgs_for_carrier: Optional[Sequence[Any]] = None) -> List[Dict[str, Any]]:
        if h_aud_mid is None or muted_wav is None or int(audio_segments) <= 1 or len(audio_windows) <= 1:
            return []
        seg_out: List[Dict[str, Any]] = []
        for w in audio_windows:
            a_slice = list(range(int(w["start_idx"]), int(w["end_idx"])))
            seg_txt = decode_multimodal_bottleneck(
                decoder_model, processor, SEGMENT_AUDIO_PROMPT, mid_layer,
                muted_wav=muted_wav, blank_images=imgs_for_carrier,
                h_vis_mid=None, h_aud_mid=h_aud_mid, a_idx=a_slice,
                max_new_tokens=min(22, max_new_tokens),
            )
            seg_out.append({"start": w["start"], "end": w["end"], "qk": w["qk"], "text": seg_txt})
        return seg_out

    z_v, z_v_focus, z_a, z_all, z_focus, z_speech = "", "", "", "", "", ""
    audio_timeline: List[Dict[str, Any]] = []
    visual_timeline: List[Dict[str, Any]] = []

    if h_vis_mid is not None and blank_imgs:
        try:
            z_v = decode_multimodal_bottleneck(
                decoder_model, processor, VISUAL_ONLY_PROMPT, mid_layer,
                muted_wav=muted_wav, blank_images=blank_imgs,
                h_vis_mid=h_vis_mid, h_aud_mid=None, max_new_tokens=min(28, max_new_tokens),
            )
            if len(frame_slices) > 1 and len(blank_imgs) == len(frame_slices):
                for fi, (s, e, qk_f) in enumerate(frame_slices):
                    fr_txt = decode_multimodal_bottleneck(
                        decoder_model, processor, VISUAL_ONLY_PROMPT, mid_layer,
                        muted_wav=muted_wav, blank_images=[blank_imgs[fi]],
                        h_vis_mid=h_vis_mid[s:e], h_aud_mid=None, max_new_tokens=min(20, max_new_tokens),
                    )
                    visual_timeline.append({"frame": fi + 1, "qk": qk_f, "text": fr_txt})
            else:
                z_v_focus = decode_multimodal_bottleneck(
                    decoder_model, processor, VISUAL_ONLY_PROMPT, mid_layer,
                    muted_wav=muted_wav, blank_images=blank_imgs,
                    h_vis_mid=h_vis_mid, h_aud_mid=None, v_idx=top_v_idx,
                    max_new_tokens=min(28, max_new_tokens),
                )
        except RuntimeError as err:
            print(f"[spacetime-pid] warning: visual readout failed, the judge gets no z_v for this question: {err}")
            z_v, z_v_focus, visual_timeline = "", "", []

    has_visual = bool(z_v or visual_timeline)
    if has_visual and h_aud_mid is not None and muted_wav is not None:
        z_a = decode_multimodal_bottleneck(
            decoder_model, processor, NEUTRAL_AUDIO_PROMPT_P0, mid_layer,
            muted_wav=muted_wav, blank_images=blank_imgs,
            h_vis_mid=None, h_aud_mid=h_aud_mid, max_new_tokens=max_new_tokens,
        )
        z_focus = decode_multimodal_bottleneck(
            decoder_model, processor, NEUTRAL_AUDIO_PROMPT_P0, mid_layer,
            muted_wav=muted_wav, blank_images=blank_imgs,
            h_vis_mid=None, h_aud_mid=h_aud_mid, a_idx=top_idx, max_new_tokens=max_new_tokens,
        )
        audio_timeline = _decode_audio_timeline(imgs_for_carrier=blank_imgs)
        try:
            z_all = decode_multimodal_bottleneck(
                decoder_model, processor, JOINT_OMNI_PROMPT, mid_layer,
                muted_wav=muted_wav, blank_images=blank_imgs,
                h_vis_mid=h_vis_mid, h_aud_mid=h_aud_mid, max_new_tokens=max_new_tokens,
            )
        except RuntimeError as err:
            print(f"[spacetime-pid] warning: joint readout failed, z_all falls back to z_a: {err}")
            z_all = z_a
    elif h_aud_mid is not None and muted_wav is not None:
        z_all = decode_audio_bottleneck(
            decoder_model, processor, muted_wav, NEUTRAL_AUDIO_PROMPT_P0,
            mid_layer, h_aud_mid, top_idx=None, max_new_tokens=max_new_tokens,
        )
        z_focus = decode_audio_bottleneck(
            decoder_model, processor, muted_wav, NEUTRAL_AUDIO_PROMPT_P0,
            mid_layer, h_aud_mid, top_idx=top_idx, max_new_tokens=max_new_tokens,
        )
        z_a = z_all
        audio_timeline = _decode_audio_timeline(imgs_for_carrier=None)
    elif has_visual:
        z_all = z_v
        z_focus = z_v_focus or z_v

    speech_src = z_a or z_all
    speech_trig = bool(
        h_aud_mid is not None
        and muted_wav is not None
        and speech_probe_enabled
        and (should_trigger_speech_probe(speech_src) or any(should_trigger_speech_probe(s["text"]) for s in audio_timeline))
    )
    if speech_trig:
        z_speech = decode_multimodal_bottleneck(
            decoder_model, processor, SPEECH_AUDIO_PROMPT, mid_layer,
            muted_wav=muted_wav, blank_images=blank_imgs if has_visual else None,
            h_vis_mid=None, h_aud_mid=h_aud_mid, max_new_tokens=max_new_tokens + 10,
        )
    return dict(
        z_all=z_all,
        z_focus=z_focus,
        z_speech=z_speech,
        z_v=z_v,
        z_v_focus=z_v_focus,
        z_a=z_a,
        audio_timeline=audio_timeline,
        visual_timeline=visual_timeline,
        alpha_v=alpha_v,
        alpha_a=alpha_a,
        speech_triggered=speech_trig,
        l_mid=mid_layer,
        l_qk=bottleneck_state["l_qk"],
        kept_spans=bottleneck_state.get("kept_spans", []),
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


extract_spacetime_pid_intuition = extract_omni5o_intuition


INTUITION_READOUT_GUIDE = (
    "[How to Read Student Internal Perceptual Readouts]:\n"
    "These are question-free self-captions decoded from the student's middle-layer (L_mid) hidden "
    "states by a frozen reference model (on blank/muted carriers, without seeing the question or options):\n"
    "- z_all (Full Audio or Joint Fusion): what the student perceived across the full clip before reasoning. "
    "Use it to spot missed cues, hallucinations, or post-hoc prior fabrication.\n"
    "- Audio Timeline (Segmented H_A, when shown): time-windowed local audio perceptions with QK attention share "
    "for each window, capturing temporal order and concurrent sounds.\n"
    "- z_v / z_a (PID-Inspired Unimodal Tracks, when shown for Omni inputs): visual-only (z_v, plus z_v_focus or "
    "per-frame timeline) and audio-only (z_a) perceptions decoded independently so one modality cannot hijack the "
    "other.\n"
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


def format_intuition_readout_block(intuition: Optional[Dict[str, Any]]) -> str:
    """Format decoded spacetime-pid readouts as pure structured reference text for the judge.

    Returns an empty string when `intuition` is missing or contains no populated readout text.
    """
    if not intuition or not isinstance(intuition, dict):
        return ""

    aud_tl = intuition.get("audio_timeline") or []
    vis_tl = intuition.get("visual_timeline") or []
    has_content = any(
        intuition.get(k)
        for k in ("z_all", "z_focus", "z_v", "z_v_focus", "z_a", "z_speech")
    ) or bool(aud_tl) or bool(vis_tl)
    if not has_content:
        return ""

    l_mid = intuition.get("l_mid", "?")
    spans = intuition.get("kept_spans") or []
    spans_str = ", ".join(f"[{s:.2f}s-{e:.2f}s]" for s, e in spans) if spans else "n/a"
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
                lines.append(
                    f"  * F{f.get('frame', '?')} (QK {float(f.get('qk', 0.0))*100:.0f}%): {f.get('text', '')}"
                )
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


def extract_intuition_log_fields(intuition: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Return a compact JSON-serializable subset of spacetime-pid readouts for logging."""
    if not intuition or not isinstance(intuition, dict):
        return {}
    out: Dict[str, Any] = {}
    for key in (
        "l_mid",
        "speech_triggered",
        "alpha_v",
        "alpha_a",
        "kept_spans",
        "z_all",
        "z_focus",
        "z_speech",
        "z_v",
        "z_v_focus",
        "z_a",
        "audio_timeline",
        "visual_timeline",
    ):
        val = intuition.get(key)
        if val is not None and val != "" and val != []:
            out[key] = val
    return out


# =============================================================================
# Form III (default): Token-level Conditional PMI Attribution (`cpmi`)
# + Form II (`rollout_spans`) & Paradigm I (`legacy_text`) ablations
# =============================================================================

SPACETIME_PID_MODES = ("cpmi", "rollout_spans", "legacy_text")

ROLLOUT_ATTENTION_TAG_FORBIDDEN_TERMS = (
    # Form III (C-PMI) telemetry terms
    "perceptual pmi",
    "token pmi",
    "cue pmi",
    " pmi",
    "(pmi",
    " nats",
    "media-grounded cues",
    "prior-only drift",
    "rank #",
    # Form II (rollout_spans) telemetry terms
    "attended audio",
    "attended video",
    "attended image",
    "audio reliance",
    "visual reliance",
    "media reliance",
    "sharp focus",
    "moderate focus",
    "diffuse focus",
    "head agreement",
    "modality share",
    "attention telemetry",
    "qk ",
)

_LEGACY_READOUT_FORBIDDEN_TERMS = (
    "z_all",
    "z_focus",
    "z_v",
    "z_a",
    "z_speech",
    "audio_timeline",
    "visual_timeline",
)

ROLLOUT_CPMI_GUIDE = (
    "[How to Use Per-Rollout Perceptual PMI Attribution (M3ID / MIRAGE-CTI Style)]:\n"
    "Each candidate header T1..T8 reports token-level Conditional Pointwise Mutual Information measured "
    "directly from the student's own probability shift with versus without the raw media:\n"
    "  PMI(y_t) = log P_student(y_t | prompt, media, y_<t) - log P_student(y_t | prompt_no_media, y_<t)\n"
    "- perceptual PMI: +X.XX nats (rank #R/G): average positive PMI across the top-5 content words inside "
    "T_i's <think> trace (length-neutral), ranked within this rollout group.\n"
    "- media-grounded cues: content words whose probability jumped sharply when the real media was present "
    "(word(+nats)), indicating words triggered by perceiving the media rather than text priors.\n"
    "- prior-only drift: content words whose probability was HIGHER WITHOUT the media (word(-nats)), "
    "indicating words driven mainly by question/option language priors or unsupported assumptions.\n"
    "How to apply this when generating rubrics and judging T1..T8:\n"
    "1. CRITICAL — positive PMI means the word was *triggered by media*, NOT that it was perceived *accurately*: "
    "a misheard sound still produces positive PMI. ALWAYS verify every claimed cue against the attached original media.\n"
    "2. Distinguish lucky guessing from grounded perception (especially when all T1..T8 get the same final answer): "
    "scrutinize rollouts with low perceptual PMI or prior-only drift words that still guess the right option.\n"
    "3. Treat PMI attribution strictly as diagnostic context, NOT a standalone pass/fail rule, and NEVER mention "
    "internal telemetry terms (perceptual PMI, PMI, nats, media-grounded cues, prior-only drift, rank #) in any "
    "rubric title or description."
)

ROLLOUT_ATTENTION_GUIDE = (
    "[How to Use Per-Rollout Student Attention Telemetry]:\n"
    "Each candidate header T1..T8 includes semantics-free telemetry measured directly from that specific "
    "rollout's causal <think>-to-media attention during generation (after removing attention-sink tokens):\n"
    "- attended <audio/video/image>: the top time intervals (in seconds) or normalized spatial boxes [x0,y0,x1,y1] "
    "where T_i concentrated its media attention, with each span's share (%) of T_i's media attention.\n"
    "- <audio/visual/media> reliance: percentage of T_i's non-sink causal <think> attention landing on media tokens "
    "versus text tokens, plus focus sharpness (sharp / moderate / diffuse) and cross-head agreement. Compare reliance "
    "relatively across T1..T8 within the same group rather than against a fixed universal cutoff.\n"
    "- modality share (for audio-visual inputs): visual=% vs audio=% split of T_i's media attention.\n"
    "How to apply this when generating rubrics and judging T1..T8:\n"
    "1. Cross-check each rollout's attended timestamps/regions against what YOU hear/see in the attached original media "
    "at those timestamps: genuine perceptual reasoning attends to the interval/region containing the decisive cue and "
    "accurately describes it.\n"
    "2. Spot text-prior guessing and post-hoc fabrication: if a rollout reaches the right answer or claims specific cues "
    "while showing diffuse / much lower media reliance than sibling rollouts or attending only to silent/irrelevant "
    "intervals, scrutinize whether its reasoning is generic option-driven guessing rather than grounded perception.\n"
    "3. Treat telemetry as diagnostic context, NOT a standalone pass/fail rule, and NEVER mention internal telemetry terms "
    "(attended audio/video/image, audio/visual/media reliance, sharp/moderate/diffuse focus, head agreement, modality share) "
    "inside any rubric title or description."
)

# Closed-class function words and prompt-template boilerplate ignored by C-PMI cue extraction.
_CPMI_BOILERPLATE_WORDS = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "have", "has", "had",
    "was", "were", "are", "not", "but", "what", "which", "who", "whom", "when",
    "where", "why", "how", "all", "any", "both", "each", "few", "more", "most",
    "other", "some", "such", "only", "own", "same", "than", "too", "very", "can",
    "will", "just", "should", "now", "could", "would", "may", "might", "must",
    "into", "onto", "upon", "about", "above", "below", "over", "under", "again",
    "further", "then", "once", "here", "there", "also", "been", "being", "does",
    "did", "doing", "because", "while", "during", "before", "after", "between",
    "through", "against", "within", "without", "among", "around", "along",
    "across", "behind", "beyond", "near", "still", "even", "much", "many",
    "like", "well", "back", "its", "his", "her", "their", "our", "your", "they",
    "them", "she", "him", "you", "one", "two", "three", "first", "second",
    "third", "next", "last", "seems", "seem", "seemed", "looks", "look",
    "likely", "probably", "possibly", "maybe", "perhaps", "actually", "clearly",
    "definitely", "simply", "really", "rather", "quite", "especially", "whether",
    "therefore", "however", "overall", "thus", "hence", "based", "given",
    "according", "following", "compared", "compare", "matches", "match",
    "indicates", "indicate", "indicated", "suggests", "suggest", "suggested",
    "sounds", "sound", "audio", "clip", "video", "image", "picture", "question",
    "answer", "option", "options", "choice", "choices", "correct", "best",
    "think", "thinking", "reasoning", "response", "description", "hear", "heard",
    "hearing", "listen", "listening", "see", "seen", "seeing", "watch", "watching",
    "makes", "make", "made", "making", "occur", "occurs", "occurring", "happens",
    "happen", "happening", "present", "type", "kind", "part", "time", "times",
    "moment", "period", "background", "foreground", "let", "lets", "need", "yes",
    "no", "none", "either", "neither", "another", "something", "anything",
    "nothing", "everything", "someone", "anyone", "there's", "that's", "it's",
    "don't", "doesn't", "didn't", "can't", "won't", "isn't", "aren't", "wasn't",
    # Existential / discourse framing words that inflate PMI without acoustic content
    "presence", "absence", "features", "feature", "contains", "contain",
    "contained", "includes", "include", "included", "accompanied", "evident",
    "associated", "characteristic", "typical", "primarily", "consists",
    "consist", "involving", "involves", "involved", "involvement", "related",
    "described", "describes", "describe", "caption", "event", "events",
    "scene", "setting", "environment", "location", "place", "source",
    "sources", "these", "those", "whose", "whereby", "performed", "perform",
})

_CPMI_XML_WORDS = frozenset({"think", "answer", "description"})
_WORD_EDGE_RE = re.compile(r"^[^A-Za-z]+|[^A-Za-z]+$")
_HAS_ALPHA_RE = re.compile(r"[A-Za-z]")
_QUESTION_OPTIONS_SPLIT_RE = re.compile(
    r"(?im)(?:^\s*(?:choices|options)\s*:|^\s*[A-F][\.\)\:]\s)"
)
_STEM_WORD_RE = re.compile(r"[A-Za-z]{3,}")


def _extract_question_stem_words(question: Optional[str]) -> frozenset[str]:
    """Return lowercase alphabetic words (len>=3) from the question stem only (options stripped)."""
    if not question:
        return frozenset()
    stem = _QUESTION_OPTIONS_SPLIT_RE.split(str(question), maxsplit=1)[0]
    return frozenset(w.lower() for w in _STEM_WORD_RE.findall(stem))


def has_telemetry_leakage(title: str, description: str) -> bool:
    """Return True if a Judge-authored rubric leaks internal telemetry or readout names."""
    blob = f"{title or ''} {description or ''}".lower()
    if any(term in blob for term in ROLLOUT_ATTENTION_TAG_FORBIDDEN_TERMS):
        return True
    for term in _LEGACY_READOUT_FORBIDDEN_TERMS:
        if re.search(rf"\b{re.escape(term)}\b", blob):
            return True
    return False


_ROLLOUT_REPEAT_VISUAL_KEYS = (
    "pixel_values",
    "image_grid_thw",
    "pixel_values_videos",
    "video_grid_thw",
    "video_second_per_grid",
)


def _default_tile_for_rollouts(
    prompt_inputs: Dict[str, Any], n_rows: int, tile_audio: bool = False
) -> Dict[str, Any]:
    """Tile prompt_inputs to batch size n_rows.

    By default tiles visual keys ONLY, matching patched `modeling_qwen2_5_omni.py`
    (which asserts `feature_attention_mask.shape[0] == 1` and repeats audio features
    internally). Pass `tile_audio=True` only for unpatched standalone forwards.
    """
    out = dict(prompt_inputs)
    if n_rows <= 1:
        return out
    try:
        import torch
    except ImportError:
        return out
    for key in _ROLLOUT_REPEAT_VISUAL_KEYS:
        v = out.get(key)
        if v is not None:
            out[key] = v.repeat(n_rows, *([1] * (v.dim() - 1))) if isinstance(v, torch.Tensor) else list(v) * n_rows
    if tile_audio:
        for key in ("input_features", "feature_attention_mask"):
            v = out.get(key)
            if isinstance(v, torch.Tensor) and v.dim() >= 1 and v.size(0) == 1:
                out[key] = v.repeat(n_rows, *([1] * (v.dim() - 1)))
    return out


def _collect_media_token_ids(model_config, tokenizer) -> List[int]:
    """Collect media placeholder and BOS/EOS delimiter token IDs from config + tokenizer."""
    ids: set[int] = set()
    cfg_objs = []
    if model_config is not None and not isinstance(model_config, dict):
        cfg_objs.append(model_config)
        thinker_cfg = getattr(model_config, "thinker_config", None)
        if thinker_cfg is not None and not isinstance(thinker_cfg, dict):
            cfg_objs.append(thinker_cfg)
    for cfg_obj in cfg_objs:
        for attr in (
            "audio_token_index",
            "image_token_index",
            "video_token_index",
            "audio_start_token_id",
            "audio_end_token_id",
            "vision_start_token_id",
            "vision_end_token_id",
            "audio_bos_token_id",
            "audio_eos_token_id",
            "vision_bos_token_id",
            "vision_eos_token_id",
            "image_bos_token_id",
            "image_eos_token_id",
            "video_bos_token_id",
            "video_eos_token_id",
        ):
            val = getattr(cfg_obj, attr, None)
            if isinstance(val, int) and val >= 0:
                ids.add(val)
    unk_id = getattr(tokenizer, "unk_token_id", None)
    conv = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(conv):
        for tok_str in (
            "<|audio_bos|>",
            "<|audio_eos|>",
            "<|AUDIO|>",
            "<|vision_bos|>",
            "<|vision_eos|>",
            "<|IMAGE|>",
            "<|VIDEO|>",
            "<|image_pad|>",
            "<|video_pad|>",
        ):
            tid = conv(tok_str)
            if isinstance(tid, int) and tid >= 0 and tid != unk_id:
                ids.add(tid)
    return sorted(ids)


def build_nomedia_sequence(
    prompt_completion_ids,
    prompt_length: int,
    model_config,
    tokenizer,
    attention_mask=None,
):
    """Drop all media tokens (and BOS/EOS markers) from the prompt prefix.

    Returns `(nomedia_ids, nomedia_prompt_length, nomedia_attention_mask)` so the
    counterfactual text-only forward skips audio/vision encoders completely.
    Never introduces right-padding 0s in `nomedia_attention_mask` (avoiding FA2
    right-padding errors); causal masking already isolates post-EOS positions.
    """
    import torch

    p_len = int(prompt_length)
    media_ids = _collect_media_token_ids(model_config, tokenizer)
    prompt_0 = prompt_completion_ids[0, :p_len]
    if media_ids:
        m_t = torch.as_tensor(media_ids, dtype=prompt_0.dtype, device=prompt_0.device)
        keep_mask = ~torch.isin(prompt_0, m_t)
        if int(keep_mask.sum().item()) == 0:
            keep_mask[-1] = True
    else:
        keep_mask = torch.ones_like(prompt_0, dtype=torch.bool)

    nomedia_prompt = prompt_completion_ids[:, :p_len][:, keep_mask]
    nomedia_ids = torch.cat([nomedia_prompt, prompt_completion_ids[:, p_len:]], dim=1)
    nomedia_prompt_len = int(nomedia_prompt.size(1))

    nomedia_attn = None
    if attention_mask is not None:
        p_mask = attention_mask[:, :p_len][:, keep_mask]
        if int((p_mask == 0).sum().item()) == 0:
            nomedia_attn = None
        else:
            c_ones = torch.ones_like(prompt_completion_ids[:, p_len:], dtype=p_mask.dtype)
            nomedia_attn = torch.cat([p_mask, c_ones], dim=1)
    return nomedia_ids, nomedia_prompt_len, nomedia_attn


def _compute_completion_logps_lean(
    model,
    seq_ids,
    prompt_length: int,
    attention_mask=None,
    **forward_kwargs,
):
    """Compute `[G, T_comp]` per-token log-probs row-by-row without full-vocab softmax OOM."""
    import torch

    fwd_kw = dict(forward_kwargs)
    if attention_mask is not None:
        fwd_kw["attention_mask"] = attention_mask
    fwd_kw.setdefault("use_cache", False)

    logits = model(input_ids=seq_ids, **fwd_kw).logits
    p_len = int(prompt_length)
    shift_logits = logits[:, p_len - 1 : -1, :]
    shift_labels = seq_ids[:, p_len:]

    rows = []
    for logits_row, label_row in zip(shift_logits, shift_labels):
        lse = torch.logsumexp(logits_row.float(), dim=1)
        gathered = logits_row.gather(1, label_row.unsqueeze(1)).squeeze(1).float()
        rows.append(gathered - lse)
    return torch.stack(rows, dim=0)


def summarize_rollout_token_pmi(
    completion_token_ids: Sequence[int],
    clean_logps: Sequence[float],
    nomedia_logps: Sequence[float],
    tokenizer,
    n_valid: Optional[int] = None,
    question: Optional[str] = None,
) -> Dict[str, Any]:
    """Summarize token-level Conditional PMI (`log P(y|x,M) - log P(y|x\\M)`) for one rollout.

    Merges subword pieces into content words inside `<think>...</think>`, drops XML tags,
    digits, short fragments, question-stem echo words (keeping MCQ options!), and
    closed-class boilerplate, then computes:
      - `cue_pmi`: mean `pos_pmi` across top-5 content words (length-neutral)
      - `mean_pmi`: mean PMI across all content-word occurrences
      - `grounded_cues`: up to 4 content words with `pos_pmi >= 1.0` and `mean_pmi > 0.0`
      - `prior_drift_cues`: up to 3 content words with `neg_pmi <= -0.8` and `pos_pmi < 0.5`
    """
    n_total = min(len(completion_token_ids), len(clean_logps), len(nomedia_logps))
    n_val = n_total if n_valid is None else max(0, min(n_total, int(n_valid)))
    if n_val == 0:
        return {
            "mode": "cpmi",
            "n_think_tokens": 0,
            "n_content_words": 0,
            "has_think": False,
            "cue_pmi": 0.0,
            "mean_pmi": 0.0,
            "grounded_cues": [],
            "prior_drift_cues": [],
        }

    stem_words = _extract_question_stem_words(question)
    ids = [int(t) for t in list(completion_token_ids)[:n_val]]
    deltas = [float(clean_logps[i]) - float(nomedia_logps[i]) for i in range(n_val)]
    pieces = tokenizer.batch_decode(
        [[t] for t in ids],
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )

    s, e = reasoning_span(pieces)
    has_think = e > s
    span_start, span_end = (s, e) if has_think else (0, n_val)

    # Merge subword pieces into whole words inside the reasoning span, skipping <...> tags.
    raw_words: List[Tuple[str, float]] = []
    cur_text = ""
    cur_pmi = 0.0
    in_xml = False

    def _flush() -> None:
        nonlocal cur_text, cur_pmi
        if not cur_text:
            return
        cleaned = _WORD_EDGE_RE.sub("", cur_text)
        if cleaned and _HAS_ALPHA_RE.search(cleaned):
            low = cleaned.lower()
            if (
                len(low) >= 3
                and low not in _CPMI_XML_WORDS
                and low not in _CPMI_BOILERPLATE_WORDS
                and low not in stem_words
                and not any(ch.isdigit() for ch in low)
            ):
                raw_words.append((low, cur_pmi))
        cur_text = ""
        cur_pmi = 0.0

    for idx in range(span_start, span_end):
        piece = str(pieces[idx])
        delta = deltas[idx]
        if not piece:
            continue
        if "<" in piece and ">" in piece:
            _flush()
            continue
        if "<" in piece:
            _flush()
            in_xml = True
            continue
        if in_xml:
            if ">" in piece:
                in_xml = False
            continue
        # Special SentencePiece / BPE leading-space markers or ASCII whitespace start a new word.
        starts_space = piece[0] in (" ", "\t", "\n", "\r", "\u0120", "\u2581")
        stripped = piece.lstrip(" \t\n\r\u0120\u2581")
        if not stripped:
            _flush()
            continue
        is_alpha_or_apos = stripped[0].isalpha() or stripped[0] in ("'", "-")
        if starts_space or not is_alpha_or_apos:
            _flush()
        if not _HAS_ALPHA_RE.search(stripped):
            _flush()
            continue
        # Handle inline punctuation splitting a single token piece (e.g. "bark,")
        cur_text += stripped
        cur_pmi += delta
        if stripped[-1] in (".,;:!?()[]{}\"/\\"):
            _flush()
    _flush()

    by_word: Dict[str, List[float]] = {}
    for w, val in raw_words:
        by_word.setdefault(w, []).append(val)

    all_occ = [v for vals in by_word.values() for v in vals]
    word_stats: List[Dict[str, Any]] = []
    for w, vals in by_word.items():
        pos_v = max(vals)
        neg_v = min(vals)
        mean_v = sum(vals) / len(vals)
        word_stats.append({
            "word": w,
            "pos_pmi": pos_v,
            "neg_pmi": neg_v,
            "mean_pmi": mean_v,
        })

    top5_vals = sorted((ws["pos_pmi"] for ws in word_stats), reverse=True)[:5]
    cue_pmi = round(sum(top5_vals) / len(top5_vals), 4) if top5_vals else 0.0
    mean_pmi = round(sum(all_occ) / len(all_occ), 4) if all_occ else 0.0

    grounded_cues = [
        {"word": ws["word"], "pmi": round(ws["pos_pmi"], 2)}
        for ws in sorted(word_stats, key=lambda x: -x["pos_pmi"])
        if ws["pos_pmi"] >= 1.0 and ws["mean_pmi"] > 0.0
    ][:4]
    prior_drift_cues = [
        {"word": ws["word"], "pmi": round(ws["neg_pmi"], 2)}
        for ws in sorted(word_stats, key=lambda x: x["neg_pmi"])
        if ws["neg_pmi"] <= -0.8 and ws["pos_pmi"] < 0.5
    ][:3]

    return {
        "mode": "cpmi",
        "n_think_tokens": int(span_end - span_start),
        "n_content_words": len(word_stats),
        "has_think": bool(has_think),
        "cue_pmi": cue_pmi,
        "mean_pmi": mean_pmi,
        "grounded_cues": grounded_cues,
        "prior_drift_cues": prior_drift_cues,
    }


def assign_group_pmi_ranks(summaries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Assign 1-indexed descending `rank` and `group_size` within a rollout group by `cue_pmi`."""
    g = len(summaries)
    if g == 0:
        return summaries
    order = sorted(range(g), key=lambda i: -float(summaries[i].get("cue_pmi", 0.0)))
    for rank_idx, row_idx in enumerate(order, start=1):
        summaries[row_idx]["rank"] = rank_idx
        summaries[row_idx]["group_size"] = g
    return summaries


def extract_rollout_cpmi_summaries(
    model,
    processor,
    prompt_completion_ids,
    prompt_length: int,
    completion_mask,
    clean_per_token_logps=None,
    get_per_token_logps_fn: Optional[Callable] = None,
    prompt_inputs: Optional[Dict[str, Any]] = None,
    tile_fn: Optional[Callable[[Dict[str, Any], int], Dict[str, Any]]] = None,
    attention_mask=None,
    question: Optional[str] = None,
) -> Optional[List[Dict[str, Any]]]:
    """Extract token-level C-PMI summaries for all G rollouts in ONE text-only `no_grad` forward.

    Reuses `clean_per_token_logps` (`[G, T_comp]`) computed during the training forward when
    provided, so only a single short no-media forward (skipping audio/vision encoders) is added.
    Unwraps `DeepSpeedEngine` wrappers (`model.module.config`) and always passes
    `use_cache=False` so KV caches are never allocated and FA2 never sees right-padding errors.
    """
    import torch

    tok = getattr(processor, "tokenizer", processor)
    base_model = getattr(model, "module", model)
    cfg = getattr(base_model, "config", None)
    if cfg is None or isinstance(cfg, dict):
        raw_cfg = getattr(model, "config", None)
        cfg = raw_cfg if (raw_cfg is not None and not isinstance(raw_cfg, dict)) else None
    n_rows = int(prompt_completion_ids.size(0))
    p_len = int(prompt_length)
    prompt_ids_0 = prompt_completion_ids[0, :p_len].tolist()
    media_ids = set(_collect_media_token_ids(cfg, tok))
    if not media_ids or not any(int(t) in media_ids for t in prompt_ids_0):
        return None

    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            if clean_per_token_logps is None:
                if prompt_inputs is None:
                    raise ValueError("prompt_inputs required when clean_per_token_logps is None")
                tiler = tile_fn if tile_fn is not None else _default_tile_for_rollouts
                tiled = tiler(prompt_inputs, n_rows)
                fwd_kw = {
                    k: v for k, v in tiled.items()
                    if k not in ("input_ids", "attention_mask", "second_per_grid_ts")
                }
                if get_per_token_logps_fn is not None:
                    full_clean = get_per_token_logps_fn(
                        model, prompt_completion_ids.detach(), use_cache=False, **fwd_kw
                    )
                    clean_lp = full_clean[:, p_len - 1 :]
                else:
                    clean_lp = _compute_completion_logps_lean(
                        model, prompt_completion_ids.detach(), p_len,
                        attention_mask=attention_mask, **fwd_kw,
                    )
            else:
                clean_lp = clean_per_token_logps.detach()

            nomedia_ids, nomedia_p_len, nomedia_attn = build_nomedia_sequence(
                prompt_completion_ids.detach(), p_len, cfg, tok, attention_mask=attention_mask
            )
            if get_per_token_logps_fn is not None:
                nm_kw: Dict[str, Any] = {"use_cache": False}
                if nomedia_attn is not None:
                    nm_kw["attention_mask"] = nomedia_attn
                full_nm = get_per_token_logps_fn(model, nomedia_ids, **nm_kw)
                nomedia_lp = full_nm[:, nomedia_p_len - 1 :]
            else:
                nomedia_lp = _compute_completion_logps_lean(
                    model, nomedia_ids, nomedia_p_len, attention_mask=nomedia_attn
                )

        clean_cpu = clean_lp.float().cpu().tolist()
        nomedia_cpu = nomedia_lp.float().cpu().tolist()
        comp_ids_cpu = prompt_completion_ids[:, p_len:].cpu().tolist()
        n_valids = completion_mask.sum(dim=1).cpu().tolist()

        summaries = [
            summarize_rollout_token_pmi(
                comp_ids_cpu[b],
                clean_cpu[b],
                nomedia_cpu[b],
                tok,
                n_valid=int(n_valids[b]),
                question=question,
            )
            for b in range(n_rows)
        ]
        return assign_group_pmi_ranks(summaries)
    finally:
        model.train(was_training)


def summarize_rollout_causal_attention(
    layers_qk: Sequence[Tuple[Any, Any]],
    r_pos: Sequence[int],
    metas: Sequence[Any],
    seq_len: int,
    token_norms: Optional[Sequence[float]] = None,
    k_sink: int = 2,
    sink_factor: float = 8.0,
    keep_frac: float = 0.22,
    max_spans: int = 3,
) -> Dict[str, Any]:
    """Summarize causal <think> -> prefix attention for one rollout without decoded text.

    Computes exact post-RoPE causal softmax P(key | query) over 0 <= key <= query with
    attention-sink keys removed, yielding:
      - media_reliance / visual_reliance / audio_reliance (share of total non-sink attention)
      - alpha_v / alpha_a (for Omni inputs containing both visual and audio tokens)
      - entropy / top_mass / head_agreement / focus ('sharp' | 'moderate' | 'diffuse')
      - top attended spans (time ranges and/or normalized spatial boxes) via resolve_cards.

    Supports both PyTorch tensors (q: [H, L, d], k: [H_kv, L, d]) and nested Python lists.
    """
    metas = list(metas)
    if not metas or not layers_qk or seq_len <= 0:
        return {}
    rp = [int(t) for t in r_pos if 0 <= int(t) < int(seq_len)]
    if not rp:
        return {}

    l_max = max(rp) + 1
    valid_metas = [m for m in metas if 0 <= int(m.token_index) < l_max]
    if not valid_metas:
        return {}

    sink_set: set[int] = set()
    if int(seq_len) > 4:
        sink_set.add(0)
    if token_norms is not None:
        norms_prefix = [float(x) for x in list(token_norms)[:l_max]]
        med = statistics.median(norms_prefix) if norms_prefix else 0.0
        if med > 0:
            sink_set.update(
                idx for idx, val in enumerate(norms_prefix) if val > float(sink_factor) * med
            )

    grouped_audio: Dict[int, List[Any]] = {}
    for m in valid_metas:
        if m.modality == "audio":
            grouped_audio.setdefault(int(m.item), []).append(m)
    initial_audio_sinks: set[int] = set()
    for group in grouped_audio.values():
        if len(group) > int(k_sink) and int(k_sink) > 0:
            group_sorted = sorted(group, key=lambda mm: int(mm.token_index))
            for sm in group_sorted[: int(k_sink)]:
                initial_audio_sinks.add(int(sm.token_index))
                sink_set.add(int(sm.token_index))

    mp = [int(m.token_index) for m in valid_metas]
    if all(idx in sink_set for idx in mp):
        non_init = [idx for idx in mp if idx not in initial_audio_sinks]
        if non_init:
            for idx in non_init:
                sink_set.discard(idx)
        else:
            for idx in mp:
                sink_set.discard(idx)

    vis_local = [i for i, m in enumerate(valid_metas) if m.modality in ("image", "video")]
    aud_local = [i for i, m in enumerate(valid_metas) if m.modality == "audio"]
    has_vis = len(vis_local) > 0
    has_aud = len(aud_local) > 0

    first_q = layers_qk[0][0]
    n_layers = len(layers_qk)
    n_m = len(valid_metas)
    media_raw = [0.0] * n_m
    head_weights: List[List[float]] = []
    vis_rel_sum = 0.0
    aud_rel_sum = 0.0
    head_count_total = 0

    if hasattr(first_q, "detach"):
        import torch

        dev = first_q.device
        rp_t = torch.as_tensor(rp, dtype=torch.long, device=dev)
        mp_t = torch.as_tensor(mp, dtype=torch.long, device=dev)
        key_idx = torch.arange(l_max, device=dev)
        causal_ok = key_idx[None, :] <= rp_t[:, None]  # [n_r, l_max]
        sink_mask = torch.zeros(l_max, dtype=torch.bool, device=dev)
        for s_idx in sink_set:
            if 0 <= s_idx < l_max:
                sink_mask[s_idx] = True
        allowed = causal_ok & (~sink_mask[None, :])
        empty_row = ~allowed.any(dim=-1, keepdim=True)
        eff_allowed = torch.where(empty_row, causal_ok, allowed)  # [n_r, l_max]

        media_acc = torch.zeros(n_m, dtype=torch.float32, device=dev)
        for q, k in layers_qk:
            h_q, _, d = q.shape
            h_kv = k.shape[0]
            rep = max(1, h_q // h_kv)
            kv_idx = [h // rep for h in range(h_q)]
            q_r = q[:, rp_t, :].float()
            k_pref = k[kv_idx, :l_max, :].float()
            logits = (q_r @ k_pref.transpose(-1, -2)) / math.sqrt(d)  # [H, n_r, l_max]
            logits = logits.masked_fill(~eff_allowed[None, :, :], float("-inf"))
            probs = torch.softmax(logits, dim=-1)  # [H, n_r, l_max]
            head_full = probs.mean(dim=1)          # [H, l_max]
            head_media = head_full[:, mp_t]        # [H, n_m]
            media_acc = media_acc + head_media.sum(dim=0)
            if has_vis:
                vis_rel_sum += float(head_media[:, vis_local].sum().item())
            if has_aud:
                aud_rel_sum += float(head_media[:, aud_local].sum().item())
            head_count_total += int(h_q)
            hm_norm = head_media / head_media.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            head_weights.extend(hm_norm.detach().cpu().tolist())
        media_raw = (media_acc / float(max(1, head_count_total))).detach().cpu().tolist()
    else:
        sink_ok = [idx not in sink_set for idx in range(l_max)]
        for q, k in layers_qk:
            h_q = len(q)
            h_kv = len(k)
            rep = max(1, h_q // h_kv)
            d = len(q[0][0])
            scale = 1.0 / math.sqrt(d)
            n_r = len(rp)
            for h in range(h_q):
                qh = q[h]
                kh = k[h // rep]
                head_full = [0.0] * l_max
                for qpos in rp:
                    qr = qh[qpos]
                    cand_keys = [j for j in range(qpos + 1) if sink_ok[j]]
                    if not cand_keys:
                        cand_keys = list(range(qpos + 1))
                    logits = [sum(qr[c] * kh[j][c] for c in range(d)) * scale for j in cand_keys]
                    probs = _softmax_1d(logits)
                    inv_r = 1.0 / float(n_r)
                    for j, p in zip(cand_keys, probs):
                        head_full[j] += p * inv_r
                hm = [head_full[idx] for idx in mp]
                for i_m, v in enumerate(hm):
                    media_raw[i_m] += v
                if has_vis:
                    vis_rel_sum += sum(hm[i_m] for i_m in vis_local)
                if has_aud:
                    aud_rel_sum += sum(hm[i_m] for i_m in aud_local)
                hm_sum = sum(hm)
                head_weights.append([v / hm_sum for v in hm] if hm_sum > 1e-12 else [0.0] * n_m)
                head_count_total += 1
        if head_count_total > 0:
            media_raw = [v / float(head_count_total) for v in media_raw]

    denom_h = float(max(1, head_count_total))
    vis_reliance = vis_rel_sum / denom_h if has_vis else 0.0
    aud_reliance = aud_rel_sum / denom_h if has_aud else 0.0
    media_reliance = max(0.0, min(1.0, vis_reliance + aud_reliance))

    if has_vis and has_aud:
        denom_va = vis_reliance + aud_reliance
        alpha_v: Optional[float] = (vis_reliance / denom_va) if denom_va > 1e-9 else 0.5
        alpha_a: Optional[float] = 1.0 - alpha_v
    else:
        alpha_v = None
        alpha_a = None

    # Zero out sink media positions cleanly before normalization/entropy/card resolution.
    w_unnorm = [0.0 if int(m.token_index) in sink_set else max(0.0, float(v)) for m, v in zip(valid_metas, media_raw)]
    total_w = sum(w_unnorm)
    active_flags = [int(m.token_index) not in sink_set for m in valid_metas]
    n_eff = sum(1 for flag in active_flags if flag)
    if total_w > 1e-12:
        w = [v / total_w for v in w_unnorm]
    elif n_eff > 0:
        w = [(1.0 / float(n_eff)) if flag else 0.0 for flag in active_flags]
    else:
        w = [1.0 / float(n_m)] * n_m
        n_eff = n_m

    entropy = (
        -sum(x * math.log(x) for x in w if x > 1e-12) / math.log(n_eff)
        if n_eff > 1
        else 0.0
    )
    entropy = max(0.0, min(1.0, entropy))

    n_time_intervals = len(
        {(m.modality, m.item, m.start, m.end) for m in valid_metas if m.start is not None}
    )
    eff_keep = max(0.10, min(0.35, float(keep_frac)))
    adaptive_top_k = max(4, min(40, int(round(eff_keep * (n_time_intervals or n_m)))))
    resolver_cfg = {
        "top_k": adaptive_top_k,
        "top_t": max(2, min(4, int(round(eff_keep * max(1, n_time_intervals))))),
        "min_mass": 0.04,
        "nms_iou": 0.5,
        "audio_gap": 0.15,
        "audio_pad": 0.08,
        "max_cards": int(max_spans),
    }
    cards = resolve_cards(w, valid_metas, head_weights=head_weights, token_norms=None, cfg=resolver_cfg)

    top_mass = min(1.0, sum(float(c.score.get("mass", 0.0)) for c in cards))
    head_agreement = (
        sum(float(c.score.get("head_agreement", 0.0)) * float(c.score.get("mass", 0.0)) for c in cards)
        / top_mass
        if top_mass > 1e-9
        else 0.0
    )
    if cards and (entropy <= 0.78 or top_mass >= 0.45):
        focus = "sharp"
    elif cards and (entropy <= 0.90 or top_mass >= 0.28):
        focus = "moderate"
    else:
        focus = "diffuse"

    spans_out: List[Dict[str, Any]] = []
    for c in cards:
        anc = c.anchor or {}
        spans_out.append({
            "modality": c.modality,
            "start": round(float(anc["start"]), 2) if anc.get("start") is not None else None,
            "end": round(float(anc["end"]), 2) if anc.get("end") is not None else None,
            "bbox_norm": [round(float(x), 2) for x in anc["bbox_norm"]] if anc.get("bbox_norm") else None,
            "mass": round(float(c.score.get("mass", 0.0)), 4),
            "head_agreement": round(float(c.score.get("head_agreement", 0.0)), 4),
        })

    return {
        "mode": "rollout_spans",
        "n_think_tokens": len(rp),
        "media_reliance": round(media_reliance, 4),
        "visual_reliance": round(vis_reliance, 4),
        "audio_reliance": round(aud_reliance, 4),
        "alpha_v": round(alpha_v, 4) if alpha_v is not None else None,
        "alpha_a": round(alpha_a, 4) if alpha_a is not None else None,
        "entropy": round(entropy, 4),
        "top_mass": round(top_mass, 4),
        "head_agreement": round(head_agreement, 4),
        "focus": focus,
        "spans": spans_out,
    }


def extract_rollout_attention_summaries(
    model,
    processor,
    prompt_completion_ids,
    attention_mask,
    prompt_inputs: Dict[str, Any],
    prompt_length: int,
    completion_mask,
    process_kwargs: Optional[Dict[str, Any]] = None,
    l_mid: Optional[int] = None,
    l_qk: Optional[Sequence[int]] = None,
    keep_frac: float = 0.22,
    k_sink: int = 2,
    sink_factor: float = 8.0,
    max_spans: int = 3,
    recorder: Optional[QKRecorder] = None,
    tile_fn: Optional[Callable[[Dict[str, Any], int], Dict[str, Any]]] = None,
) -> Optional[List[Dict[str, Any]]]:
    """Extract Form II per-rollout causal attention summaries in ONE early-stopped forward.

    Uses zero `generate()` calls and produces zero decoded semantic vocabulary words.
    Returns a list of summary dicts (one per row in prompt_completion_ids), or None
    if no media tokens exist in the prompt.
    """
    import torch

    tok = getattr(processor, "tokenizer", processor)
    cfg = model.config
    token_ids = {
        k: getattr(cfg, attr)
        for k, attr in (
            ("image", "image_token_index"),
            ("video", "video_token_index"),
            ("audio", "audio_token_index"),
        )
        if getattr(cfg, attr, None) is not None
    }
    num_layers = getattr(cfg, "num_hidden_layers", None) or len(_decoder_layers(model))
    _, qk_layers = resolve_layers(num_layers, l_mid=l_mid, l_qk=l_qk)

    rec = recorder if recorder is not None else QKRecorder(
        model, qk_layers, all_rows=True, stop_early=True
    )
    was_training = model.training
    try:
        n_rows = int(prompt_completion_ids.size(0))
        tiler = tile_fn if tile_fn is not None else _default_tile_for_rollouts
        tiled = tiler(prompt_inputs, n_rows)
        forward_kwargs = {
            k: v for k, v in tiled.items()
            if k not in ("input_ids", "attention_mask", "second_per_grid_ts")
        }
        model.eval()
        with torch.no_grad(), rec:
            try:
                model(
                    input_ids=prompt_completion_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                    **forward_kwargs,
                )
            except StopForward:
                pass

        layers = sorted(rec.qk)
        if not layers:
            return None
        sink_layer = min(rec.norms) if rec.norms else None

        prompt_ids_0 = prompt_completion_ids[0, :prompt_length].tolist()
        if not any(int(t) in set(token_ids.values()) for t in prompt_ids_0):
            return None

        image_proc = (
            getattr(processor, "image_processor", None)
            or getattr(processor, "omni_processor", None)
        )
        fam = prompt_inputs.get("feature_attention_mask")
        grid = lambda key: (  # noqa: E731
            prompt_inputs[key].tolist() if prompt_inputs.get(key) is not None else ()
        )
        metas = build_token_meta(
            prompt_ids_0,
            token_ids,
            image_grid_thw=grid("image_grid_thw"),
            video_grid_thw=grid("video_grid_thw"),
            video_fps=(process_kwargs or {}).get("fps") or (),
            merge=getattr(image_proc, "merge_size", 2),
            temporal_patch=getattr(image_proc, "temporal_patch_size", 2),
            audio_token_counts=audio_token_counts(fam.sum(-1).tolist()) if fam is not None else (),
        )
        if not metas:
            return None

        summaries: List[Dict[str, Any]] = []
        for b in range(n_rows):
            n_valid = int(completion_mask[b].sum().item())
            completion = prompt_completion_ids[b, prompt_length : prompt_length + n_valid].tolist()
            pieces = tok.batch_decode(
                [[t] for t in completion],
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            s, e = reasoning_span(pieces)
            has_think = e > s
            r_pos = (
                list(range(prompt_length + s, prompt_length + e))
                if has_think
                else list(range(prompt_length, prompt_length + max(1, n_valid)))
            )
            seq_len = int(prompt_length) + max(1, n_valid)
            norms_b = (
                rec.norms[sink_layer][b, :seq_len].tolist()
                if sink_layer is not None
                else None
            )
            summary = summarize_rollout_causal_attention(
                [(rec.qk[layer][0][b], rec.qk[layer][1][b]) for layer in layers],
                r_pos,
                metas,
                seq_len=seq_len,
                token_norms=norms_b,
                k_sink=k_sink,
                sink_factor=sink_factor,
                keep_frac=keep_frac,
                max_spans=max_spans,
            )
            summary["has_think"] = has_think
            summary["l_qk"] = layers
            summaries.append(summary)
        return summaries
    finally:
        rec.clear()
        model.train(was_training)


def format_rollout_attention_tag(summary: Optional[Dict[str, Any]]) -> str:
    """Format a rollout's Form III (C-PMI) or Form II (`rollout_spans`) summary tag."""
    if not summary or not isinstance(summary, dict):
        return ""

    if summary.get("mode") == "cpmi" or ("cue_pmi" in summary and "media_reliance" not in summary):
        cue_pmi = float(summary.get("cue_pmi", 0.0) or 0.0)
        rank = summary.get("rank")
        gsz = summary.get("group_size")
        rank_str = f" (rank #{int(rank)}/{int(gsz)})" if (rank and gsz) else ""
        grounded = summary.get("grounded_cues") or []
        drift = summary.get("prior_drift_cues") or []
        g_str = ", ".join(f"{c['word']}({float(c['pmi']):+.1f})" for c in grounded) or "none"
        d_str = ", ".join(f"{c['word']}({float(c['pmi']):+.1f})" for c in drift) or "none"
        return (
            f"perceptual PMI: {cue_pmi:+.2f} nats{rank_str}; "
            f"media-grounded cues: {g_str}; "
            f"prior-only drift: {d_str}"
        )

    if "media_reliance" not in summary:
        return ""

    parts: List[str] = []
    alpha_v = summary.get("alpha_v")
    alpha_a = summary.get("alpha_a")
    is_omni = alpha_v is not None and alpha_a is not None
    if is_omni:
        parts.append(f"modality share: visual={float(alpha_v)*100:.0f}%, audio={float(alpha_a)*100:.0f}%")

    spans = summary.get("spans") or []
    vis_rel = float(summary.get("visual_reliance", 0.0) or 0.0)
    aud_rel = float(summary.get("audio_reliance", 0.0) or 0.0)
    if spans:
        by_mod: Dict[str, List[str]] = {}
        for sp in spans:
            mod = str(sp.get("modality") or "media")
            mass_pct = float(sp.get("mass", 0.0) or 0.0) * 100.0
            has_t = sp.get("start") is not None and sp.get("end") is not None
            box = sp.get("bbox_norm")
            has_b = isinstance(box, (list, tuple)) and len(box) == 4
            if has_t and has_b:
                x0, y0, x1, y1 = [float(x) for x in box]
                txt = (
                    f"{float(sp['start']):.1f}s-{float(sp['end']):.1f}s "
                    f"box[{x0:.2f},{y0:.2f},{x1:.2f},{y1:.2f}] ({mass_pct:.0f}%)"
                )
            elif has_t:
                txt = f"{float(sp['start']):.1f}s-{float(sp['end']):.1f}s ({mass_pct:.0f}%)"
            elif has_b:
                x0, y0, x1, y1 = [float(x) for x in box]
                txt = f"box[{x0:.2f},{y0:.2f},{x1:.2f},{y1:.2f}] ({mass_pct:.0f}%)"
            else:
                continue
            by_mod.setdefault(mod, []).append(txt)
        for mod in ("video", "image", "audio"):
            if mod in by_mod:
                parts.append(f"attended {mod}: {', '.join(by_mod.pop(mod))}")
        for mod, items in by_mod.items():
            parts.append(f"attended {mod}: {', '.join(items)}")
    else:
        if is_omni:
            mod_label = "media"
        elif vis_rel > aud_rel:
            mod_label = "visual"
        else:
            mod_label = "audio"
        parts.append(f"attended {mod_label}: diffuse (no dominant span)")

    if is_omni:
        rel_label = "media reliance"
    elif vis_rel > 0.0 and aud_rel == 0.0:
        rel_label = "visual reliance"
    else:
        rel_label = "audio reliance"

    rel_pct = float(summary.get("media_reliance", 0.0) or 0.0) * 100.0
    focus = str(summary.get("focus") or "diffuse")
    ha = float(summary.get("head_agreement", 0.0) or 0.0)
    if spans and ha > 0.0:
        parts.append(f"{rel_label}: {rel_pct:.0f}% ({focus} focus, head agreement {ha*100:.0f}%)")
    else:
        parts.append(f"{rel_label}: {rel_pct:.0f}% ({focus} focus)")

    return "; ".join(parts)
