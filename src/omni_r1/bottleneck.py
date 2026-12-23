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
from typing import Any, Dict, List, Optional, Sequence, Tuple

from omni_r1.evidence import QKRecorder, StopForward, audio_token_counts, build_token_meta, question_positions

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
