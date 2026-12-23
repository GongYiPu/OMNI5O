"""OMNIBUS. One binary probe per criterion; a frozen pool between optimizer steps."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import logging
import os
from pathlib import Path
import re

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from transformers import TrainerCallback

logger = logging.getLogger(__name__)


@dataclass
class Response:
    media: str
    modality: str
    question: str
    gold: str
    answer: str
    reasoning: str
    hidden: torch.Tensor  # one detached CPU vector from the actual policy forward


@dataclass
class Probe:
    criterion: str
    w: torch.Tensor
    b: float
    auc: float

    def logits(self, h):
        # Keep the validated float32 map even inside a bf16 policy forward.
        with torch.autocast(device_type=h.device.type, enabled=False):
            return h.float() @ self.w.to(h.device) + self.b


def held_out(media):
    # The assignment must not depend on criterion, window, rank or question.
    return int(hashlib.sha256(os.path.realpath(media).encode()).hexdigest(), 16) % 5 == 0


def fit_probe(criterion, rows, labels, min_auc):
    """Return the very same affine map evaluated on held-out responses, or None."""
    if len(rows) != len(labels):
        raise ValueError("OMNIBUS labels must align with individual responses")
    fit_ids, val_ids = [], []
    for i, (r, label) in enumerate(zip(rows, labels)):
        if label is None:
            continue
        if type(label) is not int or label not in (0, 1):
            raise ValueError("Expected 0, 1 or null")
        (val_ids if held_out(r.media) else fit_ids).append(i)
    counts = {"fit": len(fit_ids), "heldout": len(val_ids),
              "unscored": len(rows) - len(fit_ids) - len(val_ids)}
    for ids in (fit_ids, val_ids):
        if {labels[i] for i in ids} != {0, 1}:
            return None, dict(counts, reason="missing_class")
    h = torch.stack([r.hidden.detach().float().cpu() for r in rows])
    if h.ndim != 2 or not torch.isfinite(h).all():
        raise ValueError("Invalid hidden states")
    x = h[fit_ids].numpy().astype(np.float64)
    mean, scale = x.mean(0), x.std(0)
    scale[scale < 1e-7] = 1.
    fit = LogisticRegression(C=.003, class_weight="balanced", max_iter=500)
    fit.fit((x - mean) / scale, [labels[i] for i in fit_ids])
    w = fit.coef_[0] / scale
    probe = Probe(criterion, torch.tensor(w, dtype=torch.float32),
                  float(fit.intercept_[0] - w @ mean), 0.)
    probe.auc = float(roc_auc_score([labels[i] for i in val_ids],
                                    probe.logits(h[val_ids]).numpy()))
    counts.update(auc=probe.auc)
    if probe.auc <= min_auc:
        return None, dict(counts, reason="below_auc")
    return probe, dict(counts, reason="accepted")


class ReasoningReader:
    """Temporary hook on the gradient-enabled policy call only, never on generation or ref."""
    def __init__(self, model, tokenizer, ids, valid, layer, site):
        suffix = f"layers.{layer - 1}." + {"attn": "self_attn.o_proj", "mlp": "mlp"}[site]
        targets = [m for n, m in model.named_modules()
                   if (n == suffix or n.endswith("." + suffix)) and "visual" not in n
                   and "audio_tower" not in n and "talker" not in n]
        if len(targets) != 1:
            raise ValueError(f"Expected one decoder {suffix}, found {len(targets)}")
        self.module = targets[0]
        self.spans, self.texts = [], []
        self.hidden = None
        self.width = ids.size(1)
        for tokens, mask in zip(ids.tolist(), valid.tolist()):
            tokens = tokens[:sum(mask)]
            # Separately tokenized delimiters can differ from generated ones (e.g. '>\n').
            pieces = tokenizer.batch_decode([[i] for i in tokens], skip_special_tokens=False,
                                            clean_up_tokenization_spaces=False)
            match = re.search(r"<think>(.*?)</think>", "".join(pieces), re.S)
            span, text = None, ""
            if match and "<answer>" not in match[1]:
                offsets = np.cumsum([0] + [len(p) for p in pieces])
                start = int(np.searchsorted(offsets, match.start(1), side="left"))
                end = int(np.searchsorted(offsets, match.end(1), side="right")) - 1
                if end > start:
                    text = tokenizer.decode(tokens[start:end], skip_special_tokens=True).strip()
                    if text:
                        span = (start, end)
            self.spans.append(span)
            self.texts.append(text)

    def _capture(self, module, args, output):
        if self.hidden is not None:
            raise RuntimeError("OMNIBUS policy reader called more than once")
        if not output.requires_grad:
            raise RuntimeError("OMNIBUS needs trainable upstream layers and non-reentrant checkpointing")
        if output.size(0) != len(self.spans) or output.size(1) < self.width:
            raise RuntimeError("OMNIBUS policy sequence does not match rollouts")
        tail = output[:, -self.width:]
        self.hidden = torch.stack([
            tail[i, span[0]:span[1]].float().mean(0) if span else tail[i, 0].float() * 0
            for i, span in enumerate(self.spans)
        ])

    def __enter__(self):
        self.hook = self.module.register_forward_hook(self._capture)
        return self

    def __exit__(self, exc, *_):
        self.hook.remove()
        if exc is None and self.hidden is None:
            raise RuntimeError("OMNIBUS did not observe a policy forward")


class Omnibus(TrainerCallback):
    def __init__(self, judge, interval=50, weight=.05, min_auc=.75, layer=25, site="attn"):
        if interval <= 0 or layer < 1 or site not in ("attn", "mlp"):
            raise ValueError("Invalid OMNIBUS interval, layer or site")
        if not 0 <= min_auc <= 1 or not 0 <= weight < float("inf"):
            raise ValueError("Invalid OMNIBUS threshold or weight")
        self.judge = judge
        self.interval, self.weight, self.min_auc = interval, weight, min_auc
        self.layer, self.site = layer, site
        self.pool = {}  # (modality, criterion) -> Probe
        self.history = []
        self.version = 0

    def reader(self, model, processor, ids, valid):
        return ReasoningReader(model, processor.tokenizer, ids, valid, self.layer, self.site)

    def auxiliary(self, reader, samples, completions, group_size):
        """Judge labels fit probes only. Encourage desirable criteria on correct responses."""
        if len(samples) * group_size != len(completions) or len(reader.texts) != len(completions):
            raise ValueError("Mismatched prompt and rollout counts")
        hidden = reader.hidden
        cached = hidden.detach().float().cpu()
        eligible = defaultdict(list)
        for i, (text, reasoning) in enumerate(zip(completions, reader.texts)):
            if not reasoning:
                continue
            sample = samples[i // group_size]
            kind = sample["modality"]
            if kind == "video" and sample.get("use_audio_in_video"):
                kind = "video+audio"
            match = re.search(r"<answer>\s*(.*?)\s*</answer>", text, re.S)
            answer = match[1].strip() if match else ""
            media = sample.get("media_path") or sample["audio_path"]
            r = Response(media, kind, sample["problem"], str(sample["answer"]).strip(),
                         answer, reasoning, cached[i].clone())
            self.history.append(r)
            # Correctness is a mask, never the training label of a rubric.
            if answer and answer.casefold() == r.gold.casefold():
                eligible[kind].append(i)
        terms = []
        for (kind, _), probe in self.pool.items():
            if eligible[kind]:
                terms.append(F.softplus(-probe.logits(hidden[eligible[kind]])))
        if not terms:
            return hidden.new_zeros(()), 0
        values = torch.cat(terms)
        return self.weight * values.mean(), values.numel()

    def refresh(self, rows):
        """One pass of discovery, response labeling, fitting and exact-head validation."""
        updated = dict(self.pool)
        audit = []
        by_modality = defaultdict(list)
        for row in rows:
            by_modality[row.modality].append(row)
        for kind, batch in by_modality.items():
            previous = [c for k, c in self.pool if k == kind]
            mistakes = [r for r in batch if not held_out(r.media)
                        and r.answer.casefold() != r.gold.casefold()]
            proposed = self.judge.propose(mistakes, previous) if mistakes else []
            criteria = list(dict.fromkeys(previous + [s.strip() for s in proposed if s.strip()]))
            if not criteria:
                continue
            labels = self.judge.label(batch, criteria)
            if len(labels) != len(batch) or any(len(row) != len(criteria) for row in labels):
                raise ValueError("Judge matrix does not match responses and criteria")
            for c, ys in zip(criteria, zip(*labels)):
                probe, stats = fit_probe(c, batch, list(ys), self.min_auc)
                key = (kind, c)
                if probe is None:
                    updated.pop(key, None)
                else:
                    updated[key] = probe
                audit.append(dict(modality=kind, criterion=c, **stats))
        self.pool = updated
        self.version += 1
        return audit

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % self.interval:
            return
        distributed = dist.is_initialized() and dist.get_world_size() > 1
        main = not distributed or dist.get_rank() == 0
        chunks = [self.history]
        if distributed:
            chunks = [None] * dist.get_world_size() if main else None
            dist.gather_object(self.history, chunks, dst=0)
        result = [None]
        if main:
            try:
                audit = self.refresh([r for chunk in chunks for r in chunk])
                record = dict(step=state.global_step, version=self.version, size=len(self.pool),
                              responses=sum(map(len, chunks)), probes=audit)
                path = Path(args.output_dir) / "omnibus.jsonl"
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a") as stream:
                    print(json.dumps(record, ensure_ascii=False), file=stream)
                logger.info("OMNIBUS %s", record)
                result[0] = (self.version, self.pool)
            except Exception as error:
                result[0] = f"{type(error).__name__}: {error}"
        if distributed:
            dist.broadcast_object_list(result, src=0)
        if isinstance(result[0], str):
            raise RuntimeError("OMNIBUS refresh failed: " + result[0])
        self.version, self.pool = result[0]
        self.history.clear()

    def on_save(self, args, state, control, **kwargs):
        folder = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"omnibus-{args.process_index}.pt"
        payload = dict(config=(self.layer, self.site, self.interval, self.min_auc, args.world_size),
                       version=self.version, pool=[(k, vars(p)) for k, p in self.pool.items()],
                       history=[vars(r) for r in self.history])
        torch.save(payload, path.with_suffix(".tmp"))
        os.replace(path.with_suffix(".tmp"), path)

    def restore(self, folder, rank, world_size):
        data = torch.load(Path(folder) / f"omnibus-{rank}.pt", map_location="cpu", weights_only=True)
        if data["config"] != (self.layer, self.site, self.interval, self.min_auc, world_size):
            raise ValueError("OMNIBUS checkpoint and training settings differ")
        self.version = data["version"]
        self.pool = {k: Probe(**p) for k, p in data["pool"]}
        self.history = [Response(**r) for r in data["history"]]
