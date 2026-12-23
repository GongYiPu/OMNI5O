"""CPU regression tests for OMNIBUS. No network or pretrained model needed."""
import json
import os
from pathlib import Path
import tempfile
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from omni_r1.omnibus import Omnibus, Probe, Response, fit_probe, held_out
from omni_r1.omnibus_judge import MultimodalJudge


class Tokenizer:
    # Include delimiters broken into pieces and attached to newlines.
    pieces = ["<th", "ink>\n", "sound", "silent", "\n</", "think>", "<answer>", "B", "</answer>", "pad"]

    def decode(self, ids, **_):
        return "".join(self.pieces[int(i)] for i in ids)

    def batch_decode(self, batch, **kwargs):
        return [self.decode(row, **kwargs) for row in batch]


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        block = nn.Module()
        block.self_attn = nn.Module()
        block.self_attn.o_proj = nn.Linear(2, 2, bias=False)
        block.mlp = nn.Linear(2, 2, bias=False)
        self.layers = nn.ModuleList([block])

    def forward(self, h):
        block = self.layers[0]
        return block.mlp(block.self_attn.o_proj(h))


class Judge:
    def __init__(self):
        self.calls = 0
        self.reject = False

    def propose(self, mistakes, previous):
        assert all(not held_out(r.media) and r.answer != r.gold for r in mistakes)
        self.calls += 1
        return ["grounding", "order", "grounding"]

    def label(self, rows, criteria):
        assert criteria == ["grounding", "order"]
        return [[0 if self.reject else int(r.reasoning == "sound"), None] for r in rows]


def examples():
    # Only one answer per question, no counterfactual or manual candidate pairs.
    groups = {False: [], True: []}
    for i in range(150):
        path = f"/example/{i}.wav"
        groups[held_out(path)].append(path)
    rows = []
    for group in groups.values():
        assert len(group) >= 12
        for i, path in enumerate(group[:12]):
            rows.append(Response(path, "audio", f"q{i}", "A", "B", "sound" if i % 2 else "silent",
                                 torch.tensor([1. if i % 2 else -1., 0.])))
    return rows


class OmnibusTest(unittest.TestCase):
    def test_next_step_uses_fitted_head_to_update_student(self):
        engine = Omnibus(Judge(), interval=1, layer=1)
        model = Tiny()
        projection = model.layers[0].self_attn.o_proj
        with torch.no_grad():
            projection.weight.copy_(torch.eye(2))
        proc = SimpleNamespace(tokenizer=Tokenizer())

        def rollout(rows):
            ids = torch.tensor([[0, 1, 2 if r.reasoning == "sound" else 3, 4, 5, 6, 7, 8, 9]
                                for r in rows])
            features = torch.stack([r.hidden for r in rows])[:, None].expand(-1, ids.size(1), -1)
            with engine.reader(model, proc, ids, ids != 9) as reader:
                model(features)
            samples = [dict(problem=r.question, modality=r.modality, media_path=r.media, answer=r.gold)
                       for r in rows]
            return engine.auxiliary(reader, samples, proc.tokenizer.batch_decode(ids), 1)

        history = examples()
        self.assertEqual(rollout(history)[1], 0)
        with tempfile.TemporaryDirectory() as tmp:
            engine.on_step_end(SimpleNamespace(output_dir=tmp), SimpleNamespace(global_step=1), None)
        probe = engine.pool["audio", "grounding"]
        frozen = probe.w.clone()
        current = [replace(history[1], gold="B", media="/new.wav", question="new question")]
        loss, count = rollout(current)
        self.assertEqual(count, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=1.)
        loss.backward()
        optimizer.step()
        self.assertLess(rollout(current)[0].item(), loss.item())
        self.assertTrue(torch.equal(frozen, probe.w))
        self.assertEqual(engine.judge.calls, 1)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            self.assertEqual(probe.logits(current[0].hidden).dtype, torch.float32)

    def test_refresh_uses_accepted_head_and_evicts(self):
        judge = Judge()
        engine = Omnibus(judge, interval=2)
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(output_dir=tmp, process_index=0, world_size=1)
            engine.history.extend(examples())
            engine.on_step_end(args, SimpleNamespace(global_step=1), None)
            self.assertEqual(judge.calls, 0)
            engine.on_step_end(args, SimpleNamespace(global_step=2), None)
            self.assertEqual(len(engine.pool), 1)
            self.assertEqual(len(engine.history), 0)
            head = engine.pool["audio", "grounding"]
            self.assertEqual(head.auc, 1)
            self.assertGreater(head.logits(torch.tensor([1., 0.])).item(), 0)
            engine.history.extend(examples())
            engine.on_save(args, SimpleNamespace(global_step=3), None)
            resumed = Omnibus(judge, interval=2)
            resumed.restore(Path(tmp) / "checkpoint-3", 0, 1)
            self.assertEqual(len(resumed.history), 24)
            self.assertTrue(torch.equal(head.w, resumed.pool["audio", "grounding"].w))
            judge.reject = True
            resumed.on_step_end(args, SimpleNamespace(global_step=4), None)
            self.assertEqual(resumed.pool, {})
            self.assertEqual(resumed.version, 2)
            self.assertEqual(judge.calls, 2)

    def test_unseen_recordings_not_refit(self):
        rows = examples()
        labels = [int(r.reasoning == "sound") ^ int(held_out(r.media)) for r in rows]
        probe, audit = fit_probe("x", rows, labels, .75)
        self.assertIsNone(probe)
        self.assertEqual(audit["auc"], 0.)
        self.assertEqual(audit["reason"], "below_auc")
        with self.assertRaises(ValueError):
            fit_probe("x", rows, [1] * 3, .75)
        with self.assertRaises(ValueError):
            fit_probe("x", rows, ["true"] * len(rows), .75)

    def test_single_answer_multi_criteria_gradient(self):
        model = Tiny()
        engine = Omnibus(Judge(), layer=1)
        tok = Tokenizer()
        ids = torch.tensor([[0,1,2,4,5,6,7,8,9], [0,1,3,4,5,6,7,8,9]])
        h = torch.randn(2, 12, 2, requires_grad=True)
        with engine.reader(model, SimpleNamespace(tokenizer=tok), ids, ids != 9) as reader:
            checkpoint(model, h, use_reentrant=False)
        self.assertEqual(reader.texts, ["sound", "silent"])
        samples = [dict(problem="q", answer="B", media_path="audio1", modality="audio")]
        texts = tok.batch_decode(ids)
        texts[1] = texts[1].replace("B", "A")
        self.assertEqual(engine.auxiliary(reader, samples, texts, 2)[0].item(), 0.)
        for name, w in [("a", [1., 0.]), ("b", [0., 1.])]:
            engine.pool["audio", name] = Probe(name, torch.tensor(w), 0., .9)
        loss, n = engine.auxiliary(reader, samples, texts, 2)
        self.assertEqual(n, 2)
        self.assertTrue(torch.allclose(loss, .05 * torch.nn.functional.softplus(-reader.hidden[0]).mean()))
        loss.backward()
        self.assertTrue(all(not r.hidden.requires_grad for r in engine.history))
        self.assertTrue(all(p.w.grad is None for p in engine.pool.values()))
        self.assertEqual((h.grad.abs().sum(-1) > 0).nonzero().tolist(), [[0, 5]])
        self.assertGreater(model.layers[0].self_attn.o_proj.weight.grad.norm().item(), 0.)
        self.assertEqual(len(model.layers[0].self_attn.o_proj._forward_hooks), 0)

    def test_incomplete_reasoning_abstains(self):
        engine = Omnibus(Judge(), layer=1, site="mlp")
        model = Tiny()
        ids = torch.tensor([[0,1,2,6,7,8]])
        proc = SimpleNamespace(tokenizer=Tokenizer())
        with engine.reader(model, proc, ids, torch.ones_like(ids)) as reader:
            model(torch.randn(1, 6, 2))
        self.assertEqual(reader.spans, [None])
        self.assertEqual(engine.auxiliary(reader, [{}], ["truncated"], 1)[1], 0)
        self.assertFalse(engine.history)

    def test_judge_receives_media_and_text_only(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, OMNIBUS_JUDGE_URL="http://localhost/test"), patch("requests.post") as post:
            media = Path(tmp) / "sample.wav"
            media.write_bytes(b"test")
            row = Response(str(media), "audio", "q", "gold_secret", "wrong", "natural", torch.ones(3))
            judge = MultimodalJudge("local")
            def answer(data):
                post.return_value.json.return_value = {"choices": [{"message": {"content": json.dumps(data)}}]}
            answer({"criteria": ["c"]})
            self.assertEqual(judge.propose([row], []), ["c"])
            self.assertIn("gold_secret", str(post.call_args))
            answer({"labels": [[0]]})
            self.assertEqual(judge.label([row], ["c"]), [[0]])
            payload = post.call_args.kwargs["json"]["messages"][0]["content"]
            self.assertEqual(payload[0]["type"], "input_audio")
            self.assertIn("natural", str(payload))
            self.assertNotIn("gold_secret", str(payload))
            self.assertNotIn("hidden", str(payload))
            answer(["first", "second"])
            self.assertEqual(judge.propose([row], []), ["first", "second"])
            for bad in ([{"value": "1"}], ["1"], [True], [1, 0], [], [2], [[0], [1]]):
                answer(bad)
                with self.assertLogs("omni_r1.omnibus_judge", level="WARNING"):
                    self.assertEqual(judge.label([row], ["c"]), [[None]])
            answer([0, "1"])
            with self.assertLogs("omni_r1.omnibus_judge", level="WARNING"):
                self.assertEqual(judge.label([row], ["a", "b"]), [[0, None]])
            answer(1)
            self.assertEqual(judge.label([row], ["c"]), [[1]])
            post.reset_mock()
            post.return_value.json.side_effect = [
                {"choices": [{"message": {"content": json.dumps(v)}}]}
                for v in ([1, None], [0, 1])
            ]
            other = replace(row, reasoning="distinct_second")
            self.assertEqual(judge.label([row, other], ["a", "b"]), [[1, None], [0, 1]])
            self.assertEqual(post.call_count, 2)
            first, second = map(str, post.call_args_list)
            self.assertIn("natural", first)
            self.assertNotIn("distinct_second", first)
            self.assertNotIn("natural", second)
            self.assertIn("distinct_second", second)


if __name__ == "__main__":
    unittest.main()
