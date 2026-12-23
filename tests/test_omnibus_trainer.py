"""Integration: execute the real GRPO compute_loss with a tiny deterministic policy."""
from collections import defaultdict
from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

from omni_r1.omnibus import Omnibus, Probe
from omni_r1.trainer import grpo_trainer as grpo
from test_omnibus import Tiny, Tokenizer, Judge


class Processor(Tokenizer):
    eos_token_id = 9

    @property
    def tokenizer(self):
        return self

    def __call__(self, text, audio, **kwargs):
        assert text == ["the complete question"] and audio == ["clip"]
        return {"input_ids": torch.tensor([[0, 0]]), "attention_mask": torch.ones(1, 2).long()}


class Policy(Tiny):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(10, 2)
        self.head = nn.Linear(2, 10)

    def generate(self, **kwargs):
        return torch.tensor([[0,0,0,1,2,4,5,6,7,8,9], [0,0,0,1,3,4,5,6,7,8,9]])

    def forward(self, ids, **kwargs):
        return SimpleNamespace(logits=self.head(super().forward(self.embedding(ids))))


class TrainerTest(unittest.TestCase):
    def test_policy_grad_and_probe_do_not_change_reward(self):
        trainer = grpo.Qwen2VLGRPOTrainer.__new__(grpo.Qwen2VLGRPOTrainer)
        policy = Policy()
        trainer.processing_class = Processor()
        trainer.accelerator = SimpleNamespace(device="cpu", unwrap_model=lambda x:x, gather=lambda x:x)
        trainer.args = SimpleNamespace(device=torch.device("cpu"), past_index=-1)
        trainer.is_deepspeed_enabled = False
        trainer._metrics = defaultdict(list)
        trainer.ref_model = trainer.max_prompt_length = trainer.generation_config = None
        trainer.policy_evidence = trainer.use_vppo = trainer.use_sr1 = trainer.len_control = False
        trainer.num_generations, trainer.beta = 2, .04
        trainer.reward_funcs = [lambda **_: [1., 1.]]
        trainer.reward_processing_classes = [None]
        sample = dict(problem="q", modality="audio", media_path="file", answer="B",
                      problem_type="multiple choice", prompt=[dict(role="user", content=[])])
        engine = Omnibus(Judge(), layer=1)
        with patch.object(grpo, "unwrap_model_for_generation", return_value=nullcontext(policy)), \
             patch.object(grpo, "maybe_apply_chat_template", return_value={"prompt": "the complete question"}), \
             patch.object(grpo, "process_mm_info", return_value=(["clip"], None, None)):
            trainer.omnibus = None
            baseline = trainer.compute_loss(policy, [sample])
            trainer.omnibus = engine
            cold = trainer.compute_loss(policy, [sample])
            self.assertTrue(torch.equal(cold, baseline))
            engine.pool["audio", "test"] = Probe("test", torch.ones(2), 0., .9)
            loss = trainer.compute_loss(policy, [sample])
            self.assertGreater(loss.item(), baseline.item())
            self.assertEqual(trainer._metrics["reward"], [1., 1., 1.])
            self.assertEqual(trainer._metrics["omnibus/terms"], [0, 2])
            loss.backward()
            self.assertGreater(policy.embedding.weight.grad.norm().item(), 0.)
            self.assertEqual(policy.head.weight.grad.norm().item(), 0.)
            self.assertEqual([r.reasoning for r in engine.history], ["sound", "silent"] * 2)
            engine.history.clear()
            other = dict(sample, media_path="other", problem="q2", answer="A")
            grouped = trainer.compute_loss(policy, [sample, other])
            self.assertTrue(torch.allclose(grouped, (loss + baseline) / 2))
            self.assertEqual([(r.media, r.gold) for r in engine.history],
                             [("file", "B")] * 2 + [("other", "A")] * 2)
            self.assertEqual(trainer._metrics["omnibus/terms"][-2:], [2, 0])


if __name__ == "__main__":
    unittest.main()
