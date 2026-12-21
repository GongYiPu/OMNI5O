import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from omni5o.bottleneck import (
    compute_modality_shares,
    compute_temporal_focus_mask,
    merge_kept_spans,
    register_prefill_bottleneck_hook,
    resolve_layers,
    should_trigger_speech_probe,
    split_audio_windows,
)

try:
    import torch
    import torch.nn as nn

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class TestBottleneck(unittest.TestCase):
    def test_resolve_layers_auto_7b_and_3b(self):
        self.assertEqual(resolve_layers(28), (9, [7, 9, 19]))
        self.assertEqual(resolve_layers(36), (12, [9, 12, 24]))
        self.assertEqual(resolve_layers(28, l_mid=14, l_qk=[2, 10, 10, 27]), (14, [2, 10, 27]))

    def test_speech_trigger_gating(self):
        self.assertTrue(should_trigger_speech_probe("A man speaking loudly while traffic passes."))
        self.assertTrue(should_trigger_speech_probe("Two women in conversation with laughter."))
        self.assertTrue(should_trigger_speech_probe("A choir singing with a female lead vocal."))
        self.assertFalse(should_trigger_speech_probe("A frog croaks, then a bell rings."))
        self.assertFalse(should_trigger_speech_probe("Steady rain falling on a metal roof with thunder."))
        self.assertFalse(should_trigger_speech_probe("Acoustic guitar and piano playing an upbeat melody."))

    def test_temporal_focus_mask_zeros_sinks_pure_python(self):
        # 1 layer, 2 query heads, 1 kv head, seq_len=8, d=2; audio tokens m_pos=[0..5], q_pos=[6,7]
        q_layer = [
            [[1.0, 0.0]] * 8,
            [[1.0, 0.0]] * 8,
        ]
        # Give sink token 0 huge key alignment, frame 4 strong alignment, others 0
        k_layer = [
            [[100.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [10.0, 0.0], [1.0, 0.0], [0.0, 0.0], [0.0, 0.0]]
        ]
        w, top_idx = compute_temporal_focus_mask([(q_layer, k_layer)], list(range(6)), [6, 7], keep_frac=0.35, k_sink=2)
        self.assertEqual(len(w), 6)
        self.assertAlmostEqual(sum(w), 1.0, places=5)
        # Sinks 0 and 1 must be zeroed and excluded from top_idx
        self.assertEqual(w[0], 0.0)
        self.assertEqual(w[1], 0.0)
        self.assertNotIn(0, top_idx)
        self.assertNotIn(1, top_idx)
        self.assertIn(4, top_idx)

    def test_merge_kept_spans(self):
        spans = [(0.0, 0.04), (0.04, 0.08), (0.08, 0.12), (0.50, 0.54)]
        self.assertEqual(merge_kept_spans(spans, [0, 1, 3]), [(0.0, 0.08), (0.50, 0.54)])

    def test_split_audio_windows(self):
        spans = [(i * 0.04, (i + 1) * 0.04) for i in range(150)]
        w = [1.0 / 150.0] * 150
        wins = split_audio_windows(spans, w, n_segments=3)
        self.assertEqual(len(wins), 3)
        self.assertEqual((wins[0]["start_idx"], wins[0]["end_idx"]), (0, 50))
        self.assertEqual((wins[2]["start_idx"], wins[2]["end_idx"]), (100, 150))
        self.assertAlmostEqual(sum(x["qk"] for x in wins), 1.0, places=3)
        self.assertEqual(len(split_audio_windows(spans[:8], [0.125] * 8, n_segments=3)), 1)
        self.assertEqual(split_audio_windows([], [], n_segments=3), [])

    def test_compute_modality_shares_pure_python(self):
        self.assertEqual(compute_modality_shares([], [], [0, 1], [2]), (0.0, 1.0))
        self.assertEqual(compute_modality_shares([], [0, 1], [], [2]), (1.0, 0.0))
        # 1 layer, 2 query heads, 1 kv head, seq_len=5: v=[0,1], a=[2,3], r=[4]
        q_layer = [[[1.0, 0.0]] * 5, [[1.0, 0.0]] * 5]
        k_layer = [[[5.0, 0.0], [5.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]]
        av, aa = compute_modality_shares([(q_layer, k_layer)], [0, 1], [2, 3], [4])
        self.assertGreater(av, 0.9)
        self.assertAlmostEqual(av + aa, 1.0, places=4)

    @unittest.skipUnless(HAS_TORCH, "PyTorch required for forward pre-hook test")
    def test_prefill_only_hook_never_mutates_decode(self):
        class DummyLayer(nn.Module):
            def forward(self, hidden_states, flag=None):
                return hidden_states + 1.0

        layer = DummyLayer()
        src = torch.full((2, 4), 99.0)
        handle, fired = register_prefill_bottleneck_hook(layer, [1, 3], src)
        try:
            # Prefill step: seq_len = 5 (> 1) -> must inject at [1, 3]
            x_prefill = torch.zeros(1, 5, 4)
            out_prefill = layer(x_prefill)
            self.assertEqual(fired[0], 1)
            self.assertTrue(torch.allclose(out_prefill[0, 1], torch.full((4,), 100.0)))
            self.assertTrue(torch.allclose(out_prefill[0, 3], torch.full((4,), 100.0)))
            self.assertTrue(torch.allclose(out_prefill[0, 0], torch.ones(4)))

            # KV-cache decode step: seq_len = 1 -> must NOT fire or mutate
            x_decode = torch.zeros(1, 1, 4)
            out_decode = layer(hidden_states=x_decode)
            self.assertEqual(fired[0], 1)
            self.assertTrue(torch.allclose(out_decode, torch.ones(1, 1, 4)))
        finally:
            handle.remove()


if __name__ == "__main__":
    unittest.main()
