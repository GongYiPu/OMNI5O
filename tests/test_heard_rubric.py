import json
import os
import random
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from omni_r1 import heard_rubric as hr


class TestClauseSplitting(unittest.TestCase):
    def test_extract_think_body(self):
        self.assertEqual(
            hr.extract_think_body("<think>I hear rain. It is loud.</think><answer>A</answer>"),
            "I hear rain. It is loud.",
        )
        self.assertEqual(
            hr.extract_think_body("<description>ignored</description>Some sound of a bell.<answer>B</answer>"),
            "Some sound of a bell.",
        )

    def test_split_reasoning_clauses_merges_tiny_and_caps(self):
        txt = (
            "A. The audio contains the sound of a subway train arriving at a platform, "
            "while a clear voice announcement plays in the background. "
            "C. Therefore the setting is a metro station."
        )
        clauses = hr.split_reasoning_clauses(txt, max_clauses=12)
        self.assertGreaterEqual(len(clauses), 2)
        self.assertTrue(all(len(c) >= 12 for c in clauses))

        many = ". ".join(f"There is distinct acoustic event number {i} audible in the clip" for i in range(20)) + "."
        capped = hr.split_reasoning_clauses(many, max_clauses=12)
        self.assertEqual(len(capped), 12)
        self.assertIn("number 19", capped[-1])

    def test_split_cjk_and_semicolon(self):
        c = hr.split_reasoning_clauses("音频里有明显的蛙鸣声。同时背景中有流水声；因此答案是A。")
        self.assertGreaterEqual(len(c), 2)


class TestRingBufferAndTagging(unittest.TestCase):
    def test_ring_buffer_distinct_swaps_and_warmup(self):
        rb = hr.MediaKVRingBuffer(k_swaps=4)
        with tempfile.TemporaryDirectory() as td:
            paths = []
            for i in range(7):
                p = Path(td) / f"a{i}.wav"
                p.write_bytes(b"RIFF")
                paths.append(str(p))
            dataset = [{"media_path": p, "modality": "audio"} for p in paths]
            fake_prefill = lambda m, proc, path, kind: ("pack", path)
            n_warm = rb.ensure_warm(None, None, dataset, "audio", paths[0], prefill_fn=fake_prefill)
            self.assertEqual(n_warm, 4)
            swaps = rb.get_swaps("audio", paths[0], 4)
            self.assertEqual(len(swaps), 4)
            swap_paths = {s[1] for s in swaps}
            self.assertNotIn(paths[0], swap_paths)
            self.assertEqual(len(swap_paths), 4)

    def test_tag_rollout_clauses_4swap_rank1_logic(self):
        class FakeTok:
            pad_token_id = 0
            eos_token_id = 1

            def encode(self, text, add_special_tokens=False):
                return [ord(ch) % 50 + 2 for ch in text[:8]]

        rb = hr.MediaKVRingBuffer(k_swaps=4)
        for i in range(4):
            rb.push("audio", f"/fake/sw{i}.wav", f"sw{i}")

        score_table = {
            "real": [(-1.0, -1.0), (-2.5, -2.5)],   # clause 0 beats all swaps; clause 1 loses to sw2
            "sw0": [(-1.5, -1.5), (-3.0, -3.0)],
            "sw1": [(-1.2, -1.2), (-2.8, -2.8)],
            "sw2": [(-1.8, -1.8), (-2.1, -2.1)],
            "sw3": [(-1.3, -1.3), (-3.2, -3.2)],
        }
        completions = [
            "<think>The audio features frog croaking clearly. Someone is shouting loudly in the hall.</think><answer>A</answer>",
            "<think>The audio features frog croaking clearly.</think><answer>A</answer>",
        ]
        tagged = hr.tag_rollout_clauses_4swap(
            None,
            FakeTok(),
            completions,
            "/fake/real.wav",
            kind="audio",
            ring_buffer=rb,
            k_swaps=4,
            prefill_fn=lambda m, p, path, kind: "real",
            score_fn=lambda m, pad, pack, cids: score_table[pack][: len(cids)],
        )
        self.assertEqual(len(tagged), 2)
        self.assertTrue(tagged[0][0]["heard"])
        self.assertFalse(tagged[0][1]["heard"])
        self.assertAlmostEqual(tagged[0][0]["margin"], 0.2, places=4)
        self.assertAlmostEqual(tagged[0][1]["margin"], -0.4, places=4)
        # Duplicate clause in rollout 2 reuses score cleanly
        self.assertTrue(tagged[1][0]["heard"])


class TestQuotesLeakageAndScoring(unittest.TestCase):
    def test_verify_verbatim_quote(self):
        body = "I clearly hear someone shouting loudly near the microphone, while a frog croaks."
        self.assertTrue(hr.verify_verbatim_quote("someone shouting loudly", body))
        self.assertTrue(hr.verify_verbatim_quote("  SOMEONE   shouting\tloudly ", body))
        self.assertTrue(hr.verify_verbatim_quote("someone shouting ... frog croaks", body))
        self.assertFalse(hr.verify_verbatim_quote("frog croaks ... someone shouting", body))
        self.assertFalse(hr.verify_verbatim_quote("frog", body))
        self.assertFalse(hr.verify_verbatim_quote("police siren wailing", body))

    def test_has_heard_tag_leakage(self):
        self.assertTrue(hr.has_heard_tag_leakage("Do not make [NOT_HEARD] claims about birds."))
        self.assertTrue(hr.has_heard_tag_leakage("Avoid content tagged as unheard."))
        self.assertTrue(hr.has_heard_tag_leakage("不能说出没听到的警笛声"))
        self.assertFalse(hr.has_heard_tag_leakage("Do not claim that a police siren is present."))
        self.assertFalse(hr.has_heard_tag_leakage("Do not claim that people are shouting or clapping."))

    def test_evaluate_heard_rubric_response(self):
        comps = [
            "<think>I hear a frog croaking steadily. A loud police siren is wailing nearby.</think><answer>A</answer>",
            "<think>I hear a frog croaking steadily throughout the clip.</think><answer>A</answer>",
            "<think>I guess option A.</think><answer>A</answer>",
        ]
        tagged = [
            [
                {"cid": "C1", "text": "I hear a frog croaking steadily.", "heard": True},
                {"cid": "C2", "text": "A loud police siren is wailing nearby.", "heard": False},
            ],
            [{"cid": "C1", "text": "I hear a frog croaking steadily throughout the clip.", "heard": True}],
            [{"cid": "C1", "text": "I guess option A.", "heard": False}],
        ]
        parsed = {
            "negative_rubrics": [
                {
                    "id": "N1",
                    "criterion": "Do not claim that a police siren is present.",
                    "violations": {
                        "T1": "A loud police siren is wailing nearby",
                        "T2": "bogus quote not in T2",
                    },
                },
                {
                    "id": "N2",
                    "criterion": "Do not claim that a [NOT_HEARD] dog is barking.",
                    "violations": {"T1": "I hear a frog croaking"},
                },
                {
                    "id": "N3",
                    "criterion": "Do not claim that thunder is present.",
                    "violations": {"T2": "thunder booming in distance"},
                },
            ],
            "no_supporting_evidence_violations": ["T3"],
        }
        ev = hr.evaluate_heard_rubric_response(parsed, comps, rollouts_tagged=tagged, max_neg=3)
        # Only N1 survives (N2 leaked tag, N3 had 0 verified quotes) -> denom = 1 + 1 = 2
        self.assertEqual(len(ev["active_neg_rubrics"]), 1)
        self.assertEqual(ev["denom"], 2)
        self.assertEqual(ev["dropped_leak_count"], 1)
        self.assertEqual(ev["dropped_unverified_rubric_count"], 1)
        self.assertEqual(ev["verified_quotes_on_unheard"], 1)
        self.assertEqual(ev["verified_quotes_on_heard"], 0)
        self.assertAlmostEqual(ev["viol_ratios"][0], 0.5)
        self.assertAlmostEqual(ev["viol_ratios"][1], 0.0)
        self.assertAlmostEqual(ev["viol_ratios"][2], 0.5)

    def test_prompt_modes_and_derangement(self):
        comps = [
            "<think>I hear frog croaks. Police siren is wailing.</think><answer>A</answer>",
            "<think>Frog croaks in background. Dog is barking loudly.</think><answer>B</answer>",
        ]
        tagged = [
            [
                {"cid": "C1", "text": "I hear frog croaks.", "heard": True},
                {"cid": "C2", "text": "Police siren is wailing.", "heard": False},
            ],
            [
                {"cid": "C1", "text": "Frog croaks in background.", "heard": True},
                {"cid": "C2", "text": "Dog is barking loudly.", "heard": False},
            ],
        ]
        shuf = hr.derange_clause_tags(tagged, rng=random.Random(42))
        orig_flat = [it["heard"] for cl in tagged for it in cl]
        shuf_flat = [it["heard"] for cl in shuf for it in cl]
        self.assertEqual(sum(orig_flat), sum(shuf_flat))
        self.assertEqual(sum(1 for a, b in zip(orig_flat, shuf_flat) if a != b), 4)

        m_none = hr.build_heard_rubric_messages("Q?", comps, tagged, [], tag_mode="none", kind="audio")
        m_true = hr.build_heard_rubric_messages("Q?", comps, tagged, [], tag_mode="true", kind="audio")
        self.assertNotIn("[HEARD]", m_none[1]["content"][0]["text"])
        self.assertNotIn("[NOT_HEARD]", m_none[0]["content"])
        self.assertIn("[HEARD]", m_true[1]["content"][0]["text"])
        self.assertIn("[NOT_HEARD]", m_true[1]["content"][0]["text"])

    def test_heard_rubric_reward_mocked_judge_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "clip.wav"
            wav.write_bytes(b"RIFF0000WAVE")
            fake_payload = json.dumps({
                "negative_rubrics": [{
                    "id": "N1",
                    "criterion": "Do not claim that someone is shouting.",
                    "violations": {"T1": "someone is shouting loudly"},
                }],
                "no_supporting_evidence_violations": ["T2"],
            })
            fake_resp = types.SimpleNamespace(
                choices=[types.SimpleNamespace(
                    finish_reason="stop",
                    message=types.SimpleNamespace(content=fake_payload),
                )]
            )
            fake_client = mock.Mock()
            fake_client.chat.completions.create.return_value = fake_resp

            comps = [
                [{"role": "assistant", "content": "<think>Frog croaks. And someone is shouting loudly here.</think><answer>A</answer>"}],
                [{"role": "assistant", "content": "<think>Just guessing A.</think><answer>A</answer>"}],
                [{"role": "assistant", "content": "<think>Distinct rhythmic frog croaking sounds.</think><answer>A</answer>"}],
            ]
            kws = [
                {
                    "problem_id": "p1",
                    "problem": "What animal?\nA. frog\nB. dog",
                    "answer": "A",
                    "media_path": str(wav),
                    "modality": "audio",
                    "heard_clause_tags": [
                        {"cid": "C1", "text": "Frog croaks.", "heard": True},
                        {"cid": "C2", "text": "And someone is shouting loudly here.", "heard": False},
                    ],
                },
                {
                    "problem_id": "p1",
                    "problem": "What animal?\nA. frog\nB. dog",
                    "answer": "A",
                    "media_path": str(wav),
                    "modality": "audio",
                    "heard_clause_tags": [{"cid": "C1", "text": "Just guessing A.", "heard": False}],
                },
                {
                    "problem_id": "p1",
                    "problem": "What animal?\nA. frog\nB. dog",
                    "answer": "A",
                    "media_path": str(wav),
                    "modality": "audio",
                    "heard_clause_tags": [{"cid": "C1", "text": "Distinct rhythmic frog croaking sounds.", "heard": True}],
                },
            ]
            with mock.patch.dict(os.environ, {"JUDGE_BACKEND": "openai"}), \
                 mock.patch.object(hr, "_get_client", return_value=fake_client):
                rewards = hr.heard_rubric_reward(
                    completions=comps,
                    kwargs_list=kws,
                    reward_weight=0.5,
                    rubric_judge_model="Qwen3-Omni-30B-A3B-Instruct",
                    output_dir=td,
                )
            # denom = 1 (F1) + 1 (N1) = 2 -> T1: -0.25, T2: -0.25, T3: 0.0
            self.assertAlmostEqual(rewards[0], -0.25)
            self.assertAlmostEqual(rewards[1], -0.25)
            self.assertAlmostEqual(rewards[2], 0.0)
            log_file = Path(td) / "heard_rubrics.jsonl"
            self.assertTrue(log_file.exists())
            rec = json.loads(log_file.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(rec["n_active_neg"], 1)
            self.assertEqual(rec["verified_quotes_on_unheard"], 1)

    def test_launcher_dry_run(self):
        env = dict(os.environ, DRY_RUN="1", GEMINI_API_KEY="dummy")
        out = subprocess.check_output(
            ["bash", str(REPO_ROOT / "scripts/run_heard_rubric.sh")],
            env=env,
            text=True,
        )
        for flag in (
            "--reward_funcs accuracy heard_rubric",
            "--stage1_acc_weight 1.0",
            "--rubric_weight 0.5",
            "--evolving_max_new 3",
            "--heard_swap_k 4",
        ):
            self.assertIn(flag, out)


if __name__ == "__main__":
    unittest.main()
