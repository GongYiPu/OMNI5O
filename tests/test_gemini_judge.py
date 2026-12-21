import http.client
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from omni5o.gemini_judge import (
    DEFAULT_GEMINI_MODEL,
    GeminiJudgeClient,
    _parse_json_safe,
    combine_decoupled_scores,
)
from omni5o.rubric_pool import SEED_RUBRICS


class TestGeminiJudge(unittest.TestCase):
    def test_parse_json_and_fences(self):
        raw = "<think>reasoning</think>\n```json\n{\"scores\": [0.9, 0.2]}\n```"
        self.assertEqual(_parse_json_safe(raw), {"scores": [0.9, 0.2]})

    def test_decoupled_combination(self):
        self.assertAlmostEqual(combine_decoupled_scores(1.0, 0.0, lam=0.3), 0.7)
        self.assertAlmostEqual(combine_decoupled_scores(0.8, 0.4, lam=0.3), 0.68)

    def test_payload_builders_native_and_openai(self):
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "sample.wav"
            wav.write_bytes(b"RIFFdummywavdata")
            client = GeminiJudgeClient(api_keys=["k1", "k2"])
            self.assertEqual(client.model, DEFAULT_GEMINI_MODEL)

            gp = client.build_gemini_payload("Judge this", [str(wav)])
            self.assertEqual(gp["contents"][0]["parts"][0]["inlineData"]["mimeType"], "audio/wav")
            self.assertEqual(gp["contents"][0]["parts"][1]["text"], "Judge this")
            self.assertEqual(gp["generationConfig"]["thinkingConfig"]["thinkingLevel"], "LOW")

            op = client.build_openai_payload("Judge this", [str(wav)])
            self.assertEqual(op["model"], DEFAULT_GEMINI_MODEL)
            self.assertEqual(op["messages"][0]["content"][0]["type"], "input_audio")
            self.assertEqual(op["reasoning_effort"], "low")

    def test_prompt_decoupling_no_ch2_in_factuality(self):
        client = GeminiJudgeClient(api_keys=["k1"])
        fact_p = client.build_factuality_prompt("What sound?", ["<think>a dog</think><answer>A</answer>"])
        self.assertNotIn("z_all", fact_p)
        self.assertNotIn("Audio-Bottleneck", fact_p)

        intuition = {
            "l_mid": 9,
            "z_all": "A dog barking outdoors",
            "z_focus": "A dog barking loudly",
            "z_speech": "",
            "kept_spans": [(0.2, 0.8)],
        }
        proc_p = client.build_process_prompt("What sound?", ["<think>dog bark</think><answer>A</answer>"], intuition, SEED_RUBRICS)
        self.assertIn("A dog barking outdoors", proc_p)
        self.assertIn("A dog barking loudly", proc_p)
        self.assertIn("R1", proc_p)
        self.assertNotIn("Pre-Answer Option Entropy", proc_p)
        self.assertIn("Asymmetric Judging Rule", proc_p)
        self.assertIn("deeper-layer refinement", proc_p)
        self.assertIn("How to Read Student Internal Perceptual Readouts", proc_p)
        self.assertIn("top-35% time frames", proc_p)
        self.assertNotIn("L_mid On-Demand Speech Probe (z_speech):", proc_p)
        # Readouts are reference information: the audio decides, and disagreeing with z is not a fault by itself
        self.assertIn("NOT grading criteria", proc_p)
        self.assertNotIn("contradicts z_all", proc_p)
        rubric_block = proc_p.split("[Active Dynamic Rubrics]:")[1].split("[Candidate Rollouts]:")[0]
        self.assertNotRegex(rubric_block, r"z_all|z_focus|z_speech|L_mid")

        intuition["z_speech"] = "Speaker says open the door"
        proc_p2 = client.build_process_prompt("What words?", ["<think>door</think><answer>B</answer>"], intuition, SEED_RUBRICS)
        self.assertIn("Speaker says open the door", proc_p2)

    def test_rubric_proposal_prompt(self):
        client = GeminiJudgeClient(api_keys=["k1"])
        z = {"l_mid": 9, "z_all": "A fox calling at night", "z_focus": "A short animal call", "kept_spans": []}
        answers = ["<think>a fox screams</think><answer>A</answer>", "<think>a dog barks</think><answer>B</answer>"]
        prompt = client.build_rubric_proposal_prompt("Which animal?", "A", answers, [True, False], z, SEED_RUBRICS)
        self.assertIn("[Ground Truth]: A", prompt)
        self.assertIn("C1 [Answer: A, correct]", prompt)
        self.assertIn("C2 [Answer: B, wrong]", prompt)
        self.assertIn("AT MOST 3", prompt)
        # Readouts help the diagnosis but never become a criterion
        self.assertIn("(z_all): A fox calling at night", prompt)
        self.assertIn("A short animal call", prompt)
        self.assertIn("do NOT mention z_all, z_focus, z_speech", prompt)
        # The grading call must not see the ground truth or which answers were right
        grading = client.build_process_prompt("Which animal?", answers, z, SEED_RUBRICS)
        self.assertNotIn("Ground Truth", grading)
        self.assertNotIn(", correct]", grading)
        self.assertNotIn("Attended Audio Spans:", grading)

        # Rollout-level kept_spans_i appear in candidate headers for both prompts when provided
        z_roll = {**z, "rollout_kept_spans": [[(0.1, 0.45), (1.2, 1.6)], []]}
        proc_roll = client.build_process_prompt("Which animal?", answers, z_roll, SEED_RUBRICS)
        self.assertIn("C1 [Answer: A | Attended Audio Spans: [0.10s-0.45s], [1.20s-1.60s]]", proc_roll)
        self.assertIn("C2 [Answer: B]", proc_roll)
        prop_roll = client.build_rubric_proposal_prompt("Which animal?", "A", answers, [True, False], z_roll, SEED_RUBRICS)
        self.assertIn("C1 [Answer: A, correct | Attended Audio Spans: [0.10s-0.45s], [1.20s-1.60s]]", prop_roll)
        self.assertIn("C2 [Answer: B, wrong]", prop_roll)
        rubric_block = proc_roll.split("[Active Dynamic Rubrics]:")[1].split("[Candidate Rollouts]:")[0]
        self.assertNotIn("Attended Audio Spans", rubric_block)

    def test_grade_process_batch(self):
        client = GeminiJudgeClient(api_keys=["k1"], max_retries=1)
        reply = {
            "verdicts": [  # out of order, mixed key styles, R3 graded for one candidate only
                {"id": "C2", "rubrics": {"r1": "no", "R2 (Anti-Prior)": "No", "R3": "Yes"}, "score": 0.1, "note": "guess"},
                {"id": "C1", "rubrics": {"R1": "Yes", "R2": "Yes"}, "score": 0.9, "note": "grounded"},
            ]
        }
        with patch.object(client, "_call_json", return_value=reply):
            passes, overall, notes = client.grade_process_batch("", "Weather?", ["c1", "c2"], {}, SEED_RUBRICS)
        self.assertEqual(passes, {"R1": [True, False], "R2": [True, False]})
        self.assertEqual(overall, [0.9, 0.1])
        self.assertEqual(notes, ["grounded", "guess"])

        for bad in (None, {"verdicts": reply["verdicts"][:1]}, {"verdicts": ["C1", "C2"]}, {"verdicts": [{}, {}]}):
            with patch.object(client, "_call_json", return_value=bad):
                self.assertIsNone(client.grade_process_batch("", "Weather?", ["c1", "c2"], {}, SEED_RUBRICS))

    def test_dropped_connection_does_not_stop_training(self):
        client = GeminiJudgeClient(api_keys=["k1"], max_retries=2)
        for error in (ConnectionResetError("reset"), http.client.IncompleteRead(b""), TimeoutError("slow")):
            with patch.object(client, "_post_json", side_effect=error), patch("omni5o.gemini_judge.time.sleep"):
                self.assertIsNone(client._call_json("prompt"))


if __name__ == "__main__":
    unittest.main()
