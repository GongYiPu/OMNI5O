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
from omni5o.rubric_pool import SEED_RUBRICS, QuestionRubricStore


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
            self.assertNotIn("systemInstruction", gp)

            gp_sys = client.build_gemini_payload("Judge this", [str(wav)], system_prompt="System rules")
            self.assertEqual(gp_sys["systemInstruction"], {"parts": [{"text": "System rules"}]})

            op = client.build_openai_payload("Judge this", [str(wav)])
            self.assertEqual(op["model"], DEFAULT_GEMINI_MODEL)
            self.assertEqual(op["messages"][0]["content"][0]["type"], "input_audio")
            self.assertEqual(op["reasoning_effort"], "low")

            op_sys = client.build_openai_payload("Judge this", [str(wav)], system_prompt="System rules")
            self.assertEqual(op_sys["messages"][0], {"role": "system", "content": "System rules"})
            self.assertEqual(op_sys["messages"][1]["role"], "user")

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

    def test_spacetime_pid_readout_rendering(self):
        client = GeminiJudgeClient(api_keys=["k1"])
        # Audio-only segmented timeline
        aud_int = {
            "l_mid": 9,
            "z_all": "A car engine starts and idles",
            "z_focus": "An engine revving",
            "kept_spans": [(1.0, 2.5)],
            "audio_timeline": [
                {"start": 0.0, "end": 2.0, "qk": 0.25, "text": "Engine starting"},
                {"start": 2.0, "end": 4.0, "qk": 0.45, "text": "Engine revving"},
            ],
        }
        p_aud = client.build_process_prompt("What sound?", ["<think>car</think><answer>A</answer>"], aud_int, SEED_RUBRICS)
        self.assertIn("Audio Timeline (Segmented H_A):", p_aud)
        self.assertIn("[0.00s-2.00s] (QK 25%): Engine starting", p_aud)
        self.assertIn("[2.00s-4.00s] (QK 45%): Engine revving", p_aud)

        # Omni PID decoupled (visual + audio + joint + timelines)
        omni_int = {
            "l_mid": 9,
            "alpha_v": 0.36,
            "alpha_a": 0.64,
            "z_v": "A green state on a map",
            "z_v_focus": "Central highlighted state",
            "z_a": "A subway train passing",
            "z_all": "A train on a railroad track",
            "z_focus": "Train horn blowing",
            "kept_spans": [(2.0, 4.0)],
            "audio_timeline": [
                {"start": 0.0, "end": 2.0, "qk": 0.3, "text": "Low rumble"},
                {"start": 2.0, "end": 4.0, "qk": 0.7, "text": "Train passing"},
            ],
        }
        p_omni = client.build_process_prompt("What happens?", ["<think>map and train</think><answer>A</answer>"], omni_int, SEED_RUBRICS)
        self.assertIn("Spacetime PID Omni Readouts", p_omni)
        self.assertIn("visual=36%, audio=64%", p_omni)
        self.assertIn("Visual Perception (z_v): A green state on a map", p_omni)
        self.assertIn("Visual Top-35% Focus (z_v_focus): Central highlighted state", p_omni)
        self.assertIn("Audio Perception (z_a): A subway train passing", p_omni)
        self.assertIn("Joint Fusion (z_all): A train on a railroad track", p_omni)
        self.assertIn("do NOT mention z_all, z_focus, z_speech, z_v, z_a", client.build_rubric_proposal_prompt("Q?", "A", ["<think>x</think><answer>A</answer>"], [True], omni_int, SEED_RUBRICS))
        rubric_block = p_omni.split("[Active Dynamic Rubrics]:")[1].split("[Candidate Rollouts]:")[0]
        self.assertNotRegex(rubric_block, r"z_v|z_a|z_all|z_focus|audio_timeline")

        # Multi-frame video timeline replaces z_v_focus
        omni_vid = {
            **omni_int,
            "visual_timeline": [
                {"frame": 1, "qk": 0.4, "text": "Dog eating"},
                {"frame": 2, "qk": 0.6, "text": "Dog barking"},
            ],
        }
        p_vid = client.build_process_prompt("What happens?", ["<think>dog</think><answer>A</answer>"], omni_vid, SEED_RUBRICS)
        self.assertIn("Visual Frame Timeline:", p_vid)
        self.assertIn("F1 (QK 40%): Dog eating", p_vid)
        self.assertIn("F2 (QK 60%): Dog barking", p_vid)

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

    def test_evolving_rubric_system_prompt_integration(self):
        client = GeminiJudgeClient(api_keys=["k1"])
        for heading in (
            "Acoustic Grounding",
            "Temporal & Sequential Reasoning",
            "Multi-Source Disentanglement",
            "Paralinguistic & Non-Lexical Reasoning",
            "Non-Speech Acoustic Understanding",
            "Counting & Quantification",
            "Causal & Inferential Reasoning Over Audio",
            "Cross-Modal Integration",
        ):
            self.assertIn(heading, client.rubric_system_prompt)
        self.assertNotIn("positive_rubrics", client.rubric_system_prompt)
        self.assertNotIn("negative_rubrics", client.rubric_system_prompt)

        seen_calls = []

        def fake_post(url, payload, headers):
            seen_calls.append(payload)
            if "add_rubrics" in payload["contents"][0]["parts"][0]["text"]:
                return {"candidates": [{"content": {"parts": [{"text": "{\"diagnosis\": {\"mode\": \"ok\", \"reason\": \"ok\"}, \"add_rubrics\": []}"}]}}]}
            if "verdicts" in payload["contents"][0]["parts"][0]["text"]:
                return {"candidates": [{"content": {"parts": [{"text": "{\"verdicts\": [{\"id\": \"C1\", \"rubrics\": {\"R1\": \"Yes\"}, \"score\": 0.9, \"note\": \"ok\"}]}"}]}}]}
            return {"candidates": [{"content": {"parts": [{"text": "{\"scores\": [0.9]}"}]}}]}

        with patch.object(client, "_post_json", side_effect=fake_post):
            client.propose_rubrics("", "Q?", "A", ["<think>t</think><answer>A</answer>"], [True], {}, SEED_RUBRICS)
            client.grade_process_batch("", "Q?", ["<think>t</think><answer>A</answer>"], {}, SEED_RUBRICS)
            client.score_factuality_batch("missing.wav", "Q?", ["<think>t</think><answer>A</answer>"])

        self.assertIn("systemInstruction", seen_calls[0])
        self.assertEqual(seen_calls[0]["systemInstruction"]["parts"][0]["text"], client.rubric_system_prompt)
        self.assertNotIn("systemInstruction", seen_calls[1])
        self.assertNotIn("systemInstruction", seen_calls[2])

        client_oai = GeminiJudgeClient(backend="openai", api_keys=["k1"])
        seen_oai = []

        def fake_oai(url, payload, headers):
            seen_oai.append(payload)
            return {"choices": [{"message": {"content": "{\"diagnosis\": {}, \"add_rubrics\": []}"}}]}

        with patch.object(client_oai, "_post_json", side_effect=fake_oai):
            client_oai.propose_rubrics("", "Q?", "A", ["<think>t</think><answer>A</answer>"], [True], {}, SEED_RUBRICS)
        self.assertEqual(seen_oai[0]["messages"][0]["role"], "system")
        self.assertEqual(seen_oai[0]["messages"][0]["content"], client_oai.rubric_system_prompt)

        with self.assertRaises(FileNotFoundError):
            GeminiJudgeClient(api_keys=["k1"], rubric_system_prompt_path="/nonexistent/evolving_rubric_system_prompt.md")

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
        self.assertEqual(overall, [None, None])  # the judge's own scores are ignored
        self.assertEqual(notes, ["grounded", "guess"])

        no_rubrics = {"verdicts": [{"id": "C1", "score": 0.9}, {"id": "C2", "score": 0.1}]}
        for bad in (None, {"verdicts": reply["verdicts"][:1]}, {"verdicts": ["C1", "C2"]}, {"verdicts": [{}, {}]}, no_rubrics):
            with patch.object(client, "_call_json", return_value=bad):
                self.assertIsNone(client.grade_process_batch("", "Weather?", ["c1", "c2"], {}, SEED_RUBRICS))

    def test_process_score_comes_from_rubrics_unless_overall_is_asked_for(self):
        # The judge's own scores contradict its Yes/No answers on purpose
        reply = {
            "verdicts": [
                {"id": "C1", "rubrics": dict.fromkeys(("R1", "R2", "R3", "R4"), "Yes"), "score": 0.0},
                {"id": "C2", "rubrics": dict.fromkeys(("R1", "R2", "R3", "R4"), "No"), "score": 1.0},
            ]
        }
        for use_overall, want in ((False, [1.0, 0.0]), (True, [0.5, 0.5])):
            client = GeminiJudgeClient(api_keys=["k1"], use_judge_overall=use_overall)
            prompt = client.build_process_prompt("Weather?", ["c1", "c2"], {}, SEED_RUBRICS)
            self.assertEqual("process grounding score" in prompt, use_overall)
            self.assertEqual("\"score\": float" in prompt, use_overall)
            with tempfile.TemporaryDirectory() as td, patch.object(client, "_call_json", return_value=reply):
                store = QuestionRubricStore(str(Path(td) / "question_rubrics.jsonl"))
                out = store.evolve_and_score(client, "q1", "Weather?", "", "A", ["c1", "c2"], [True, False], {})
            self.assertEqual(out["scores"], want)

    def test_dropped_connection_does_not_stop_training(self):
        client = GeminiJudgeClient(api_keys=["k1"], max_retries=2)
        for error in (ConnectionResetError("reset"), http.client.IncompleteRead(b""), TimeoutError("slow")):
            with patch.object(client, "_post_json", side_effect=error), patch("omni5o.gemini_judge.time.sleep"):
                self.assertIsNone(client._call_json("prompt"))

    def test_max_tokens_and_disable_thinking_payloads(self):
        c_def = GeminiJudgeClient(api_keys=["k1"])
        self.assertEqual(c_def.build_gemini_payload("Hi")["generationConfig"]["maxOutputTokens"], 4096)
        self.assertEqual(c_def.build_openai_payload("Hi")["max_tokens"], 4096)
        self.assertNotIn("chat_template_kwargs", c_def.build_openai_payload("Hi"))

        c_oai = GeminiJudgeClient(backend="openai", api_keys=["k1"], max_tokens=8192, disable_thinking=True)
        op = c_oai.build_openai_payload("Hi")
        self.assertEqual(op["max_tokens"], 8192)
        self.assertEqual(op["chat_template_kwargs"], {"enable_thinking": False})

    def test_call_json_escalates_temperature_on_truncated_json(self):
        client = GeminiJudgeClient(backend="openai", api_keys=["k1"], max_retries=3)
        temps = []
        replies = [
            {"choices": [{"finish_reason": "length", "message": {"content": '{"verdicts": [{"id": "C1"'}}]},
            {"choices": [{"finish_reason": "length", "message": {"content": None}}]},
            {"choices": [{"finish_reason": "stop", "message": {"content": '{"ok": true}'}}]},
        ]

        def fake_post(url, payload, headers):
            temps.append(payload["temperature"])
            return replies[len(temps) - 1]

        with patch.object(client, "_post_json", side_effect=fake_post), patch("omni5o.gemini_judge.time.sleep"):
            got = client._call_json("prompt")
        self.assertEqual(got, {"ok": True})
        self.assertEqual(temps, [0.0, 0.2, 0.4])

    def test_grade_process_batch_splits_on_failure(self):
        client = GeminiJudgeClient(backend="openai", api_keys=["k1"], max_retries=1)
        calls = []

        def fake_call(prompt, audio_paths=()):
            n = prompt.count("--- C")
            calls.append(n)
            if n == 4:
                return None  # simulate truncated 4-candidate JSON
            if len(calls) == 2:
                return {
                    "verdicts": [
                        {"id": "C1", "rubrics": {"R1": "Yes", "R2": "No"}, "note": "ok1"},
                        {"id": "C2", "rubrics": {"R1": "No", "R2": "Yes"}, "note": "ok2"},
                    ]
                }
            return {
                "verdicts": [
                    {"id": "C1", "rubrics": {"R1": "Yes", "R2": "Yes"}, "note": "ok3"},
                    {"id": "C2", "rubrics": {"R1": "No", "R2": "No"}, "note": "ok4"},
                ]
            }

        with patch.object(client, "_call_json", side_effect=fake_call):
            out = client.grade_process_batch("", "Weather?", ["c1", "c2", "c3", "c4"], {}, SEED_RUBRICS)
        self.assertEqual(calls, [4, 2, 2])
        passes, overall, notes = out
        self.assertEqual(passes, {"R1": [True, False, True, False], "R2": [False, True, True, False]})
        self.assertEqual(overall, [None, None, None, None])
        self.assertEqual(notes, ["ok1", "ok2", "ok3", "ok4"])


if __name__ == "__main__":
    unittest.main()
