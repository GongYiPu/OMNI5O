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

    def test_rubric_update_uses_readouts_for_diagnosis_only(self):
        client = GeminiJudgeClient(api_keys=["k1"])
        case = {
            "question": "Which animal?", "gt": "A", "pred": "B", "correct": False, "s_proc": 0.2,
            "think": "a dog barks", "z_all": "A fox calling at night", "z_focus": "A short animal call",
        }
        prompt = client.build_rubric_update_prompt([case], SEED_RUBRICS)
        # Case lines use the same names as the readout guide
        self.assertIn("z_all: A fox calling at night", prompt)
        self.assertIn("z_focus: A short animal call", prompt)
        self.assertIn("do NOT mention z_all, z_focus, z_speech", prompt)

    def test_score_process_batch_and_fallback(self):
        client = GeminiJudgeClient(api_keys=["k1"], max_retries=1)
        intuition = {"l_mid": 9, "z_all": "rain", "z_focus": "rain", "z_speech": "", "kept_spans": []}
        fake_resp = {
            "verdicts": [
                {"id": "C1", "rubrics": {"R1": "Yes", "R2": "Yes", "R3": "Yes", "R4": "Yes"}, "score": 0.9, "note": "grounded"},
                {"id": "C2", "rubrics": {"R1": "No", "R2": "No", "R3": "No", "R4": "No"}, "score": 0.1, "note": "prior guess"},
            ]
        }
        with patch.object(client, "_call_json", return_value=fake_resp):
            scores, notes = client.score_process_batch("", "Weather?", ["c1", "c2"], intuition, SEED_RUBRICS)
        self.assertAlmostEqual(scores[0], 1.0)
        self.assertAlmostEqual(scores[1], 0.0)
        self.assertEqual(notes, ["grounded", "prior guess"])

        with patch.object(client, "_call_json", return_value=None):
            fb_scores, fb_notes = client.score_process_batch("", "Weather?", ["c1", "c2"], intuition, SEED_RUBRICS)
        self.assertEqual(fb_scores, [0.5, 0.5])
        self.assertEqual(fb_notes, ["", ""])

    def test_process_score_comes_from_rubrics_unless_overall_is_asked_for(self):
        # The judge's own scores contradict its Yes/No answers on purpose; C3 has no Yes/No answers at all
        reply = {
            "verdicts": [
                {"id": "C1", "rubrics": dict.fromkeys(("R1", "R2", "R3", "R4"), "Yes"), "score": 0.0},
                {"id": "C2", "rubrics": dict.fromkeys(("R1", "R2", "R3", "R4"), "No"), "score": 1.0},
                {"id": "C3", "score": 0.9},
            ]
        }
        for use_overall, want in ((False, [1.0, 0.0, 0.5]), (True, [0.5, 0.5, 0.9])):
            client = GeminiJudgeClient(api_keys=["k1"], use_judge_overall=use_overall)
            prompt = client.build_process_prompt("Weather?", ["c1", "c2", "c3"], {}, SEED_RUBRICS)
            self.assertEqual("process grounding score" in prompt, use_overall)
            self.assertEqual("\"score\": float" in prompt, use_overall)
            with patch.object(client, "_call_json", return_value=reply):
                scores, _ = client.score_process_batch("", "Weather?", ["c1", "c2", "c3"], {}, SEED_RUBRICS)
            for got, expected in zip(scores, want):
                self.assertAlmostEqual(got, expected)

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
            txt = payload["contents"][0]["parts"][0]["text"]
            if "prune_ids" in txt:
                return {"candidates": [{"content": {"parts": [{"text": "{\"diagnoses\": [], \"add_rubrics\": [], \"prune_ids\": []}"}]}}]}
            if "verdicts" in txt:
                return {"candidates": [{"content": {"parts": [{"text": "{\"verdicts\": [{\"id\": \"C1\", \"rubrics\": {\"R1\": \"Yes\"}, \"score\": 0.9, \"note\": \"ok\"}]}"}]}}]}
            return {"candidates": [{"content": {"parts": [{"text": "{\"scores\": [0.9]}"}]}}]}

        hc = {"question": "Q?", "gt": "A", "pred": "B", "correct": False, "s_proc": 0.2, "think": "t", "z_all": "z", "z_focus": "zf"}
        with patch.object(client, "_post_json", side_effect=fake_post):
            client.synthesize_rubric_update([hc], SEED_RUBRICS)
            client.score_process_batch("", "Q?", ["<think>t</think><answer>A</answer>"], {}, SEED_RUBRICS)
            client.score_factuality_batch("missing.wav", "Q?", ["<think>t</think><answer>A</answer>"])

        self.assertIn("systemInstruction", seen_calls[0])
        self.assertEqual(seen_calls[0]["systemInstruction"]["parts"][0]["text"], client.rubric_system_prompt)
        self.assertNotIn("systemInstruction", seen_calls[1])
        self.assertNotIn("systemInstruction", seen_calls[2])

        client_oai = GeminiJudgeClient(backend="openai", api_keys=["k1"])
        seen_oai = []

        def fake_oai(url, payload, headers):
            seen_oai.append(payload)
            return {"choices": [{"message": {"content": "{\"diagnoses\": [], \"add_rubrics\": [], \"prune_ids\": []}"}}]}

        with patch.object(client_oai, "_post_json", side_effect=fake_oai):
            client_oai.synthesize_rubric_update([hc], SEED_RUBRICS)
        self.assertEqual(seen_oai[0]["messages"][0]["role"], "system")
        self.assertEqual(seen_oai[0]["messages"][0]["content"], client_oai.rubric_system_prompt)

        with self.assertRaises(FileNotFoundError):
            GeminiJudgeClient(api_keys=["k1"], rubric_system_prompt_path="/nonexistent/evolving_rubric_system_prompt.md")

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

    def test_score_process_batch_splits_on_failure(self):
        client = GeminiJudgeClient(backend="openai", api_keys=["k1"], max_retries=1)
        calls = []

        def fake_call(prompt, audio_paths=()):
            n = prompt.count("--- C")
            calls.append(n)
            if n == 4:
                return None
            return {
                "verdicts": [
                    {"id": "C1", "rubrics": dict.fromkeys(("R1", "R2", "R3", "R4"), "Yes"), "note": "ok1"},
                    {"id": "C2", "rubrics": dict.fromkeys(("R1", "R2", "R3", "R4"), "No"), "note": "ok2"},
                ]
            }

        with patch.object(client, "_call_json", side_effect=fake_call):
            scores, notes = client.score_process_batch("", "Weather?", ["c1", "c2", "c3", "c4"], {}, SEED_RUBRICS)
        self.assertEqual(calls, [4, 2, 2])
        self.assertEqual(scores, [1.0, 0.0, 1.0, 0.0])
        self.assertEqual(notes, ["ok1", "ok2", "ok1", "ok2"])


if __name__ == "__main__":
    unittest.main()
