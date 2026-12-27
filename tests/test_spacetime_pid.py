import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from omni_r1 import bottleneck
from omni_r1 import evolving_rubric_reward as err
from omni_r1 import rubric_reward as rr
from omni_r1.bottleneck import (
    INTUITION_READOUT_GUIDE,
    _carrier_image_sizes,
    _compute_frame_slices,
    compute_modality_shares,
    compute_temporal_focus_mask,
    extract_intuition_log_fields,
    format_intuition_readout_block,
    merge_kept_spans,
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


class TestBottleneckCore(unittest.TestCase):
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
        q_layer = [[[1.0, 0.0]] * 8, [[1.0, 0.0]] * 8]
        k_layer = [
            [[100.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [10.0, 0.0], [1.0, 0.0], [0.0, 0.0], [0.0, 0.0]]
        ]
        w, top_idx = compute_temporal_focus_mask([(q_layer, k_layer)], list(range(6)), [6, 7], keep_frac=0.35, k_sink=2)
        self.assertEqual(len(w), 6)
        self.assertAlmostEqual(sum(w), 1.0, places=5)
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
        q_layer = [[[1.0, 0.0]] * 5, [[1.0, 0.0]] * 5]
        k_layer = [[[5.0, 0.0], [5.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]]
        av, aa = compute_modality_shares([(q_layer, k_layer)], [0, 1], [2, 3], [4])
        self.assertGreater(av, 0.9)
        self.assertAlmostEqual(av + aa, 1.0, places=4)

    def test_carrier_images_and_frame_slices(self):
        self.assertEqual(_carrier_image_sizes([[4, 16, 16]], 14), [(224, 224)] * 4)
        self.assertEqual(_carrier_image_sizes([[1, 16, 24], [1, 8, 8]], 14), [(336, 224), (112, 112)])
        self.assertEqual(_carrier_image_sizes(None, 14), [])
        slices = _compute_frame_slices([[2, 4, 4]], 8, [0.1] * 4 + [0.15] * 4)
        self.assertEqual(len(slices), 2)
        self.assertEqual((slices[0][0], slices[0][1]), (0, 4))
        self.assertEqual((slices[1][0], slices[1][1]), (4, 8))
        self.assertAlmostEqual(slices[0][2] + slices[1][2], 1.0, places=4)

    @unittest.skipUnless(HAS_TORCH, "PyTorch required for forward pre-hook test")
    def test_prefill_only_hook_never_mutates_decode(self):
        class DummyLayer(nn.Module):
            def forward(self, hidden_states, flag=None):
                return hidden_states + 1.0

        layer = DummyLayer()
        src = torch.full((2, 4), 99.0)
        handle, fired = bottleneck.register_prefill_bottleneck_hook(layer, [1, 3], src)
        try:
            out_prefill = layer(torch.zeros(1, 5, 4))
            self.assertEqual(fired[0], 1)
            self.assertTrue(torch.allclose(out_prefill[0, 1], torch.full((4,), 100.0)))
            out_decode = layer(hidden_states=torch.zeros(1, 1, 4))
            self.assertEqual(fired[0], 1)
            self.assertTrue(torch.allclose(out_decode, torch.ones(1, 1, 4)))
        finally:
            handle.remove()


class TestReadoutFormattingAndPrompts(unittest.TestCase):
    def test_format_intuition_readout_block_empty(self):
        self.assertEqual(format_intuition_readout_block(None), "")
        self.assertEqual(format_intuition_readout_block({}), "")
        self.assertEqual(format_intuition_readout_block({"l_mid": 9, "z_all": ""}), "")

    def test_format_intuition_readout_block_audio_only(self):
        intuition = {
            "l_mid": 9,
            "z_all": "A dog barks, then a man says stop.",
            "z_focus": "Loud barking followed by a sharp shout.",
            "z_speech": "Man says 'stop' in an urgent tone.",
            "kept_spans": [(0.2, 0.8), (1.4, 2.0)],
            "audio_timeline": [
                {"start": 0.0, "end": 1.0, "qk": 0.5, "text": "Dog barking."},
                {"start": 1.0, "end": 2.0, "qk": 0.3, "text": "Man shouting stop."},
                {"start": 2.0, "end": 3.0, "qk": 0.2, "text": "Quiet room tone."},
            ],
        }
        block = format_intuition_readout_block(intuition)
        self.assertIn("Audio-Bottleneck Readouts", block)
        self.assertIn("z_all", block)
        self.assertIn("Audio Timeline (Segmented H_A)", block)
        self.assertIn("[0.00s-1.00s] (QK 50%): Dog barking.", block)
        self.assertIn("z_focus, spans [0.20s-0.80s], [1.40s-2.00s]", block)
        self.assertIn("z_speech", block)

    def test_format_intuition_readout_block_omni(self):
        intuition = {
            "l_mid": 9,
            "alpha_v": 0.62,
            "alpha_a": 0.38,
            "z_v": "A woman closes a wooden door.",
            "visual_timeline": [
                {"frame": 1, "qk": 0.4, "text": "Door ajar."},
                {"frame": 2, "qk": 0.6, "text": "Door shut."},
            ],
            "z_a": "A heavy wooden thud.",
            "audio_timeline": [{"start": 0.0, "end": 1.5, "qk": 1.0, "text": "Door slam."}],
            "z_focus": "Sharp slam.",
            "z_all": "Woman shuts door producing a loud slam.",
            "kept_spans": [(0.4, 0.9)],
        }
        block = format_intuition_readout_block(intuition)
        self.assertIn("Spacetime PID Omni Readouts", block)
        self.assertIn("QK Modality Share: visual=62%, audio=38%", block)
        self.assertIn("Visual Perception (z_v)", block)
        self.assertIn("F2 (QK 60%): Door shut.", block)
        self.assertIn("Audio Perception (z_a)", block)
        self.assertIn("Joint Fusion (z_all)", block)

    def test_build_call1_messages_parity_and_injection(self):
        static = [{"category": "Grounding", "criterion": "Cite sound."}]
        comps = [f"<think>Reasoning {i}</think><answer>A</answer>" for i in range(8)]
        media = ({"type": "input_audio", "input_audio": {"data": "AA==", "format": "wav"}},)

        msg_plain = err._build_call1_messages("Q?", static, comps, media, 3, "SYS", gt_letter="A")
        txt_plain = msg_plain[1]["content"][-1]["text"]
        self.assertNotIn("How to Read Student Internal Perceptual Readouts", txt_plain)
        self.assertNotIn("Do NOT create rubrics that mention", txt_plain)

        audio_int = {
            "l_mid": 9,
            "z_all": "Siren wailing.",
            "z_focus": "Rising siren.",
            "audio_timeline": [{"start": 0.0, "end": 2.0, "qk": 1.0, "text": "Siren."}],
            "kept_spans": [(0.3, 0.9)],
        }
        msg_aud = err._build_call1_messages("Q?", static, comps, media, 3, "SYS", gt_letter="A", intuition=audio_int)
        txt_aud = msg_aud[1]["content"][-1]["text"]
        self.assertIn(INTUITION_READOUT_GUIDE, txt_aud)
        self.assertIn("Audio Timeline", txt_aud)
        self.assertIn("z_all", txt_aud)
        self.assertIn("z_focus", txt_aud)
        self.assertIn("Do NOT create rubrics that mention", txt_aud)

        omni_int = {
            "l_mid": 9,
            "alpha_v": 0.4,
            "alpha_a": 0.6,
            "z_v": "Blue car.",
            "z_a": "Horn honking.",
            "z_all": "Blue car honks.",
        }
        msg_omni = err._build_call1_messages("Q?", static, comps, media, 3, "SYS", gt_letter="A", intuition=omni_int)
        txt_omni = msg_omni[1]["content"][-1]["text"]
        self.assertIn("QK Modality Share: visual=40%, audio=60%", txt_omni)
        self.assertIn("Visual Perception (z_v)", txt_omni)
        self.assertIn("Audio Perception (z_a)", txt_omni)
        self.assertIn("Joint Fusion (z_all)", txt_omni)

    def test_extract_intuition_log_fields_compact(self):
        out = extract_intuition_log_fields({"l_mid": 9, "z_all": "hi", "z_v": "", "audio_timeline": [], "unused": 123})
        self.assertEqual(out, {"l_mid": 9, "z_all": "hi"})


class TestJudgeBackendRobustness(unittest.TestCase):
    def test_create_kwargs_openai_defaults_and_flags(self):
        with mock.patch.dict(os.environ, {"JUDGE_BACKEND": "openai"}, clear=False):
            os.environ.pop("JUDGE_MAX_TOKENS", None)
            os.environ.pop("JUDGE_DISABLE_THINKING", None)
            kw = rr._create_kwargs(reasoning_effort="low", temperature=0.2)
            self.assertEqual(kw["max_tokens"], 8192)
            self.assertEqual(kw["temperature"], 0.2)
            self.assertEqual(kw["reasoning_effort"], "low")
            self.assertNotIn("extra_body", kw)

        with mock.patch.dict(
            os.environ,
            {"JUDGE_BACKEND": "openai", "JUDGE_MAX_TOKENS": "2048", "JUDGE_DISABLE_THINKING": "true"},
            clear=False,
        ):
            kw = rr._create_kwargs(temperature=0.4)
            self.assertEqual(kw["max_tokens"], 2048)
            self.assertEqual(kw["temperature"], 0.4)
            self.assertEqual(kw["extra_body"], {"chat_template_kwargs": {"enable_thinking": False}})

    def test_parse_json_response_strips_thinking_and_fences(self):
        raw = "<think>long reasoning about {not json}</think>\n```json\n{\"R1\": \"Yes\", \"R2\": \"No\"}\n```"
        self.assertEqual(rr._parse_json_response(raw), {"R1": "Yes", "R2": "No"})
        self.assertEqual(err._strip_code_fences("<think>x</think>\n```json\n{\"a\": 1}\n```"), '{"a": 1}')
        self.assertIsNone(rr._parse_json_response("<think>truncated without closing json"))

    def test_call1_and_call2_temperature_escalation(self):
        seen_temps = []

        class FakeResp:
            def __init__(self, text):
                msg = types.SimpleNamespace(content=text)
                self.choices = [types.SimpleNamespace(message=msg, finish_reason="stop")]

        class FakeCompletions:
            def create(self, **kwargs):
                seen_temps.append(kwargs.get("temperature"))
                if len(seen_temps) == 1:
                    return FakeResp("<think>cut off")
                return FakeResp(json.dumps({
                    "new_rubrics": [{"id": "N1", "title": "Cue", "description": "Cites cue", "polarity": "positive"}],
                    "judgments": {
                        "S1": ["Yes", "No", "Yes", "No", "Yes", "No", "Yes", "No"],
                        "N1": ["Yes", "Yes", "No", "No", "Yes", "Yes", "No", "No"],
                    },
                }))

        fake_client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=FakeCompletions()))
        with mock.patch.object(err, "_get_client", return_value=fake_client), \
             mock.patch.object(err.time, "sleep", return_value=None), \
             mock.patch.dict(os.environ, {"JUDGE_BACKEND": "openai"}, clear=False):
            parsed = err._call1_generate_and_judge([], "30b-omni", None, 8, 1, max_retries=3)
        self.assertIsNotNone(parsed)
        self.assertEqual(seen_temps, [0.0, 0.2])

    def _time_outs_of_failing_requests(self, seconds, error=None, reply="not json"):
        """Time-outs of the requests sent by Call 1, Call 2 and the one-answer judge when each one fails after `seconds`."""
        clock, sent = [0.0], []

        def create(**kwargs):
            sent[-1].append(kwargs["timeout"])
            clock[0] += min(seconds, kwargs["timeout"])
            if error:
                raise error
            msg = types.SimpleNamespace(content=reply)
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg, finish_reason="stop")])

        client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)))
        with tempfile.NamedTemporaryFile(suffix=".wav") as wav, \
             mock.patch.object(err, "_get_client", return_value=client), \
             mock.patch.object(rr, "_get_client", return_value=client), \
             mock.patch.object(rr, "JUDGE_TIMEOUT", 120.0), \
             mock.patch.object(rr.time, "sleep", return_value=None), \
             mock.patch.object(rr.time, "monotonic", side_effect=lambda: clock[0]):
            rubric = {"category": "C", "criterion": "Crit", "weight": 1.0}
            for call in (lambda: err._call1_generate_and_judge([], "m", None, 8, 1),
                         lambda: err._call2_assign_weights((), "Q?", ["Crit"], "m", None),
                         lambda: rr._judge_one("p-stuck", "answer", "Q?", wav.name, [rubric], "m")):
                sent.append([])
                self.assertIsNone(call())
        return sent

    def test_request_that_times_out_is_not_sent_again(self):
        sent = self._time_outs_of_failing_requests(1e9, error=TimeoutError("Request timed out."))
        self.assertEqual(sent, [[180.0], [120.0], [120.0]])

    def test_quick_failures_are_still_retried(self):
        self.assertEqual([len(s) for s in self._time_outs_of_failing_requests(5)], [4, 4, 4])

    def test_judge_clients_do_not_retry_on_their_own(self):
        made = []
        fake = types.ModuleType("openai")
        fake.OpenAI = fake.AzureOpenAI = lambda **kw: made.append(kw) or object()
        for backend in ("gemini", "openai", "trapi"):
            env = {"JUDGE_BACKEND": backend, "TRAPI_TOKEN_FILE": "t", "TRAPI_ENDPOINT": "e"}
            with mock.patch.dict(sys.modules, {"openai": fake}), mock.patch.dict(os.environ, env), \
                 mock.patch.object(rr, "_client_pool", None), mock.patch.object(rr, "_client_iter", None):
                rr._get_client()
        self.assertGreaterEqual(len(made), 3)
        self.assertEqual({kw.get("max_retries") for kw in made}, {0})


class TestEvolvingRubricEndToEndMocked(unittest.TestCase):
    def _make_fake_client(self, captured_messages, call1_payload=None):
        def _create(**kwargs):
            msgs = kwargs["messages"]
            captured_messages.append(msgs)
            if len(msgs[1]["content"]) and "Required Output (strict JSON" in msgs[1]["content"][-1]["text"]:
                if call1_payload is None:
                    raise RuntimeError("boom")
                text = json.dumps(call1_payload)
            else:
                text = json.dumps({"weights": [0.6, 0.4]})
            msg = types.SimpleNamespace(content=text)
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg, finish_reason="stop")])

        return types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=_create)))

    def test_e2e_with_temp_jsonl_and_readouts_logged(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "a.wav"
            wav.write_bytes(b"RIFF0000WAVE")
            rubric_jsonl = Path(tmp) / "rubrics.jsonl"
            rubric_jsonl.write_text(json.dumps({
                "id": "p1",
                "audio_path": str(wav),
                "modality": "audio",
                "rubric": {
                    "rubrics": [
                        {"category": f"C{i}", "criterion": f"Crit {i}", "weight": 0.2}
                        for i in range(1, 6)
                    ]
                },
            }) + "\n")
            captured = []
            payload = {
                "new_rubrics": [{"id": "N1", "title": "Order", "description": "States order", "polarity": "positive"}],
                "judgments": {
                    "S1": ["Yes"] * 4 + ["No"] * 4,
                    "S2": ["Yes"] * 8,
                    "S3": ["No"] * 8,
                    "S4": ["Yes"] * 8,
                    "S5": ["Yes"] * 8,
                    "N1": ["Yes", "No"] * 4,
                },
            }
            fake_client = self._make_fake_client(captured, payload)
            comps = [[{"role": "assistant", "content": f"<think>T{i}</think><answer>A</answer>"}] for i in range(8)]
            intuition = {"l_mid": 9, "z_all": "Piano chord.", "z_focus": "Soft piano.", "kept_spans": [(0.1, 0.5)]}
            kwargs_list = [{
                "problem_id": "p1",
                "problem": "What instrument?",
                "audio_path": str(wav),
                "answer": "A",
                "spacetime_pid_intuition": intuition,
            } for _ in range(8)]

            rr._rubric_path_loaded = None
            rr._score_cache.clear()
            err._log_fp_cache.clear()
            with mock.patch.object(err, "_get_client", return_value=fake_client), \
                 mock.patch.object(rr, "_get_client", return_value=fake_client):
                rewards = err.evolving_rubric_reward(
                    completions=comps,
                    kwargs_list=kwargs_list,
                    reward_weight=1.0,
                    rubric_path=str(rubric_jsonl),
                    rubric_judge_model="gemini-3.1-pro-preview",
                    evolving_topk=2,
                    evolving_max_new=2,
                    evolving_system_prompt_path=str(REPO_ROOT / "data" / "evolving_rubric_system_prompt.md"),
                    output_dir=tmp,
                )
            self.assertEqual(len(rewards), 8)
            self.assertEqual(len(captured), 2)
            # Call 1 sees readouts; Call 2 stays lean (no readout guide)
            call1_txt = captured[0][1]["content"][-1]["text"]
            call2_txt = captured[1][1]["content"][-1]["text"]
            self.assertIn("Piano chord.", call1_txt)
            self.assertNotIn("Piano chord.", call2_txt)
            log_lines = (Path(tmp) / "evolving_rubrics.jsonl").read_text().strip().splitlines()
            rec = json.loads(log_lines[-1])
            self.assertEqual(rec["spacetime_pid"]["z_all"], "Piano chord.")
            self.assertEqual(rec["spacetime_pid"]["l_mid"], 9)
            for fp in err._log_fp_cache.values():
                fp.close()
            err._log_fp_cache.clear()

    def test_e2e_seed_mode_and_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "a.wav"
            wav.write_bytes(b"RIFF0000WAVE")
            captured = []
            fake_client = self._make_fake_client(captured, call1_payload=None)
            comps = [[{"role": "assistant", "content": f"<think>T{i}</think><answer>A</answer>"}] for i in range(8)]
            kwargs_list = [{
                "problem_id": "seed_p1",
                "problem": "What happens?",
                "audio_path": str(wav),
                "answer": "A",
                "spacetime_pid_intuition": {"l_mid": 9, "z_all": "Thunder."},
            } for _ in range(8)]
            err._log_fp_cache.clear()
            with mock.patch.object(err, "_get_client", return_value=fake_client), \
                 mock.patch.object(err.time, "sleep", return_value=None):
                rewards = err.evolving_rubric_reward(
                    completions=comps,
                    kwargs_list=kwargs_list,
                    reward_weight=0.3,
                    rubric_path="seed",
                    rubric_neutral=0.5,
                    rubric_judge_model="30b-omni",
                    evolving_system_prompt_path=str(REPO_ROOT / "data" / "evolving_rubric_system_prompt.md"),
                    output_dir=tmp,
                )
            self.assertEqual(rewards, [0.15] * 8)
            for fp in err._log_fp_cache.values():
                fp.close()
            err._log_fp_cache.clear()


class TestWiringAndLaunchScript(unittest.TestCase):
    def test_grpo_and_trainer_wire_spacetime_pid(self):
        grpo_src = (REPO_ROOT / "src" / "omni_r1" / "grpo.py").read_text()
        trainer_src = (REPO_ROOT / "src" / "omni_r1" / "trainer" / "grpo_trainer.py").read_text()
        for flag in (
            "use_spacetime_pid",
            "bottleneck_layer",
            "qk_layers",
            "focus_keep_frac",
            "k_sink",
            "speech_probe_enabled",
            "bottleneck_max_tokens",
            "audio_segments",
        ):
            self.assertIn(flag, grpo_src)
        self.assertIn("extract_student_bottleneck_inputs", trainer_src)
        self.assertIn("decode_intuition_from_bottleneck", trainer_src)
        self.assertIn('kw["spacetime_pid_intuition"]', trainer_src)

    def test_accuracy_reward_skips_ref_generate(self):
        import importlib
        import importlib.util

        reward_path = REPO_ROOT / "src" / "omni_r1" / "reward.py"
        stub_ds = types.SimpleNamespace(video_r1_reward=lambda **kw: 1.0 if kw["output_ans"] == kw["gt_ans"] else 0.0)
        spec = importlib.util.spec_from_file_location("_test_omni_r1_reward", reward_path)
        mod = importlib.util.module_from_spec(spec)
        with mock.patch.dict(sys.modules, {"omni_r1.load_datasets": stub_ds}):
            spec.loader.exec_module(mod)

        called = []

        def spy_ref_generate(_prompts):
            called.append(True)
            raise AssertionError("accuracy_reward must not invoke ref_generate")

        with mock.patch.dict(os.environ, {"LOG_MODE": "false"}, clear=False):
            scores = mod.accuracy_reward(
                completions=[[{"role": "assistant", "content": "<think>ok</think><answer>B</answer>"}]],
                kwargs_list=[{"problem_type": "multiple choice", "solution": "<answer>B</answer>"}],
                ref_generate=spy_ref_generate,
                reward_weight=0.9,
            )
        self.assertEqual(called, [])
        self.assertEqual(scores, [0.9])

    def test_launch_script_dry_run_both_backends(self):
        script = REPO_ROOT / "scripts" / "run_evolve_spacetime_pid.sh"
        for env_extra in (
            {"DRY_RUN": "1", "GEMINI_API_KEY": "dummy"},
            {"DRY_RUN": "1", "JUDGE_BACKEND": "openai", "OPENAI_BASE_URL": "http://127.0.0.1:8000/v1"},
        ):
            env = {**os.environ, **env_extra}
            proc = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, check=True)
            self.assertIn("--use_spacetime_pid true", proc.stdout)
            self.assertIn("--audio_segments 3", proc.stdout)
            self.assertIn("--stage1_acc_weight 0.9", proc.stdout)
            self.assertIn("--stage1_format_weight 0.1", proc.stdout)
            self.assertIn("--rubric_weight 0.5", proc.stdout)
            self.assertIn("--overthinking_weight 0.15", proc.stdout)


if __name__ == "__main__":
    unittest.main()
