import os
import py_compile
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class TestLaunchAndCompile(unittest.TestCase):
    def test_all_python_files_compile(self):
        py_files = sorted(list((ROOT / "src").rglob("*.py")) + list((ROOT / "scripts").rglob("*.py")))
        self.assertGreater(len(py_files), 8)
        for p in py_files:
            py_compile.compile(str(p), doraise=True)

    def test_dry_run_7b_400steps(self):
        env = dict(
            os.environ,
            GEMINI_API_KEY="dummy-test-key",
            TRAIN_GPUS="0,1,2,3",
            DRY_RUN="1",
        )
        proc = subprocess.run(
            ["bash", str(ROOT / "scripts" / "run_omni5o_7b.sh")],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        cmd = proc.stdout.strip()
        self.assertIn("--nproc_per_node=4", cmd)
        self.assertIn("-m omni5o.grpo", cmd)
        self.assertIn("--model_name_or_path /models/Qwen2.5-Omni-7B", cmd)
        self.assertIn("--training_datasets AVQA", cmd)
        self.assertIn("configs/datasets_audiorubrics.json", cmd)
        self.assertIn("--num_generations 8", cmd)
        self.assertIn("--max_completion_length 500", cmd)
        self.assertIn("--max_steps 400", cmd)
        self.assertIn("--save_steps 100", cmd)
        self.assertIn("--stage1_acc_weight 0.9", cmd)
        self.assertIn("--stage1_format_weight 0.1", cmd)
        self.assertIn("--omni5o_reward_weight 0.5", cmd)
        self.assertIn("--overthinking_weight 0.10", cmd)
        self.assertIn("--judge_model gemini-3.1-pro-preview", cmd)
        self.assertIn("--judge_reasoning low", cmd)
        self.assertIn("--decoupled_lambda 0.3", cmd)
        self.assertIn("--use_judge_overall false", cmd)
        self.assertIn("--rubric_top_k 5", cmd)
        self.assertIn("--rubric_max_new 3", cmd)
        self.assertIn("--rubric_system_prompt_path", cmd)
        self.assertIn("data/evolving_rubric_system_prompt.md", cmd)
        self.assertIn("omni5o_7b_slow_gemini31_400_seed42/question_rubrics.jsonl", cmd)
        self.assertIn("--beta 0.01", cmd)
        self.assertIn("--audio_segments 3", cmd)
        self.assertIn("omni5o_judge", cmd)

    def test_dry_run_eval_audiorubrics_and_server66(self):
        import json
        import shlex

        cfg = json.loads((ROOT / "configs" / "eval_audiorubrics.json").read_text())
        self.assertEqual([b["name"] for b in cfg["eval"]], ["MMAU", "MMAR", "MMSU"])

        for eval_task in ("audiorubrics", "server66"):
            env = dict(os.environ, EVAL_TASK=eval_task, DRY_RUN="1")
            proc = subprocess.run(
                ["bash", str(ROOT / "scripts" / "eval_omni5o_7b.sh")],
                cwd=str(ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            tokens = shlex.split(proc.stdout.strip())
            self.assertTrue(any(t.endswith("eval_task.py") for t in tokens))
            self.assertIn("--steps", tokens)
            self.assertEqual(tokens[tokens.index("--steps") + 1], "100,200,300,400")
            self.assertEqual(tokens[tokens.index("--model_path") + 1], "/models/Qwen2.5-Omni-7B")

    def test_legacy_bloat_not_imported_in_omni5o(self):
        import ast

        for p in (ROOT / "src" / "omni5o").rglob("*.py"):
            tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertFalse(alias.name.startswith("omni_r1"), f"Stale import {alias.name} in {p}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertFalse(node.module.startswith("omni_r1"), f"Stale import {node.module} in {p}")

    def test_grpo_import_when_trl_available(self):
        try:
            import trl  # noqa: F401
        except ImportError:
            self.skipTest("trl required for full grpo module import")
        sys.path.insert(0, str(ROOT / "src"))
        from omni5o.grpo import OMNI5OScriptArguments, REWARD_FUNCS_REGISTRY

        args = OMNI5OScriptArguments()
        self.assertEqual(args.judge_model, "gemini-3.1-pro-preview")
        self.assertEqual(args.decoupled_lambda, 0.3)
        self.assertFalse(args.use_judge_overall)
        self.assertEqual((args.rubric_top_k, args.rubric_max_new), (5, 3))
        self.assertIn("omni5o_judge", REWARD_FUNCS_REGISTRY)


    def test_overthinking_deadzone(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch required for reward module import")
        sys.path.insert(0, str(ROOT / "src"))
        from omni5o.reward import overthinking_penalty_reward

        short = [[{"content": "<think>The dog barks loudly.</think><answer>A</answer>"}]]
        long_words = " ".join(["sound"] * 260)
        too_long = [[{"content": f"<think>{long_words}</think><answer>A</answer>"}]]
        self.assertEqual(overthinking_penalty_reward(short, reward_weight=0.05, l_max=256), [0.0])
        self.assertLess(overthinking_penalty_reward(too_long, reward_weight=0.05, l_max=256)[0], 0.0)

    def test_accuracy_gate_math(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch required for reward module import")
        sys.path.insert(0, str(ROOT / "src"))
        from omni5o.reward import compute_accuracy_gate

        gates = compute_accuracy_gate(
            [
                {"_omni5o_s_proc": 1.0},
                {"_omni5o_s_proc": 0.0},
                {"_omni5o_s_proc": 1.0},
                {},
            ]
        )
        self.assertAlmostEqual(0.9 * gates[0], 0.9)
        self.assertAlmostEqual(0.9 * gates[1], 0.45)
        self.assertAlmostEqual(0.0 * gates[2], 0.0)
        self.assertAlmostEqual(gates[3], 1.0)


if __name__ == "__main__":
    unittest.main()
