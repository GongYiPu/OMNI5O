import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from omni5o.rubric_pool import SEED_RUBRICS, DynamicRubricPool


class TestRubricPool(unittest.TestCase):
    def test_seed_and_hard_case_filtering(self):
        with tempfile.TemporaryDirectory() as td:
            pool_p = Path(td) / "rubric_pool.json"
            pool = DynamicRubricPool(str(pool_p), capacity=5)
            self.assertEqual(pool.version, 0)
            self.assertEqual(len(pool.active_rubrics()), 4)
            self.assertEqual(len(pool.active_rubrics()), len(SEED_RUBRICS))
            self.assertAlmostEqual(sum(r["weight"] for r in pool.active_rubrics()), 1.0, places=5)
            by_id = {r["id"]: r for r in pool.active_rubrics()}
            # No Ceiling Trap: finer audio-supported details are permitted
            self.assertIn("must NOT be penalized", by_id["R1"]["criterion"])
            # R3 grades the candidate's <think> (varies within a group)
            self.assertIn("candidate's <think>", by_id["R3"]["criterion"].lower())
            # Readouts are reference information for the judge, never part of a rubric
            for r in SEED_RUBRICS:
                self.assertNotRegex(r["title"] + r["criterion"], r"(?i)z_all|z_focus|z_speech|l_mid|readout")
            # R4 covers AudioRubrics reasoning clarity & answer consistency
            self.assertIn("R4", by_id)

            # Grounded correct rollout -> should NOT be recorded
            self.assertFalse(pool.record_hard_case({"correct": True, "s_proc": 0.9, "question": "q1"}))
            # Suspected lucky prior guess -> MUST be recorded
            self.assertTrue(pool.record_hard_case({"correct": True, "s_proc": 0.35, "question": "q2"}))
            # Wrong rollout -> MUST be recorded
            self.assertTrue(pool.record_hard_case({"correct": False, "s_proc": 0.8, "question": "q3"}))
            self.assertEqual(pool.total_hard_cases(), 2)

    def test_offline_update_capacity_and_reload(self):
        with tempfile.TemporaryDirectory() as td:
            pool_p = Path(td) / "rubric_pool.json"
            pool = DynamicRubricPool(str(pool_p), capacity=4)
            for i in range(5):
                pool.record_hard_case({"correct": False, "s_proc": 0.2, "question": f"q{i}"})

            fake_judge = MagicMock()
            fake_judge.synthesize_rubric_update.return_value = {
                "diagnoses": [{"case": 1, "mode": "acoustic_hallucination"}],
                "add_rubrics": [
                    {"title": "Word Count Accuracy", "category": "speech", "criterion": "Verify exact spoken word counts against the original audio.", "weight": 0.3},
                    {"title": "Transient vs Background", "category": "events", "criterion": "Distinguish brief foreground sounds from steady noise.", "weight": 0.3},
                ],
                "prune_ids": ["R1", "R3"],  # R1 is protected, R3 can be pruned
            }
            ev = pool.maybe_update_with_judge(step=50, judge_client=fake_judge, min_cases=4)
            self.assertIsNotNone(ev)
            self.assertEqual(ev["version"], 1)
            active_ids = {r["id"] for r in pool.active_rubrics()}
            self.assertIn("R1", active_ids)
            self.assertIn("R2", active_ids)
            self.assertNotIn("R3", active_ids)
            self.assertLessEqual(len(active_ids), 4)

            # Second instance simulating another distributed rank reloads cleanly
            rank1_pool = DynamicRubricPool(str(pool_p), capacity=4)
            self.assertEqual(rank1_pool.version, 1)
            self.assertEqual([r["id"] for r in rank1_pool.active_rubrics()], [r["id"] for r in pool.active_rubrics()])


if __name__ == "__main__":
    unittest.main()
