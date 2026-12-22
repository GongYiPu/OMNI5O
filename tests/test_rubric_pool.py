import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from omni5o.rubric_pool import (
    SEED_RUBRICS,
    QuestionRubricStore,
    accept_new_rubrics,
    process_scores,
    select_discriminative,
)


class FakeJudge:
    """Scripted judge: `proposal` is what it proposes, `marks` maps a rubric title to its Yes/No list."""

    def __init__(self, proposal, marks, overall=None, n=4):
        self.proposal, self.marks, self.n = proposal, marks, n
        self.overall = overall or [None] * n
        self.seen_rubrics = None

    def propose_rubrics(self, audio_path, question, gt, completions, correct, intuition, current, max_new):
        self.seen_rubrics = current
        return self.proposal

    def grade_process_batch(self, audio_path, question, completions, intuition, rubrics):
        if self.marks is None:
            return None
        passes = {r["id"]: self.marks.get(r["title"], [True] * self.n) for r in rubrics}
        return passes, self.overall, [""] * self.n


def visit(store, judge, problem_id="q1", question="Which animal?", step=1):
    return store.evolve_and_score(
        judge, problem_id, question, "", "A", ["c"] * judge.n, [True, True, False, False], {}, step=step
    )


def rubric(title, criterion=None, weight=0.25):
    return {"title": title, "category": "events", "criterion": criterion or f"Checks {title}.", "weight": weight}


class TestQuestionRubrics(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.path = str(Path(td.name) / "run" / "question_rubrics.jsonl")

    def test_new_question_starts_from_seeds(self):
        rubrics, visits, next_id = QuestionRubricStore(self.path).rubrics_for("q1", "Which animal?")
        self.assertEqual([r["id"] for r in rubrics], ["R1", "R2", "R3", "R4"])
        self.assertAlmostEqual(sum(r["weight"] for r in rubrics), 1.0)
        self.assertEqual((visits, next_id), (0, 5))
        # No Ceiling Trap: finer audio-supported details are permitted
        self.assertIn("must NOT be penalized", rubrics[0]["criterion"])
        # Readouts are reference information for the judge, never part of a rubric
        for r in SEED_RUBRICS:
            self.assertNotRegex(r["title"] + r["criterion"], r"(?i)z_all|z_focus|z_speech|l_mid|readout")

    def test_each_question_evolves_its_own_set_and_keeps_it(self):
        store = QuestionRubricStore(self.path)
        # "Pitch" separates the four answers, "Echo" does not; every seed is passed by all of them
        judge = FakeJudge({"add_rubrics": [rubric("Echo"), rubric("Pitch")]}, {"Pitch": [True, False, False, False]})
        out = visit(store, judge)
        # R1 (0.35) + R2 (0.25) always count alongside discriminative Pitch (0.25), normalized over 0.85
        for got, want in zip(out["scores"], [1.0, 0.6 / 0.85, 0.6 / 0.85, 0.6 / 0.85]):
            self.assertAlmostEqual(got, want)
        self.assertEqual(store.pop_stats(), [1, 2, 1, 0, 0])
        self.assertEqual(store.pop_stats(), [0, 0, 0, 0, 0])

        # Another rank (a second store on the same file) finds this question's set, anchors included
        rank1 = QuestionRubricStore(self.path)
        rubrics, visits, next_id = rank1.rubrics_for("q1", "Which animal?")
        self.assertEqual([r["title"] for r in rubrics][2:], ["Pitch"])
        self.assertEqual([r["id"] for r in rubrics], ["R1", "R2", "R6"])
        self.assertAlmostEqual(sum(r["weight"] for r in rubrics), 1.0)
        self.assertEqual((visits, next_id), (1, 7))
        # A different question is untouched, even when it shares the problem_id
        self.assertEqual(len(rank1.rubrics_for("q2", "Which animal?")[0]), 4)
        self.assertEqual(len(rank1.rubrics_for("q1", "Which instrument?")[0]), 4)

        # Second visit on the other rank starts from the kept set, and the first rank then sees the result
        judge2 = FakeJudge({"add_rubrics": [rubric("Rhythm")]}, {"Rhythm": [True, True, False, False]})
        self.assertEqual(visit(rank1, judge2, step=9)["visit"], 2)
        self.assertEqual([r["id"] for r in judge2.seen_rubrics], ["R1", "R2", "R6"])
        self.assertEqual([r["id"] for r in store.rubrics_for("q1", "Which animal?")[0]], ["R1", "R2", "R7"])

    def test_rubrics_that_separate_nothing_leave_the_set_unchanged(self):
        store = QuestionRubricStore(self.path)
        out = visit(store, FakeJudge({"add_rubrics": [rubric("Echo")]}, {}))
        self.assertEqual([r["id"] for r in store.rubrics_for("q1", "Which animal?")[0]], ["R1", "R2", "R3", "R4"])
        # All rubrics pass for everyone, so no answer is preferred
        self.assertEqual(out["scores"], [1.0] * 4)
        # Only a judge asked for its own score (use_judge_overall) can still order them
        out = visit(store, FakeJudge({"add_rubrics": [rubric("Echo")]}, {}, overall=[0.9, 0.5, 0.5, 0.1]))
        for got, want in zip(out["scores"], [0.95, 0.75, 0.75, 0.55]):
            self.assertAlmostEqual(got, want)

    def test_judge_failures_are_neutral_and_counted(self):
        store = QuestionRubricStore(self.path)
        out = visit(store, FakeJudge(None, {"Reasoning Focus on Decisive Evidence": [True, False, True, False]}))
        # R1 (0.35) + R2 (0.25) always count alongside discriminative R3 (0.20), normalized over 0.80
        for got, want in zip(out["scores"], [1.0, 0.6 / 0.8, 1.0, 0.6 / 0.8]):
            self.assertAlmostEqual(got, want)
        self.assertEqual(store.pop_stats(), [1, 0, 1, 1, 0])
        before = store.rubrics_for("q1", "Which animal?")
        out = visit(store, FakeJudge({"add_rubrics": [rubric("Pitch")]}, None))
        self.assertEqual((out["scores"], out["judge_ok"]), ([0.5] * 4, False))
        self.assertEqual(store.rubrics_for("q1", "Which animal?"), before)
        self.assertEqual(store.pop_stats(), [1, 0, 0, 0, 1])

    def test_unfinished_line_is_read_once_complete(self):
        store = QuestionRubricStore(self.path)
        visit(store, FakeJudge({"add_rubrics": [rubric("Pitch")]}, {"Pitch": [True, False, False, False]}))
        line = Path(self.path).read_bytes().replace(b'"problem_id": "q1"', b'"problem_id": "q9"')
        reader = QuestionRubricStore(self.path)
        with open(self.path, "ab") as f:
            f.write(line[:40])
        self.assertEqual(reader.rubrics_for("q9", "Which animal?")[1], 0)
        with open(self.path, "ab") as f:
            f.write(line[40:])
        self.assertEqual(reader.rubrics_for("q9", "Which animal?")[1], 1)

    def test_accept_new_rubrics_filters_and_bounds(self):
        proposals = [
            "not a dict",
            {"title": "No criterion"},
            rubric("Reasoning Focus on Decisive Evidence"),  # title already used by a seed
            rubric("Focus", "Agrees with z_focus."),  # a readout is not a rubric
            rubric("VisCheck", "Matches z_v perception."),
            rubric("AudCheck", "Matches z_a perception."),
            rubric("Timeline", "Matches audio_timeline event."),
            rubric("Pitch", weight=25),
            rubric("Pitch", "Same title again."),
            rubric("Rhythm", weight="high"),
            rubric("Order", weight=-1),
            rubric("One too many"),
        ]
        got = accept_new_rubrics(proposals, SEED_RUBRICS, next_id=5, max_new=3, step=7)
        self.assertEqual([(r["id"], r["title"], r["weight"]) for r in got],
                         [("R5", "Pitch", 0.5), ("R6", "Rhythm", 0.25), ("R7", "Order", 0.25)])
        self.assertEqual(accept_new_rubrics(None, SEED_RUBRICS, 5, 3), [])

    def test_selection_prefers_even_splits(self):
        rubrics = [{"id": f"R{i}", "weight": w} for i, w in ((1, 0.4), (2, 0.1), (3, 0.3), (4, 0.2))]
        passes = {"R1": [True] * 4, "R2": [True, True, False, False], "R3": [True, False, False, False]}
        self.assertEqual([r["id"] for r in select_discriminative(rubrics, passes, 5)], ["R2", "R3"])
        self.assertEqual([r["id"] for r in select_discriminative(rubrics, passes, 1)], ["R2"])
        self.assertEqual(process_scores([], {}, [0.2, None]), [0.2, 0.5])

    def test_anchors_always_participate_in_current_scoring(self):
        store = QuestionRubricStore(self.path)
        judge = FakeJudge(
            None,
            {
                "Auditory Evidence Identification & Grounding": [False] * 4,
                "Cross-Cue Verification & Anti-Prior Consistency": [False] * 4,
                "Reasoning Focus on Decisive Evidence": [True, True, False, False],
                "Reasoning Clarity, Flow & Answer Consistency": [True] * 4,
            },
        )
        out = visit(store, judge)
        # R1 (0.35) and R2 (0.25) are both False for all rollouts, yet still dilute R3 (0.20) over 0.80
        for got, want in zip(out["scores"], [0.2 / 0.8, 0.2 / 0.8, 0.0, 0.0]):
            self.assertAlmostEqual(got, want)


if __name__ == "__main__":
    unittest.main()
