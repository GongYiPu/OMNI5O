"""Tests for the evidence + teacher-rubric pipeline (design §18).

Standard library only, with a fake teacher API; the attention test needs torch and
is skipped without it.

    python -m unittest discover -s tests -v
"""
import importlib.util
import json
import os
import random
import sys
import tempfile
import types
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from omni_r1 import rubric_reward as rr  # noqa: E402
from omni_r1 import teacher_rubric as tr  # noqa: E402
from omni_r1.evidence import (  # noqa: E402
    attention_evidence, audio_token_counts, build_token_meta, mma_attention_mask, question_positions,
    reasoning_span, resolve_cards, rollout_cards,
)
from omni_r1.teacher_rubric import CriterionVerdict, EditOperation, RubricItem  # noqa: E402


class FakeClient:
    """Stands in for the OpenAI-compatible teacher API: replies with handler(system, content)."""

    def __init__(self, handler):
        self.handler, self.calls = handler, []
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._create))

    def _create(self, model, messages, **kw):
        system, content = messages[0]["content"], messages[1]["content"]
        self.calls.append((system, content))
        txt = self.handler(system, content)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=txt))])


def verdict_json(verdict, score=None, ids=("E1",), span="", reason="checked"):
    return json.dumps({"verdict": verdict, "score": float(verdict if score is None else score),
                       "evidence_ids": list(ids), "answer_span": span, "reason": reason})


def V(score, abstain=False):
    return CriterionVerdict("x", int(score >= 0.5), score, [], "", "", "m", {}, abstain)


class PatchedAPI(unittest.TestCase):
    def setUp(self):
        self._client = rr._get_client
        self._sleep = mock.patch.object(tr.time, "sleep", lambda *_: None)
        self._sleep.start()
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        rr._get_client = self._client
        self._sleep.stop()
        self.tmp.cleanup()

    def use(self, handler):
        fake = FakeClient(handler)
        rr._get_client = lambda: fake
        return fake

    def media(self, name="a.wav"):
        p = self.dir / name
        p.write_bytes(b"RIFF....WAVEfake")
        return str(p)


# --- test_token_mapping ------------------------------------------------------------------

class TestTokenMapping(unittest.TestCase):
    def test_image_video_audio(self):
        ids = [1, 9] + [100] * 6 + [9, 2] + [101] * 8 + [3] + [102] * 5 + [4]
        metas = build_token_meta(ids, {"image": 100, "video": 101, "audio": 102},
                                 image_grid_thw=[(1, 4, 6)], video_grid_thw=[(2, 4, 4)], video_fps=[1.0])
        img = [m for m in metas if m.modality == "image"]
        vid = [m for m in metas if m.modality == "video"]
        aud = [m for m in metas if m.modality == "audio"]
        self.assertEqual((len(img), len(vid), len(aud)), (6, 8, 5))          # merged grids: 2x3, 2x2x2
        self.assertEqual([m.token_index for m in img][:2], [2, 3])
        self.assertEqual((img[4].h, img[4].w, img[4].bbox_norm), (1, 1, (1 / 3, 0.5, 2 / 3, 1.0)))
        self.assertTrue(all(0 <= v <= 1 for m in img + vid for v in m.bbox_norm))
        self.assertEqual((vid[4].t, vid[4].start, vid[4].end), (1, 2.0, 4.0))  # 2 frames / token at 1 fps
        self.assertAlmostEqual(aud[3].start, 0.12)
        self.assertAlmostEqual(aud[3].end, 0.16)

    def test_grid_mismatch_raises(self):
        with self.assertRaises(ValueError):
            build_token_meta([100] * 7, {"image": 100}, image_grid_thw=[(1, 4, 6)])

    def test_question_positions(self):
        ids = [5, 6, 100, 100, 7, 8, 9, 10, 11, 99, 12]
        self.assertEqual(question_positions(ids, [70, 8, 9, 10, 71], [2, 3], 99), [4, 5, 6, 7, 8])
        self.assertEqual(question_positions(ids, [1, 2], [2, 3], 99), [4, 5, 6, 7, 8])  # fallback

    def test_reasoning_span(self):
        tagged = ["<", "think", ">", "\n", "a", " dog", "\n</", "think", ">\n", "<answer>", "B", "</answer>", "<|im_end|>"]
        self.assertEqual(reasoning_span(tagged), (3, 7))                          # tags split over tokens
        self.assertEqual(reasoning_span(["<think>", "a", " b"]), (1, 3))          # truncated: runs to the end
        self.assertEqual(reasoning_span(["I", " hear", "<answer>", "B", "</answer>"]), (0, 2))  # no tags
        self.assertEqual(reasoning_span(["<think>", "</think>", "<answer>"]), (0, 0))           # empty
        self.assertEqual(reasoning_span([]), (0, 0))

    def test_audio_token_counts(self):
        self.assertEqual(audio_token_counts([1000, 3000]), [250, 750])           # 25 tokens per second


# --- test_evidence_resolver -----------------------------------------------------------------

class TestEvidenceResolver(unittest.TestCase):
    @staticmethod
    def image(gh=4, gw=4):
        return build_token_meta([100] * (gh * gw), {"image": 100}, image_grid_thw=[(1, gh * 2, gw * 2)])

    def test_empty(self):
        self.assertEqual(resolve_cards([0.0] * 16, self.image()), [])
        self.assertEqual(resolve_cards([], []), [])

    def test_image_region_and_sink_filter(self):
        w = [0.01] * 16
        w[5] = w[6] = 0.4          # cells (1, 1) and (1, 2)
        w[15] = 0.9                # attention sink (massive norm)
        norms = [1.0] * 16
        norms[15] = 50.0
        cards = resolve_cards(w, self.image(), token_norms=norms, cfg={"top_k": 2, "context": 0})
        self.assertEqual([c.card_id for c in cards], ["E1"])
        self.assertEqual(cards[0].anchor["bbox_norm"], [0.25, 0.25, 0.75, 0.5])
        self.assertGreater(cards[0].score["mass"], 0.8)
        self.assertEqual(cards[0].provenance["token_indices"], [5, 6])

    def test_nms_and_max_cards(self):
        w = [0.0] * 16
        w[0], w[10] = 0.5, 0.4     # separate hot cells; context boxes [0,0,.5,.5] / [.25,.25,1,1], IoU 1/12
        both = resolve_cards(w, self.image(), cfg={"top_k": 2, "min_mass": 0.0})
        self.assertEqual(len(both), 2)
        self.assertEqual(len(resolve_cards(w, self.image(), cfg={"top_k": 2, "min_mass": 0.0, "nms_iou": 0.05})), 1)
        self.assertEqual(len(resolve_cards(w, self.image(), cfg={"top_k": 2, "min_mass": 0.0, "max_cards": 1})), 1)

    def test_audio_segments_merge_small_gaps(self):
        metas = build_token_meta([102] * 50, {"audio": 102})
        w = [0.001] * 50
        for j in (10, 11, 12, 15, 16, 17):
            w[j] = 0.2
        merged = resolve_cards(w, metas, cfg={"top_k": 6, "audio_pad": 0.0})
        self.assertEqual([(c.anchor["start"], c.anchor["end"]) for c in merged], [(0.4, 0.72)])
        split = resolve_cards(w, metas, cfg={"top_k": 6, "audio_pad": 0.0, "audio_gap": 0.05})
        self.assertEqual(sorted((c.anchor["start"], c.anchor["end"]) for c in split), [(0.4, 0.52), (0.6, 0.72)])

    def test_head_agreement(self):
        w = [0.0] * 16
        w[5] = 1.0
        focused = [0.0] * 16
        focused[5] = 1.0
        cards = resolve_cards(w, self.image(), head_weights=[focused, [1 / 16] * 16], cfg={"top_k": 1})
        self.assertEqual(cards[0].score["head_agreement"], 0.5)

    def test_new_spatial_modality_uses_regions_and_nms(self):
        metas = [replace(m, modality="depth") for m in self.image()]
        weights = [0.0] * 16
        weights[0], weights[10] = 0.6, 0.4
        cards = resolve_cards(weights, metas, cfg={"top_k": 2, "nms_iou": 0.05})
        self.assertEqual(len(cards), 1)
        self.assertEqual(cards[0].modality, "depth")
        self.assertEqual(cards[0].anchor, {"item": 0, "bbox_norm": [0.0, 0.0, 0.5, 0.5]})
        self.assertEqual(cards[0].provenance["token_indices"], [0])
        self.assertEqual(cards[0].score["mass"], 0.6)

    def test_new_temporal_modality_uses_segments(self):
        metas = [replace(m, modality="imu") for m in
                 build_token_meta([102] * 50, {"audio": 102})]
        weights = [0.001] * 50
        for i in (10, 11, 12, 15, 16, 17):
            weights[i] = 0.2
        cards = resolve_cards(weights, metas, cfg={"top_k": 6, "temporal_pad": 0.0,
                                                  "temporal_gap": 0.05})
        self.assertEqual([c.modality for c in cards], ["imu", "imu"])
        self.assertEqual(sorted((c.anchor["start"], c.anchor["end"]) for c in cards),
                         [(0.4, 0.52), (0.6, 0.72)])

    def test_spatiotemporal_focus_preserves_segment_scoring(self):
        # Two disjoint times, with the earlier segment carrying more total mass.
        metas = build_token_meta([101] * 12, {"video": 101},
                                 video_grid_thw=[(3, 4, 4)], video_fps=[2.0])
        for modality in ("video", "thermal"):
            with self.subTest(modality=modality):
                cards = resolve_cards([0.6, 0.1, 0.1, 0.1] + [0.0] * 4 + [0.4, 0.0, 0.0, 0.0],
                                      [replace(m, modality=modality) for m in metas],
                                      cfg={"top_t": 2, "top_k": 1, "context": 0})
                self.assertEqual(len(cards), 2)
                self.assertEqual(cards[0].anchor, {"item": 0, "start": 0.0, "end": 1.0,
                                                   "bbox_norm": [0.0, 0.0, 0.5, 0.5]})
                self.assertEqual(cards[0].provenance["token_indices"], [0, 1, 2, 3])
                self.assertAlmostEqual(cards[0].score["mass"], 0.69231)

    def test_temporal_segments_respect_real_gaps(self):
        metas = build_token_meta([102] * 2, {"audio": 102})
        metas[1] = replace(metas[1], start=5.0, end=5.04)
        cards = resolve_cards([0.5, 0.5], metas, cfg={"audio_pad": 0.0})
        self.assertEqual([(c.anchor["start"], c.anchor["end"]) for c in cards],
                         [(0.0, 0.04), (5.0, 5.04)])

    def test_mixed_modalities_and_items_keep_separate_cards(self):
        base = self.image(1, 1)[0]
        metas = [replace(base, token_index=10, modality="depth"),
                 replace(base, token_index=11, modality="depth", item=1),
                 replace(base, token_index=12, modality="thermal", start=0.0, end=1.0)]
        cards = resolve_cards([0.5, 0.3, 0.2], metas)
        self.assertEqual([(c.card_id, c.modality, c.anchor["item"]) for c in cards],
                         [("E1", "depth", 0), ("E2", "depth", 1), ("E3", "thermal", 0)])
        self.assertEqual([c.provenance["token_indices"] for c in cards], [[10], [11], [12]])

    def test_missing_or_inconsistent_geometry_is_rejected(self):
        base = self.image(1, 2)
        with self.assertRaisesRegex(ValueError, "coordinates"):
            resolve_cards([1.0], [replace(base[0], bbox_norm=None)])
        with self.assertRaisesRegex(ValueError, "coordinate axes"):
            resolve_cards([0.5, 0.5], [base[0], replace(base[1], start=0.0, end=1.0)])


# --- test_teacher_judge_schema -----------------------------------------------------------

class TestTeacherJudge(PatchedAPI):
    item = RubricItem("C1", "The response names the barking dog.", pass_condition="mentions the barking dog")
    cards = [{"card_id": "E1", "modality": "audio", "anchor": {"start": 0.0, "end": 1.0},
              "content": {}, "score": {"confidence": 0.5}}]

    def test_retry_then_valid(self):
        replies = iter(["not json", verdict_json(1, 0.9, ("E1", "E9"), "a dog barks")])
        fake = self.use(lambda s, c: next(replies))
        v = tr.TeacherJudge("m", max_retries=1).judge(self.item, self.cards, "I hear a dog barks loudly.",
                                                     self.media(), "audio", "s1")
        self.assertEqual((v.verdict, v.score, v.evidence_ids, v.answer_span, v.abstain),
                         (1, 0.9, ["E1"], "a dog barks", False))
        self.assertEqual(len(fake.calls), 2)
        system, content = fake.calls[1]
        self.assertTrue(system.startswith("You are a strict multimodal rubric judge"))
        self.assertEqual(content[0]["text"], "[M0] full input")      # cards+full mode attaches the media
        self.assertEqual(json.loads(content[-1]["text"])["criterion"], self.item.criterion)

    def test_span_and_inconsistent_score_sanitized(self):
        self.use(lambda s, c: verdict_json(1, 0.2, span="not in the answer"))
        v = tr.TeacherJudge("m").judge(self.item, self.cards, "a dog", self.media(), "audio")
        self.assertEqual((v.score, v.answer_span), (1.0, ""))

    def test_invalid_schema_abstains_without_caching(self):
        fake = self.use(lambda s, c: json.dumps({"verdict": 2}))
        judge = tr.TeacherJudge("m", max_retries=1)
        v = judge.judge(self.item, self.cards, "a dog", self.media(), "audio")
        self.assertTrue(v.abstain and v.reason.startswith("judge_failed"))
        self.assertEqual((len(fake.calls), len(judge.cache)), (2, 0))

    def test_insufficient_evidence_is_neutral(self):
        self.use(lambda s, c: verdict_json(0, ids=(), reason="insufficient_evidence"))
        v = tr.TeacherJudge("m", evidence_mode="cards").judge(self.item, [], "a dog", "", "audio")
        self.assertTrue(v.abstain)
        self.assertEqual(tr.compute_rubric_reward([self.item], {"C1": v}, 0.5), 0.5)

    @staticmethod
    def policy_card(start, end, cid="E1"):
        return {"card_id": cid, "modality": "audio", "anchor": {"item": 0, "start": start, "end": end},
                "score": {"confidence": 0.4}, "source": "policy"}

    def test_judge_sees_media_question_answer_and_policy_cards(self):
        fake = self.use(lambda s, c: verdict_json(1, ids=("E1", "M0")))
        cut = lambda path, modality, key: ({"type": "input_audio", "input_audio": {"data": f"clip {key}"}},)  # noqa: E731
        with mock.patch.object(tr, "_cut_parts", cut):
            v = tr.TeacherJudge("m").judge(self.item, [self.policy_card(2.0, 3.0)], "a dog barks", self.media(),
                                           "audio", "s1", question="Which animal?")
        self.assertEqual(v.evidence_ids, ["E1", "M0"])
        system, content = fake.calls[0]
        self.assertIn("attended to while reading the question and writing its reasoning", system)
        texts = [p.get("text", "") for p in content]
        self.assertEqual(texts[0], "[M0] full input")
        self.assertEqual(texts[2], "[E1] audio evidence (attended by the answering model): audio 2.00-3.00s")
        self.assertIn('"start": 2.0', content[3]["input_audio"]["data"])          # the card's own clip
        payload = json.loads(content[-1]["text"])
        self.assertEqual((payload["question"], payload["answer"]), ("Which animal?", "a dog barks"))
        self.assertEqual(payload["evidence_cards"][0]["source"], "policy")

    def test_cache_keys_on_card_spans(self):
        fake = self.use(lambda s, c: verdict_json(1))
        judge = tr.TeacherJudge("m", evidence_mode="cards")
        for start in (2.0, 2.0, 5.0):                                         # same text, other attention
            judge.judge(self.item, [self.policy_card(start, start + 1)], "a dog", "", "audio", "s1", "Q?")
        self.assertEqual(len(fake.calls), 2)


# --- test_teacher_editor_validation --------------------------------------------------------

class TestValidator(unittest.TestCase):
    cards = [{"card_id": "E1", "modality": "audio", "anchor": {"start": 12.0, "end": 13.0}, "content": {}, "score": {}}]
    current = [RubricItem("S1", "The response identifies the rattling sound.", pass_condition="mentions a rattle sound"),
               RubricItem("S2", "The response explains why the rattle implies a snake.", pass_condition="links rattle to snake"),
               RubricItem("S3", "The response rules out the bird option.", pass_condition="explains why not a bird")]
    gt = {"letter": "B", "text": "snake"}

    def op(self, **kw):
        base = dict(op="ADD", new_criterion={"criterion": "The response notes the door slam near 12.3 s.",
                                             "modality": "audio", "pass_condition": "mentions a door slam sound",
                                             "polarity": "positive", "weight": 0.2},
                    evidence_anchor={"card_id": "E1"}, reason="uncovered", supporting_rollouts=["r1"])
        base.update(kw)
        return EditOperation(**base)

    def check(self, op, **kw):
        return tr.RubricValidator().check(op, self.current, self.cards, self.gt, **kw)

    def crit(self, text):
        return {"criterion": text, "pass_condition": "mentions it explicitly", "polarity": "positive"}

    def test_add_ok(self):
        self.assertIsNone(self.check(self.op(), allow_free_anchor=False))

    def test_add_without_anchor_rejected(self):
        self.assertEqual(self.check(self.op(evidence_anchor=None)), "ungrounded")

    def test_anchor_outside_cards_only_ok_with_full_media(self):
        op = self.op(evidence_anchor={"start": 30.0, "end": 31.0})
        self.assertEqual(self.check(op, allow_free_anchor=False), "ungrounded")
        self.assertIsNone(self.check(op, allow_free_anchor=True))

    def test_answer_leakage_rejected(self):
        self.assertEqual(self.check(self.op(new_criterion=self.crit("The response selects option B."))), "answer_leakage")
        self.assertIsNone(self.check(self.op(new_criterion=self.crit("The response does not choose a distractor."))))

    def test_duplicate_and_atomic(self):
        self.assertEqual(self.check(self.op(new_criterion=self.crit("The response identifies the rattling sound clearly."))),
                         "duplicate")
        self.assertEqual(self.check(self.op(new_criterion=self.crit("The response names the dog. It counts the barks."))),
                         "not_atomic")
        self.assertIsNone(self.check(self.op(new_criterion=self.crit("The response cites a cue (e.g. a bark) at 12 s."))))

    def test_delete_rules(self):
        delete = self.op(op="DELETE", criterion_id="S1", new_criterion=None)
        self.assertEqual(self.check(delete, stats={"S1": {"pass_rate": 1.0, "abstain_rate": 0.0}}), "saturated_kept")
        self.assertIsNone(self.check(delete, stats={"S1": {"pass_rate": 0.4, "abstain_rate": 1.0}}))
        self.assertEqual(self.check(self.op(op="DELETE", criterion_id="S9", new_criterion=None)), "unknown_criterion")

    def test_split_merge_reweight_unsupported(self):
        self.assertEqual(self.check(self.op(op="SPLIT", criterion_id="S1", new_criterion={"items": [{}]})), "bad_split")
        self.assertEqual(self.check(self.op(op="MERGE", criterion_id="S1", new_criterion={"merge_ids": ["S7"]})),
                         "bad_merge_ids")
        self.assertEqual(self.check(self.op(op="REWEIGHT", criterion_id="S1", new_criterion={"weight": -1})), "bad_weight")
        self.assertIsNone(self.check(self.op(op="REWEIGHT", criterion_id="S1", new_criterion={"weight": 0.3})))
        self.assertEqual(self.check(self.op(reason="")), "unsupported")

    def test_metrics(self):
        items = [RubricItem("A", "a"), RubricItem("B", "b"), RubricItem("C", "c")]
        verdicts = {"A": [V(1), V(0)], "B": [V(1), V(0)], "C": [V(1), V(1)]}
        m = tr.RubricValidator.metrics(items, verdicts, self.cards)
        self.assertEqual((m["redundancy"], m["coverage"]), (1.0, 0.0))     # A == B; nothing cites E1
        self.assertAlmostEqual(m["discrimination"], (0.25 + 0.25 + 0) / 3, places=4)


# --- test_reward / memory / operations --------------------------------------------------------

class TestRewardMemoryOps(unittest.TestCase):
    def test_reward_weights_polarity_abstain(self):
        items = [RubricItem("A", "a", weight=3), RubricItem("B", "b", weight=1, polarity="negative"),
                 RubricItem("C", "c", weight=0), RubricItem("D", "d", weight=5, status="deleted")]
        self.assertAlmostEqual(tr.compute_rubric_reward(items, {"A": V(1.0), "B": V(1.0), "C": V(1.0)}), 0.75)
        self.assertAlmostEqual(tr.compute_rubric_reward(items, {"A": V(0.0, abstain=True), "B": V(0.0)}), 0.625)
        self.assertEqual(tr.compute_rubric_reward([], {}), 0.5)
        self.assertAlmostEqual(tr.compute_total_reward(1.0, 0.6, -0.2), 1.0 + 0.5 * 0.6 - 0.15 * 0.2)

    def test_rubric_dropout(self):
        items = [RubricItem(f"S{i}", f"c{i}") for i in range(5)]
        self.assertEqual(tr.rubric_dropout(items, 0.0, random.Random(0)), items)
        kept = tr.rubric_dropout(items, 0.4, random.Random("7:s1"))
        self.assertEqual(len(kept), 3)                                       # round(0.4 * 5) = 2 hidden
        self.assertEqual(kept, tr.rubric_dropout(items, 0.4, random.Random("7:s1")))  # same (step, sample)
        self.assertEqual([x.id for x in kept], sorted(x.id for x in kept))  # original order kept
        self.assertEqual(len(tr.rubric_dropout(items, 1.0, random.Random(1))), 1)      # never empty
        self.assertEqual(tr.rubric_dropout(items[:1], 0.9, random.Random(1)), items[:1])

    def test_apply_operations_stable_ids(self):
        items = [RubricItem("S1", "a", weight=0.5), RubricItem("S2", "b", weight=0.5)]
        add = EditOperation("ADD", new_criterion={"criterion": "new one", "pass_condition": "x y z"})
        split = EditOperation("SPLIT", "S1", {"items": [{"criterion": "p1"}, {"criterion": "p2"}]})
        merge = EditOperation("MERGE", "S2", {"merge_ids": ["S1"], "criterion": "merged"})
        both, origin = tr.apply_operations(items, [(0, add), (1, split)], 3)
        only, _ = tr.apply_operations(items, [(1, split)], 3)
        self.assertEqual(origin, {"C3_0": 0})
        self.assertEqual(sorted(x.id for x in only if x.status == "active"), ["C3_1_0", "C3_1_1", "S2"])
        self.assertEqual({x.id: x.status for x in both}["S1"], "deleted")
        self.assertAlmostEqual(sum(x.weight for x in only if x.id.startswith("C3_1")), 0.5)
        merged, _ = tr.apply_operations(items, [(0, merge)], 2)
        self.assertEqual({x.id: (x.status, x.criterion) for x in merged}, {"S1": ("merged", "a"), "S2": ("active", "merged")})
        self.assertEqual(items[0].status, "active")                         # input untouched

    def test_memory_versions_rollback_and_ranks(self):
        with tempfile.TemporaryDirectory() as d:
            m0 = tr.RubricMemory(d, rank=0)
            items = [RubricItem("S1", "a"), RubricItem("S2", "b")]
            self.assertEqual(m0.apply_update("s1", items, []), 1)
            items2, _ = tr.apply_operations(items, [(0, EditOperation("DELETE", "S2"))], 2)
            self.assertEqual(m0.apply_update("s1", items2, []), 2)
            self.assertEqual([x.id for x in m0.get_active("s1")], ["S1"])
            self.assertEqual(m0.rollback("s1", 1), 3)
            self.assertEqual([x.id for x in m0.get_active("s1")], ["S1", "S2"])
            with open(Path(d) / "rubric_memory.rank1.jsonl", "w") as f:  # another rank, last line half-written
                f.write(json.dumps({"sample_id": "s2", "version": 1, "items": [asdict(RubricItem("S1", "z"))]}) + "\n")
                f.write('{"sample_id": "s3", "vers')
            m0.refresh()
            self.assertEqual((m0.version("s2"), m0.version("s3")), (1, 0))
            m1 = tr.RubricMemory(d, rank=1)
            self.assertEqual((m1.version("s1"), m1.version("s2"), len(m1.history("s1"))), (3, 1, 3))
            m1.export(os.path.join(d, "export.jsonl"))
            self.assertEqual(len(Path(d, "export.jsonl").read_text().splitlines()), 2)


# --- test_e2e / test_logging ----------------------------------------------------------------

STATIC = ["The response identifies the rattling sound.", "The response links the rattle to a snake.",
          "The response reasons in clear steps.", "The response stays focused on the sound.",
          "The response uses correct acoustic terminology."]


class TestEndToEnd(PatchedAPI):
    def setUp(self):
        super().setUp()
        tr._STEP = 0
        self.wav = self.media("clip.wav")
        self.rubric = self.dir / "rubrics.jsonl"
        self.rubric.write_text(json.dumps({"id": "s1", "audio_path": self.wav, "rubric": {
            "question_domain": "animal sound",
            "rubrics": [{"category": f"cat{i}", "criterion": t, "weight": 1} for i, t in enumerate(STATIC)]}}) + "\n")
        self.evidence = self.dir / "evidence.jsonl"
        self.evidence.write_text(json.dumps({"id": "s1", "modality": "audio", "cards": [
            {"card_id": "E1", "modality": "audio", "anchor": {"item": 0, "start": 12.0, "end": 13.0},
             "content": {"clip_path": self.media("E1.wav"), "description": "audio 12.00-13.00s"},
             "score": {"mass": 0.4, "confidence": 0.3}}]}) + "\n")
        answers = ["rattle then a door slam <answer>B</answer>", "a rattle <answer>B</answer>",
                   "a door slam <answer>A</answer>", "nothing <answer>C</answer>"]
        self.completions = [[{"role": "assistant", "content": a}] for a in answers]
        self.kwargs = [{"problem_id": "s1", "modality": "audio", "media_path": self.wav, "problem": "Which animal?",
                        "answer": "B", "answer_full": "snake", "solution": "<answer>B</answer>"} for _ in answers]

    @staticmethod
    def handler(system, content):
        if system.startswith("You are a strict multimodal rubric judge"):
            p = json.loads(content[-1]["text"])
            if "terminology" in p["criterion"]:
                return verdict_json(1)                                    # saturated criterion
            word = "door" if "door" in p["criterion"] else "rattle"
            return verdict_json(int(word in p["answer"]))
        return json.dumps({"diagnosis": {"coverage_gaps": ["door slam"]}, "operations": [
            {"op": "ADD", "criterion_id": "C6", "new_criterion": {
                "id": "C6", "criterion": "The response notes the door slam near 12.3 s.", "modality": "audio",
                "evidence_requirement": "door slam at 12.3 s", "pass_condition": "mentions a door slam sound",
                "polarity": "positive", "weight": 0.2},
             "evidence_anchor": {"card_id": "E1", "start": 12.3, "end": 12.6},
             "reason": "uncovered salient event", "supporting_rollouts": ["r1", "r3"]},
            {"op": "ADD", "new_criterion": {"criterion": "The response selects option B.",
                                            "pass_condition": "final answer is B"},
             "evidence_anchor": {"card_id": "E1"}, "reason": "leak", "supporting_rollouts": ["r1"]},
            {"op": "DELETE", "criterion_id": "S5", "reason": "always satisfied", "supporting_rollouts": ["r1"]}]})

    def run_reward(self, **kw):
        return tr.teacher_rubric_reward(
            self.completions, self.kwargs, rubric_path=str(self.rubric), evidence_path=str(self.evidence),
            rubric_judge_model="teacher-m", rubric_workers=4, output_dir=str(self.dir / "out"), **kw)

    def test_update_then_reuse(self):
        fake = self.use(self.handler)
        rewards = self.run_reward(teacher_update_interval=2)                 # step 1: plain judging
        self.assertEqual(len(fake.calls), 5 * 4)
        self.assertEqual(rewards[0], max(rewards))
        rewards = self.run_reward(teacher_update_interval=2)                 # step 2: editor + validator
        memory = tr._COMPONENTS[("teacher-m", None, "cards+full", 3, str(self.dir / "out" / "rubric_memory"))][3]
        self.assertEqual(memory.version("s1"), 1)
        self.assertIn("C6", [x.id for x in memory.get_active("s1")])
        self.assertIn("S5", [x.id for x in memory.get_active("s1")])         # saturated, kept
        self.assertGreater(rewards[0], rewards[1])                           # door + rattle beats rattle only
        log = [json.loads(line) for line in (self.dir / "out" / "teacher_rubric_log.jsonl").read_text().splitlines()]
        last = log[-1]
        for key in ("sample_id", "rubric_version", "teacher_model", "teacher_prompt_hash", "evidence_cards",
                    "criterion_verdicts", "rubric_reward", "accepted_edit_ops", "rejected_edit_ops",
                    "validation_metrics"):
            self.assertIn(key, last)
        self.assertEqual(last["rubric_version"], 1)
        self.assertEqual(sorted(r["rejected"] for r in last["rejected_edit_ops"]), ["answer_leakage", "saturated_kept"])
        n = len(fake.calls)
        self.completions = [[{"role": "assistant", "content": c[0]["content"] + " (new rollout)"}]
                            for c in self.completions]                     # fresh answers: no judge-cache hits
        self.run_reward(teacher_update_interval=2)                           # step 3: reuse v1, no editor
        editor_calls = [s for s, _ in fake.calls[n:] if s.startswith("You maintain")]
        self.assertEqual((len(editor_calls), len(fake.calls) - n), (0, 6 * 4))

    def test_dropout_and_holdout_monitor(self):
        def handler(system, content):
            if system.startswith("You are an independent grader"):
                p = json.loads(content[-1]["text"])
                self.assertEqual(set(p), {"question", "reference_answer", "answer"})   # no rubric
                return json.dumps({"score": 9 if "door" in p["answer"] else 3, "reason": "holistic"})
            return self.handler(system, content)

        fake = self.use(handler)
        kw = dict(teacher_update_interval=0, teacher_rubric_dropout=0.4)
        rewards = self.run_reward(**kw, teacher_holdout_model="holdout-m", teacher_holdout_interval=1)
        judge_calls = [c for s, c in fake.calls if s.startswith("You are a strict")]
        holdout_calls = [c for s, c in fake.calls if s.startswith("You are an independent grader")]
        self.assertEqual((len(judge_calls), len(holdout_calls)), (3 * 4, 4))     # 2 of 5 criteria hidden
        self.assertFalse(any("[E" in str(part.get("text", "")) for c in holdout_calls for part in c))
        last = json.loads((self.dir / "out" / "teacher_rubric_log.jsonl").read_text().splitlines()[-1])
        active = tr.static_items(rr._rubric_store["s1"], "audio")
        kept = tr.rubric_dropout(active, 0.4, random.Random("1:s1"))
        self.assertEqual(last["dropped_criteria"], [x.id for x in active if x not in kept])
        self.assertEqual(sorted(last["criterion_verdicts"]), sorted(x.id for x in kept))
        self.assertEqual((last["holdout_model"], last["holdout_scores"]), ("holdout-m", [0.9, 0.3, 0.9, 0.3]))
        self.assertIn("rubric_holdout_corr", last)
        tr._STEP = 0                                                         # same step -> same dropout subset
        self.assertEqual(self.run_reward(**kw), rewards)                     # holdout never changes the reward

    def test_policy_cards_ground_each_rollout(self):
        def handler(system, content):
            p = json.loads(content[-1]["text"])
            self.assertEqual(p["question"], "Which animal?")
            if "attended" in p["criterion"] or "perceptual claims" in p["criterion"]:   # G1 / G2 read the cards
                labels = " ".join(part.get("text", "") for part in content)
                return verdict_json(int("12.00-13.00s" in labels))
            return self.handler(system, content)

        fake = self.use(handler)
        door, silence = TestTeacherJudge.policy_card(12.0, 13.0), TestTeacherJudge.policy_card(0.0, 1.0)
        for kw, card in zip(self.kwargs, (door, silence, door, silence)):
            kw["policy_cards"] = [card]
        cut = lambda path, modality, key: ()  # noqa: E731
        with mock.patch.object(tr, "_cut_parts", cut):
            rewards = self.run_reward(teacher_update_interval=0)
        self.assertEqual(len(fake.calls), (5 + 2) * 4)
        # static weights normalized to 0.2 x 5, grounding 0.2 x 2: rollouts 1 / 2 pass every static
        # criterion, rollouts 3 / 4 only the saturated one; the attended span separates each pair
        for r, expected in zip(rewards, (1.4 / 1.4, 1.0 / 1.4, 0.6 / 1.4, 0.2 / 1.4)):
            self.assertAlmostEqual(r, expected, places=4)
        last = json.loads((self.dir / "out" / "teacher_rubric_log.jsonl").read_text().splitlines()[-1])
        self.assertEqual([v[0] for v in last["criterion_verdicts"]["G1"]], [1, 0, 1, 0])
        self.assertEqual(last["policy_cards"][1], [{"id": "E1", "item": 0, "start": 0.0, "end": 1.0, "conf": 0.4}])

        with mock.patch.object(tr, "_cut_parts", cut):
            rewards = self.run_reward(teacher_update_interval=0, teacher_grounding_weight=0.0)
        self.assertEqual([round(r, 4) for r in rewards], [1.0, 1.0, 0.2, 0.2])  # static checklist only
        last = json.loads((self.dir / "out" / "teacher_rubric_log.jsonl").read_text().splitlines()[-1])
        self.assertNotIn("G1", last["criterion_verdicts"])

    def test_strict_mode_without_evidence_is_neutral(self):
        def handler(system, content):
            p = json.loads(content[-1]["text"])
            return verdict_json(0, ids=(), reason="insufficient_evidence") if not p["evidence_cards"] else verdict_json(1)
        self.use(handler)
        self.evidence.write_text(json.dumps({"id": "s1", "cards": []}) + "\n")
        tr._EVIDENCE.clear()
        rewards = self.run_reward(teacher_update_interval=0, teacher_evidence_mode="cards", reward_weight=0.3)
        self.assertEqual(len(rewards), 4)
        for r in rewards:
            self.assertAlmostEqual(r, 0.5 * 0.3)


@unittest.skipUnless(importlib.util.find_spec("torch"), "torch not installed")
class TestAttentionEvidence(unittest.TestCase):
    H, L, d = 4, 12, 8
    m_pos, q_pos = [2, 3, 4, 5], [7, 8, 9]

    def setUp(self):
        import torch

        torch.manual_seed(0)
        self.q, self.k = torch.randn(self.H, self.L, self.d), torch.randn(2, self.L, self.d)  # GQA: 4 q / 2 kv heads

    def reference(self, norm):
        import torch

        es = []
        for h in range(self.H):
            q, k = self.q[h], self.k[h // 2]
            if norm == "block":    # design: each block softmaxed on its own
                a_mm = torch.softmax(q[self.m_pos] @ k[self.m_pos].T / self.d ** 0.5, -1)
                a_mq = torch.softmax(q[self.m_pos] @ k[self.q_pos].T / self.d ** 0.5, -1)
            else:                  # AKI: one softmax over the MMA-visible keys, then slices
                rows = []
                for i in self.m_pos:
                    vis = [j for j in range(self.L) if j <= i or j in self.q_pos]
                    row = torch.zeros(self.L)
                    row[vis] = torch.softmax(q[i] @ k[vis].T / self.d ** 0.5, -1)
                    rows.append(row)
                a = torch.stack(rows)
                a_mm, a_mq = a[:, self.m_pos], a[:, self.q_pos]
            es.append(a_mm @ a_mq)
        e = torch.stack(es).mean(0)                        # E averaged over heads, then reduced
        w = e.max(-1).values if norm == "block" else e.sum(-1)
        return w / w.sum()

    def test_amq_matches_reference(self):
        import torch

        for norm in ("block", "joint"):
            w, per_head = attention_evidence([(self.q, self.k)], self.q_pos, self.m_pos, norm=norm)
            self.assertEqual(len(per_head), self.H)
            self.assertTrue(torch.allclose(torch.tensor(w), self.reference(norm), atol=1e-5), norm)

    def test_rollout_cards_read_question_plus_reasoning(self):
        # prompt = positions 0-7 (audio 2-5, question 6-7); completion = 8-11, reasoning = "a", "b"
        metas = build_token_meta([1, 2, 102, 102, 102, 102, 7, 8], {"audio": 102})
        pieces = ["<think>", "a", "b", "</think>"]
        cfg = {"min_mass": 0.0}
        cards = rollout_cards([(self.q, self.k)], self.m_pos, [6, 7], 8, pieces, metas, cfg=cfg)
        w, per_head = attention_evidence([(self.q, self.k)], [6, 7, 9, 10], self.m_pos)
        self.assertEqual([c["anchor"] for c in cards], [c.anchor for c in resolve_cards(w, metas, per_head, cfg=cfg)])
        self.assertTrue(cards and all(c["source"] == "policy" for c in cards))

    def test_mma_mask(self):
        import torch

        allowed = mma_attention_mask(8, [2, 3], [5, 6])[0, 0] == 0
        expected = torch.ones(8, 8, dtype=torch.bool).tril()
        expected[2, 5] = expected[2, 6] = expected[3, 5] = expected[3, 6] = True  # media -> question unlocked
        self.assertTrue(torch.equal(allowed, expected))


if __name__ == "__main__":
    unittest.main()
