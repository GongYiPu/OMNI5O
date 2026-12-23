import smtplib
import tempfile
import unittest
from pathlib import Path


class PrimeFocusMonitorTests(unittest.TestCase):
    def test_counts_only_live_official_reviews(self):
        from scripts.watch_primefocus import read_ratings

        review = "ICLR.cc/2027/Conference/Submission59195/-/Official_Review"
        notes = [
            {"invitations": [review], "content": {"rating": {"value": "2: Reject"}}},
            {"invitations": [review], "content": {"rating": {"value": 3}}},
            {"invitations": [review], "ddate": 1, "content": {"rating": {"value": 4}}},
            {"invitations": [review.replace("Official_Review", "Meta_Review")],
             "content": {"rating": {"value": 4}}},
        ]
        payload = {"notes": [{"id": "pGNL1GsV5V", "details": {"directReplies": notes}}]}
        self.assertEqual(read_ratings(payload), [2, 3])

    def test_empty_equal_and_below_threshold_leave_no_send_record(self):
        from scripts.watch_primefocus import check_once

        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "sent"
            sent = []
            for ratings in ([], [2, 2], [1, 2]):
                with self.subTest(ratings=ratings):
                    self.assertFalse(check_once(lambda: ratings, sent.append, marker))
            self.assertEqual(sent, [])
            self.assertFalse(marker.exists())

    def test_dry_run_above_threshold_leaves_no_send_record(self):
        from scripts.watch_primefocus import check_once

        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "sent"
            sent = []
            check_once(lambda: [2, 3], sent.append, marker, dry_run=True)
            self.assertEqual(sent, [])
            self.assertFalse(marker.exists())

    def test_retries_failed_send_and_suppresses_repeat_after_success(self):
        from scripts.watch_primefocus import check_once

        def unavailable(message):
            raise smtplib.SMTPException("mail temporarily unavailable")

        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "sent"
            sent = []
            with self.assertRaises(smtplib.SMTPException):
                check_once(lambda: [2, 3], unavailable, marker)
            self.assertFalse(marker.exists())
            self.assertTrue(check_once(lambda: [2, 3], sent.append, marker))
            self.assertTrue(check_once(lambda: [3, 3], sent.append, marker))
            self.assertEqual(len(sent), 1)
            self.assertEqual(sent[0]["To"], "946873751@qq.com")
            self.assertIn("2.50", sent[0].get_content())
            self.assertTrue(marker.is_file())
