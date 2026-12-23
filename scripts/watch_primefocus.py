#!/usr/bin/env python3
"""Watch PrimeFocus's ICLR 2027 official ratings and send a one-time alert.

Python 3.10+, macOS/Linux, standard library only. Checks every 30 minutes.
Set OPENREVIEW_USERNAME and OPENREVIEW_PASSWORD, or OPENREVIEW_TOKEN for an
existing API session. Use an account with access to the paper's reviews.
Set SMTP_HOST, SMTP_USER and SMTP_PASSWORD for SMTP over TLS (port 465 by
default, change with SMTP_PORT). SMTP_PASSWORD can be an app password.
Run with --dry-run to check once without sending or writing a send record.
"""

import argparse
import fcntl
import json
import logging
import os
import re
import smtplib
import ssl
import time
from email.message import EmailMessage
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


API_URL = "https://api2.openreview.net"
FORUM_ID = "pGNL1GsV5V"
FORUM_URL = f"https://openreview.net/forum?id={FORUM_ID}"
REVIEW_INVITATION = "ICLR.cc/2027/Conference/Submission59195/-/Official_Review"
RECIPIENT = "946873751@qq.com"
THRESHOLD = 2
SUBJECT = "[ICLR 2027] PrimeFocus 平均评分已超过 2"
SENT_MARKER = Path.home() / ".local/state/primefocus-watch" / f"{FORUM_ID}.sent"


def openreview_json(path, *, token=None, data=None):
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if data is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(data).encode("utf-8")
    request = Request(API_URL + path, data=data, headers=headers)
    with urlopen(request, timeout=20) as response:
        return json.load(response)


def read_ratings(payload):
    notes = payload["notes"]
    if len(notes) != 1 or notes[0]["id"] != FORUM_ID:
        raise ValueError("OpenReview did not return the PrimeFocus submission")

    ratings = []
    for reply in notes[0]["details"]["directReplies"]:
        if reply.get("ddate") or REVIEW_INVITATION not in reply["invitations"]:
            continue
        rating = reply.get("content", {}).get("rating", {}).get("value")
        match = re.fullmatch(r"\s*(\d+)\s*(?::.*)?", str(rating))
        if not match:
            raise ValueError("An official review is missing a valid rating")
        ratings.append(int(match[1]))
    return ratings


class OpenReview:
    def __init__(self):
        self.token = os.environ.get("OPENREVIEW_TOKEN", "").removeprefix("Bearer ")
        self.credentials = {
            "id": os.environ.get("OPENREVIEW_USERNAME"),
            "password": os.environ.get("OPENREVIEW_PASSWORD"),
        }
        if not self.token and not all(self.credentials.values()):
            raise ValueError("Set OPENREVIEW_USERNAME and OPENREVIEW_PASSWORD, or OPENREVIEW_TOKEN")

    def fetch_ratings(self):
        if not self.token:
            reply = openreview_json("/login", data=self.credentials)
            if reply.get("mfaPending"):
                raise ValueError("OpenReview requires MFA. Use a valid OPENREVIEW_TOKEN or the signed-in browser automation")
            self.token = reply["token"]

        query = urlencode({"id": FORUM_ID, "details": "directReplies"})
        try:
            return read_ratings(openreview_json(f"/notes?{query}", token=self.token))
        except HTTPError as error:
            if error.code == 401 and all(self.credentials.values()):
                self.token = ""  # Sign in again on the next scheduled check.
            raise


def send_smtp(message):
    host = os.environ["SMTP_HOST"]
    user = os.environ["SMTP_USER"]
    password = os.environ["SMTP_PASSWORD"]
    port = int(os.environ.get("SMTP_PORT", "465"))
    message["From"] = user
    smtp = smtplib.SMTP_SSL(host, port, timeout=20, context=ssl.create_default_context())
    try:
        smtp.login(user, password)
        smtp.send_message(message)
    finally:
        smtp.close()


def check_once(fetch_ratings, send, marker, *, dry_run=False):
    if not dry_run and marker.exists():
        return True
    ratings = fetch_ratings()
    if not ratings:
        logging.info("PrimeFocus has no visible official ratings yet")
        return False

    total = sum(ratings)
    average = total / len(ratings)
    logging.info("PrimeFocus average %.2f, ratings %s", average, ratings)
    if total <= THRESHOLD * len(ratings) or dry_run:
        return False

    marker.parent.mkdir(parents=True, exist_ok=True)
    with marker.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if marker.exists():
            return True
        message = EmailMessage()
        message["To"] = RECIPIENT
        message["Subject"] = SUBJECT
        scores = ", ".join(map(str, ratings))
        message.set_content(f"PrimeFocus 的正式评审均分为 {average:.2f}。\n评分：{scores}\n\n{FORUM_URL}\n")
        send(message)
        marker.touch()
        logging.info("Alert sent to %s", RECIPIENT)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--minutes", type=int, default=30, help="Minutes between checks (default: 30)")
    parser.add_argument("--once", action="store_true", help="Check once and send if eligible")
    parser.add_argument("--dry-run", action="store_true", help="Check once without sending an email")
    args = parser.parse_args()
    if args.minutes < 1:
        parser.error("--minutes must be at least 1")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not args.dry_run and SENT_MARKER.exists():
        logging.info("An alert has already been sent")
        return 0
    try:
        openreview = OpenReview()
        if not args.dry_run:
            for name in ("SMTP_HOST", "SMTP_USER", "SMTP_PASSWORD"):
                if not os.environ.get(name):
                    raise ValueError(f"Set {name} to enable email delivery")
    except ValueError as error:
        parser.error(str(error))

    while True:
        try:
            sent = check_once(openreview.fetch_ratings, send_smtp, SENT_MARKER, dry_run=args.dry_run)
        except (OSError, ValueError, KeyError) as error:
            logging.error("Unable to complete the check: %s", error)
            if args.once or args.dry_run:
                return 1
        else:
            if sent or args.once or args.dry_run:
                return 0
        time.sleep(args.minutes * 60)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
