#!/usr/bin/env python3
"""
LinkedIn auto-poster for AI_bits-and-pieces.

Every run:
  1. Checks whether a post is due (at least MIN_HOURS_BETWEEN_POSTS since the last one).
  2. Takes the next unposted folder from linkedin/queue/ (sorted by name).
  3. Uploads its image.png, publishes post.txt as a LinkedIn post with that image.
  4. Records the result in linkedin/state.json (the workflow commits it back).

Modes (MODE env var or --mode):
  scheduled   post only if due (used by the daily cron)
  post-now    post the next item immediately, ignoring the 2-day spacing
  dry-run     print what would be posted; no LinkedIn calls
  check-token only verify the access token works and show whose profile it posts to

Needs env var LINKEDIN_ACCESS_TOKEN (a GitHub Actions secret). Never print it.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
import time
import urllib.parse
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
QUEUE_DIR = ROOT / "queue"
STATE_FILE = ROOT / "state.json"
MIN_HOURS_BETWEEN_POSTS = 24  # cron runs Tue + Thu; this only guards against double posts
API = "https://api.linkedin.com"

# Characters LinkedIn's "little text" format reserves; each must be escaped with "\".
RESERVED = set("|{}@[]()<>#\\*_~")


# ---------------------------------------------------------------- helpers
def log(msg: str) -> None:
    print(msg, flush=True)


def fail(msg: str) -> None:
    # A failed run makes GitHub email you, which is how you hear about
    # an empty queue or an expired token.
    print(f"::error::{msg}", flush=True)
    sys.exit(1)


def load_state() -> dict:
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text())
    return {"posted": [], "last_posted_at": None}


def save_state(state: dict) -> None:
    STATE_FILE.write_text(json.dumps(state, indent=2) + "\n")


def next_item(state: dict) -> Path | None:
    done = {p["item"] for p in state["posted"]}
    for folder in sorted(p for p in QUEUE_DIR.iterdir() if p.is_dir()):
        if folder.name not in done and (folder / "post.txt").exists():
            return folder
    return None


def to_little_text(text: str) -> str:
    """Escape reserved characters, then turn #Words into real LinkedIn hashtags."""
    escaped = "".join("\\" + c if c in RESERVED else c for c in text)
    return re.sub(r"\\#(\w+)", r"{hashtag|\\#|\1}", escaped)


def hours_since(iso: str | None) -> float:
    if not iso:
        return float("inf")
    then = dt.datetime.fromisoformat(iso)
    return (dt.datetime.now(dt.timezone.utc) - then).total_seconds() / 3600


# ---------------------------------------------------------------- LinkedIn API
class LinkedIn:
    def __init__(self, token: str):
        self.s = requests.Session()
        self.s.headers.update({
            "Authorization": f"Bearer {token}",
            "X-Restli-Protocol-Version": "2.0.0",
        })
        self.version = os.environ.get("LINKEDIN_VERSION") or None

    def _check(self, r: requests.Response, what: str) -> requests.Response:
        if r.status_code == 401:
            fail(f"{what}: LinkedIn says the token is invalid or expired (401). "
                 "Create a new token and update the LINKEDIN_ACCESS_TOKEN secret.")
        if r.status_code >= 400:
            fail(f"{what} failed: HTTP {r.status_code} {r.text[:500]}")
        return r

    def rest(self, method: str, path: str, **kw) -> requests.Response:
        """Call a /rest endpoint. If no LINKEDIN_VERSION is set, find a version
        LinkedIn currently accepts (versions are YYYYMM and retire after ~1 year)."""
        candidates = [self.version] if self.version else self._recent_versions()
        for v in candidates:
            r = self.s.request(method, API + path,
                               headers={"LinkedIn-Version": v}, timeout=60, **kw)
            if r.status_code == 426 or "NONEXISTENT_VERSION" in r.text[:300]:
                continue  # version not active; try an older one
            self.version = v
            return r
        fail("No active LinkedIn API version found. Set LINKEDIN_VERSION (YYYYMM).")

    @staticmethod
    def _recent_versions() -> list[str]:
        today = dt.date.today()
        out, y, m = [], today.year, today.month
        for _ in range(14):
            out.append(f"{y}{m:02d}")
            m -= 1
            if m == 0:
                y, m = y - 1, 12
        return out

    def me(self) -> dict:
        r = self._check(self.s.get(API + "/v2/userinfo", timeout=30), "Profile lookup")
        return r.json()  # contains "sub" (person id) and "name"

    def upload_image(self, owner: str, path: Path) -> str:
        r = self._check(self.rest("POST", "/rest/images?action=initializeUpload",
                                  json={"initializeUploadRequest": {"owner": owner}}),
                        "Image upload init")
        value = r.json()["value"]
        upload_url, image_urn = value["uploadUrl"], value["image"]
        put = requests.put(upload_url, data=path.read_bytes(), timeout=120,
                           headers={"Authorization": self.s.headers["Authorization"]})
        self._check(put, "Image upload")
        # Wait until LinkedIn has processed the image before using it in a post.
        quoted = urllib.parse.quote(image_urn, safe="")
        for _ in range(20):
            st = self.rest("GET", f"/rest/images/{quoted}")
            if st.ok and st.json().get("status") == "AVAILABLE":
                return image_urn
            time.sleep(3)
        log("Image not reported AVAILABLE yet; posting anyway.")
        return image_urn

    def create_post(self, author: str, text: str, image_urn: str | None, alt: str) -> str:
        body = {
            "author": author,
            "commentary": to_little_text(text),
            "visibility": "PUBLIC",
            "distribution": {"feedDistribution": "MAIN_FEED",
                             "targetEntities": [], "thirdPartyDistributionChannels": []},
            "lifecycleState": "PUBLISHED",
            "isReshareDisabledByAuthor": False,
        }
        if image_urn:
            body["content"] = {"media": {"id": image_urn, "altText": alt[:4000]}}
        r = self._check(self.rest("POST", "/rest/posts", json=body), "Create post")
        return r.headers.get("x-restli-id", "unknown")


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default=os.environ.get("MODE") or "scheduled",
                    choices=["scheduled", "post-now", "dry-run", "check-token"])
    mode = ap.parse_args().mode
    state = load_state()
    item = next_item(state)
    remaining = sum(1 for p in QUEUE_DIR.iterdir() if p.is_dir()) - len(state["posted"])
    log(f"Mode: {mode} | posts left in queue: {remaining}")

    if mode == "dry-run":
        if not item:
            log("Queue is empty.")
            return
        text = (item / "post.txt").read_text().strip()
        log(f"Next item: {item.name}\n--- post text ---\n{text}\n--- sent to API as ---\n"
            f"{to_little_text(text)}\n--- image: {'yes' if (item / 'image.png').exists() else 'NO'}")
        return

    token = os.environ.get("LINKEDIN_ACCESS_TOKEN", "").strip()
    if not token:
        fail("LINKEDIN_ACCESS_TOKEN is not set. Add it under repo Settings > Secrets > Actions.")
    li = LinkedIn(token)
    me = li.me()
    author = f"urn:li:person:{me['sub']}"
    log(f"Token OK. Posting as: {me.get('name', 'unknown')}")
    if mode == "check-token":
        return

    if mode == "scheduled":
        h = hours_since(state.get("last_posted_at"))
        if h < MIN_HOURS_BETWEEN_POSTS:
            log(f"Last post was {h:.1f}h ago; next one is due after {MIN_HOURS_BETWEEN_POSTS}h. Skipping.")
            return

    if not item:
        fail("The post queue is empty. Ask Claude for a new batch of posts.")

    text = (item / "post.txt").read_text().strip()
    alt_file = item / "alt.txt"
    alt = alt_file.read_text().strip() if alt_file.exists() else "Post graphic by Shaheen Khan, AI_Labs"
    image = item / "image.png"
    image_urn = li.upload_image(author, image) if image.exists() else None
    post_id = li.create_post(author, text, image_urn, alt)
    log(f"Published {item.name} -> {post_id} (API version {li.version})")

    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    state["posted"].append({"item": item.name, "post_id": post_id, "posted_at": now})
    state["last_posted_at"] = now
    save_state(state)
    if remaining - 1 <= 2:
        print(f"::warning::Only {remaining - 1} post(s) left in the queue. Ask Claude to refill it.")


if __name__ == "__main__":
    main()
