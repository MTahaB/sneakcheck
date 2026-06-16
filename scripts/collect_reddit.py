"""Collect REAL sneaker photos via Arctic Shift (Reddit archives).

Reddit blocks its public JSON API (403), but Arctic Shift
(https://arctic-shift.photon-reddit.com) — a research-oriented archive
service — exposes post metadata, and the i.redd.it CDN serves the images
freely.

WEAK labelling (to be curated manually afterwards):
  * r/Repsneakers                  -> replicas             -> counterfeit/
  * r/Sneakers, r/SneakerMarket    -> authentic pairs      -> authentic/

Quality filters: minimum score, NSFW excluded, mandatory Nike keywords in the
title, "legit check" posts excluded on the authentic side (unknown verdict),
minimum image size.

Usage:
    python scripts/collect_reddit.py --max-per-sub 600

⚠️ Weak labels: manually curating data/raw/ before training is strongly
advised (10 min of curation > 10 h of debugging).
"""

import _bootstrap  # noqa: F401

import argparse
import hashlib
import json
import time
from pathlib import Path

import requests

API = "https://arctic-shift.photon-reddit.com/api/posts/search"
USER_AGENT = "sneakcheck-research/0.1 (educational ML project)"

SUBS = {
    "counterfeit": ["Repsneakers"],
    "authentic": ["Sneakers", "SneakerMarket"],
}

# on the authentic side: posts with an uncertain or off-topic verdict -> excluded
AUTH_EXCLUDE = ("legit check", "legitcheck", " lc", "lc ", "fake", "replica",
                " rep ", "reps ", "real or", "real?", "authentic?", "help")

# keywords (lowercase) -> model folder; most specific to least
MODEL_KEYWORDS = [
    (("dunk sb", "sb dunk"), "dunk_sb"),
    (("jordan 1", "aj1", "jordan1"), "jordan1"),
    (("jordan 3", "aj3", "jordan3"), "jordan3"),
    (("jordan 4", "aj4", "jordan4"), "jordan4"),
    (("jordan 11", "aj11"), "jordan11"),
    (("dunk",), "dunk"),
    (("air max 90", "am90"), "airmax90"),
    (("air max 95", "am95"), "airmax95"),
    (("air max 97", "am97"), "airmax97"),
    (("air max", "airmax"), "airmax"),
    (("air force", "af1"), "airforce1"),
    (("vapormax",), "vapormax"),
    (("blazer",), "blazer"),
]


def guess_model(title: str) -> str | None:
    lowered = " " + title.lower() + " "
    for keywords, model in MODEL_KEYWORDS:
        if any(k in lowered for k in keywords):
            return model
    return None


def extract_image_urls(post: dict, max_per_post: int) -> list[str]:
    """i.redd.it URLs of a post (direct image or gallery)."""
    urls: list[str] = []
    direct = post.get("url_overridden_by_dest") or post.get("url") or ""
    if direct.startswith("https://i.redd.it/"):
        urls.append(direct)
    media = post.get("media_metadata") or {}
    for item in media.values():
        if not isinstance(item, dict):
            continue
        mid = item.get("id")
        ext = (item.get("m") or "image/jpg").split("/")[-1]
        if mid and ext in ("jpg", "jpeg", "png", "webp"):
            urls.append(f"https://i.redd.it/{mid}.{ext}")
    # de-duplicate while keeping order
    seen: set[str] = set()
    out = []
    for u in urls:
        if u not in seen:
            seen.add(u)
            out.append(u)
    return out[:max_per_post]


def iter_posts(session: requests.Session, sub: str, pages: int):
    """Iterate posts from newest to oldest (created_utc pagination)."""
    before = None
    for _ in range(pages):
        params = {"subreddit": sub, "limit": 100, "sort": "desc"}
        if before:
            params["before"] = before
        for attempt in range(4):
            try:
                resp = session.get(API, params=params, timeout=40)
                if resp.status_code == 429:
                    time.sleep(30 * (attempt + 1))
                    continue
                resp.raise_for_status()
                break
            except requests.RequestException:
                if attempt == 3:
                    return
                time.sleep(10)
        posts = resp.json().get("data", [])
        if not posts:
            return
        yield from posts
        before = int(posts[-1]["created_utc"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/raw")
    parser.add_argument("--max-per-sub", type=int, default=600)
    parser.add_argument("--pages", type=int, default=30,
                        help="pages of up to 100 posts per subreddit")
    parser.add_argument("--min-score", type=int, default=3)
    parser.add_argument("--max-per-post", type=int, default=4)
    parser.add_argument("--delay", type=float, default=0.8,
                        help="pause between image downloads (s)")
    args = parser.parse_args()

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    seen_urls: set[str] = set()

    with open(out_root / "reddit_collect_log.jsonl", "a", encoding="utf-8") as log:
        for label, subs in SUBS.items():
            for sub in subs:
                print(f"\n=== r/{sub} -> {label}/ ===", flush=True)
                downloaded = 0
                for post in iter_posts(session, sub, args.pages):
                    if downloaded >= args.max_per_sub:
                        break
                    title = post.get("title") or ""
                    if post.get("over_18") or (post.get("score") or 0) < args.min_score:
                        continue
                    if label == "authentic" and any(
                            k in " " + title.lower() + " " for k in AUTH_EXCLUDE):
                        continue
                    model = guess_model(title)
                    if model is None:
                        continue
                    for url in extract_image_urls(post, args.max_per_post):
                        if downloaded >= args.max_per_sub or url in seen_urls:
                            continue
                        seen_urls.add(url)
                        name = hashlib.sha1(url.encode()).hexdigest()[:16]
                        dest = out_root / label / model
                        dest.mkdir(parents=True, exist_ok=True)
                        ext = url.rsplit(".", 1)[-1]
                        path = dest / f"{sub}_{name}.{ext}"
                        if path.exists():
                            continue
                        try:
                            img = session.get(url, timeout=40)
                            img.raise_for_status()
                            if len(img.content) < 25_000:  # thumbnails/icons
                                continue
                            path.write_bytes(img.content)
                            downloaded += 1
                            log.write(json.dumps({
                                "file": str(path), "sub": sub, "label": label,
                                "model": model, "title": title,
                                "score": post.get("score"),
                            }, ensure_ascii=False) + "\n")
                            if downloaded % 25 == 0:
                                print(f"  {downloaded}/{args.max_per_sub} images "
                                      f"(last: {model})", flush=True)
                        except requests.RequestException:
                            pass
                        time.sleep(args.delay)
                print(f"  r/{sub} done: {downloaded} images", flush=True)

    print("\nCollection complete. IMPORTANT STEP: curate data/raw/ by hand,")
    print("then: python scripts/prepare_dataset.py", flush=True)


if __name__ == "__main__":
    main()
