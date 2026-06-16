"""LLM-assisted curation of the scraped dataset, using Groq (Llama 4 vision).

Our real-data bottleneck is quality, not quantity: r/Repsneakers / r/Sneakers
scraping pulls in memes, screenshots, blurry photos, collages, and the
occasional wrong silhouette (we saw a Yeezy filed under jordan4). Box photos are
KEPT — the box label/size tag is a real authentication signal. This script
sends each image to a vision LLM on Groq and asks it to:

  1. judge whether the photo is a usable sneaker shot for a training set, and
  2. identify the model + colorway (far better than the title-keyword guess).

It deliberately does NOT judge authentic vs counterfeit — a general VLM is
unreliable at fine counterfeit detection, and using it to (re)label would be
circular. Authenticity stays the CNN's job; the LLM is a data-quality +
identification layer only.

Why Groq: OpenAI-compatible API, very fast, generous free tier — well suited to
a one-off pass over ~1.5k images.

Setup:
    pip install groq
    set GROQ_API_KEY=gsk_...        (PowerShell: $env:GROQ_API_KEY="gsk_...")

Usage:
    python scripts/curate_with_llm.py --dry-run            # plan only, no API calls
    python scripts/curate_with_llm.py --limit 30           # try on 30 images first
    python scripts/curate_with_llm.py                      # full pass (resumable)
    python scripts/curate_with_llm.py --apply              # quarantine rejected images

Output: data/raw/curation_report.jsonl (one line per image, resumable).
"""

import _bootstrap  # noqa: F401

import argparse
import base64
import io
import json
import time
from pathlib import Path

from PIL import Image

AUTH_CLASSES = ("authentic", "counterfeit")
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp"}
DEFAULT_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"  # Groq vision (Maverick deprecated 2026)

KNOWN_MODELS = [
    "jordan1", "jordan3", "jordan4", "jordan11", "dunk", "dunk_sb",
    "airmax90", "airmax95", "airmax97", "airmax1", "airforce1",
    "vapormax", "blazer", "other", "unknown",
]
ISSUES = ["none", "meme_or_text", "too_blurry_or_dark",
          "not_a_sneaker", "collage_or_storefront", "screenshot"]
VIEWS = ["side", "top", "sole", "detail", "box", "box_label", "other"]

PROMPT = f"""You are curating a dataset for Nike sneaker AUTHENTICITY. Look at the
image and return a JSON object describing its quality and contents. Do NOT decide
real vs fake — that is another model's job. Only assess data quality and identify
the shoe.

KEEP (useful for authentication):
- clear photos of the sneaker(s) from any angle, and
- clear photos of the shoe BOX, ESPECIALLY the box label / size tag — the box
  label is a key authentication signal, so keep it (set view to "box" or
  "box_label").
DROP only: memes/text overlays, screenshots, collages or storefront grids,
non-sneaker images, and too blurry/dark to read details.

Return ONLY a JSON object with exactly these keys:
- "is_sneaker_photo" (boolean): true if it clearly shows a Nike sneaker OR its box.
- "issue" (string): one of {ISSUES} — the main reason to DROP it, or "none".
- "model" (string): the silhouette, one of {KNOWN_MODELS}. "other" for a Nike
  model not listed, "unknown" if you cannot tell.
- "colorway" (string): short colorway name if recognizable (e.g. "bred",
  "panda", "tropical pink"), otherwise "".
- "view" (string): main framing, one of {VIEWS} (use "box_label" for a close-up
  of the box label/size tag).
- "keep" (boolean): true for usable shoe OR box photos; false only for the DROP
  cases above.
- "reason" (string): a short justification (max ~15 words).

Respond with the JSON object only, no markdown, no extra text."""


class DailyLimitReached(Exception):
    """Raised when the provider's per-day token/request quota is exhausted."""


def _retry_after_seconds(exc, default: float = 20.0) -> float:
    headers = getattr(getattr(exc, "response", None), "headers", None)
    if headers and headers.get("retry-after"):
        try:
            return float(headers["retry-after"])
        except (TypeError, ValueError):
            pass
    return default


def encode_image(path: Path, max_side: int) -> str:
    """Resize (long edge -> max_side) and return a base64 JPEG data URI."""
    with Image.open(path) as img:
        rgb = img.convert("RGB")
    if max(rgb.size) > max_side:
        ratio = max_side / max(rgb.size)
        rgb = rgb.resize((round(rgb.width * ratio), round(rgb.height * ratio)),
                         Image.LANCZOS)
    buf = io.BytesIO()
    rgb.save(buf, "JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f"data:image/jpeg;base64,{b64}"


def normalize(raw: dict) -> dict:
    """Coerce a model JSON response into our fixed schema with safe defaults."""
    def pick(value, allowed, default):
        v = str(value).strip().lower().replace(" ", "_")
        return v if v in allowed else default

    return {
        "is_sneaker_photo": bool(raw.get("is_sneaker_photo", False)),
        "issue": pick(raw.get("issue", "none"), ISSUES, "none"),
        "model": pick(raw.get("model", "unknown"), KNOWN_MODELS, "unknown"),
        "colorway": str(raw.get("colorway", ""))[:40],
        "view": pick(raw.get("view", "other"), VIEWS, "other"),
        "keep": bool(raw.get("keep", False)),
        "reason": str(raw.get("reason", ""))[:160],
    }


def analyze(client, model: str, path: Path, max_side: int,
            per_min_retries: int = 3) -> dict:
    """Call the Groq vision model and return the normalized curation dict.

    Distinguishes a recoverable per-minute rate limit (short ``retry-after`` →
    wait and retry) from a per-day quota cap (raise ``DailyLimitReached`` so the
    caller stops cleanly instead of waiting hours for a daily reset).
    """
    data_uri = encode_image(path, max_side)
    for attempt in range(per_min_retries + 1):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": PROMPT},
                        {"type": "image_url", "image_url": {"url": data_uri}},
                    ],
                }],
                response_format={"type": "json_object"},
                temperature=0,
                max_tokens=400,
            )
        except Exception as exc:  # noqa: BLE001 - inspect message to classify
            msg = str(exc).lower()
            if "per day" in msg or "tokens per day" in msg or "tpd" in msg:
                raise DailyLimitReached(str(exc)) from exc
            if attempt == per_min_retries:
                raise
            time.sleep(min(_retry_after_seconds(exc), 90.0))
            continue
        content = resp.choices[0].message.content
        try:
            return normalize(json.loads(content))
        except json.JSONDecodeError:
            if attempt == per_min_retries:
                raise
            time.sleep(2)


def collect_images(src: Path) -> list[tuple[Path, str, str]]:
    """[(path, label, folder_model)] skipping the quarantine dir."""
    items = []
    for label in AUTH_CLASSES:
        base = src / label
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if path.suffix.lower() not in IMG_EXT or not path.is_file():
                continue
            if "_rejected" in path.parts:
                continue
            rel = path.relative_to(base)
            folder_model = rel.parts[0] if len(rel.parts) > 1 else "unknown"
            items.append((path, label, folder_model))
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", default="data/raw")
    parser.add_argument("--report", default="data/raw/curation_report.jsonl")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--limit", type=int, default=0, help="0 = all images")
    parser.add_argument("--max-side", type=int, default=512,
                        help="resize long edge; smaller = fewer tokens/min")
    parser.add_argument("--delay", type=float, default=3.0,
                        help="seconds between requests to pace under rate limits")
    parser.add_argument("--apply", action="store_true",
                        help="move rejected images to <src>/_rejected/")
    parser.add_argument("--dry-run", action="store_true",
                        help="scan and report the plan without any API call")
    args = parser.parse_args()

    src = Path(args.src)
    report_path = Path(args.report)
    items = collect_images(src)
    if not items:
        raise SystemExit(f"No image under {src}/authentic or {src}/counterfeit.")

    # resume: skip images already in the report
    done: dict[str, dict] = {}
    if report_path.exists():
        for line in report_path.open(encoding="utf-8"):
            try:
                rec = json.loads(line)
                done[rec["file"]] = rec
            except (json.JSONDecodeError, KeyError):
                continue

    todo = [it for it in items if str(it[0]) not in done]
    if args.limit:
        todo = todo[: args.limit]

    print(f"{len(items)} images | {len(done)} already curated | {len(todo)} to process")

    if args.dry_run:
        from collections import Counter
        by_model = Counter(m for _, _, m in items)
        print("\nDry run — no API calls. Folder-model distribution:")
        for m, n in by_model.most_common():
            print(f"  {m:12s} {n}")
        print(f"\nWould call Groq model: {args.model}")
        print("Set GROQ_API_KEY and drop --dry-run to run for real "
              "(try --limit 30 first).")
        _summarize(done, src, apply=False)
        return

    if todo:
        try:
            from groq import Groq
        except ImportError:
            raise SystemExit("Missing package: pip install groq")
        client = Groq(max_retries=0)  # we classify 429s ourselves; reads GROQ_API_KEY from env

        report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, "a", encoding="utf-8") as out:
            for i, (path, label, folder_model) in enumerate(todo, 1):
                if i > 1:
                    time.sleep(args.delay)  # pace under free-tier rate limits
                try:
                    verdict = analyze(client, args.model, path, args.max_side)
                except DailyLimitReached:
                    print(f"\nGroq daily token quota reached. Saved so far: {len(done)}. "
                          "The quota resets daily — re-run the same command tomorrow "
                          "to resume (it skips what's already done).")
                    break
                except Exception as exc:
                    print(f"  [{i}/{len(todo)}] ERROR {path.name}: {str(exc)[:80]}")
                    continue
                rec = {"file": str(path), "label": label,
                       "folder_model": folder_model, **verdict}
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
                done[str(path)] = rec
                flag = "keep" if verdict["keep"] else f"DROP({verdict['issue']})"
                if i % 10 == 0 or not verdict["keep"]:
                    print(f"  [{i}/{len(todo)}] {flag:22s} "
                          f"{verdict['model']}/{verdict['colorway'] or '?'}  {path.name}")

    _summarize(done, src, apply=args.apply)


def _summarize(done: dict, src: Path, apply: bool) -> None:
    from collections import Counter
    if not done:
        return
    kept = [r for r in done.values() if r.get("keep")]
    dropped = [r for r in done.values() if not r.get("keep")]
    print(f"\n=== Curation summary ({len(done)} images) ===")
    print(f"  keep : {len(kept)}")
    print(f"  drop : {len(dropped)}")
    issues = Counter(r.get("issue", "?") for r in dropped)
    for issue, n in issues.most_common():
        print(f"      {issue:22s} {n}")
    # mismatch between folder model and LLM-identified model (label-noise signal)
    mism = [r for r in kept if r.get("model") not in (r.get("folder_model"), "unknown", "other")]
    print(f"  model mismatches (folder vs LLM): {len(mism)}")

    if apply and dropped:
        moved = 0
        for r in dropped:
            p = Path(r["file"])
            if not p.exists():
                continue
            dest = src / "_rejected" / p.relative_to(src)
            dest.parent.mkdir(parents=True, exist_ok=True)
            p.rename(dest)
            moved += 1
        print(f"\nMoved {moved} rejected images to {src / '_rejected'}/ "
              "(re-run prepare_dataset.py on the cleaned tree).")
    elif dropped:
        print("\nRe-run with --apply to move rejected images to "
              f"{src / '_rejected'}/ (non-destructive: they're moved, not deleted).")


if __name__ == "__main__":
    main()
