"""Run the bounded authentication agent on a pair of photos (Groq).

The CNN gives a fast score; this agent escalates — it looks up the
model-specific checkpoints, inspects the relevant photo aspects, and returns a
cited, per-check evidence report. Meant for UNCERTAIN cases; it is an aid, not
an oracle (human-in-the-loop).

Setup:
    pip install groq
    setx GROQ_API_KEY "gsk_..."        # then open a new terminal

Usage:
    python scripts/authenticate_agent.py photo1.jpg photo2.jpg [--verbose]
"""

import _bootstrap  # noqa: F401

import argparse
from pathlib import Path

from PIL import Image

from sneakcheck.agent import AuthenticationAgent
from sneakcheck.inference.predictor import SneakerPredictor

VERDICT_LABEL = {
    "likely_authentic": "✅ Likely authentic",
    "uncertain": "🟡 Uncertain — human review recommended",
    "likely_counterfeit": "🔴 Likely counterfeit",
}
STATUS_MARK = {"consistent": "✓", "suspicious": "✗", "inconclusive": "?"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photos", nargs="+", help="photos of the same pair")
    parser.add_argument("--checkpoint", default="models/checkpoints/best.pt")
    parser.add_argument("--loop-model", default="meta-llama/llama-4-scout-17b-16e-instruct")
    parser.add_argument("--vision-model", default="meta-llama/llama-4-scout-17b-16e-instruct")
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--verbose", action="store_true", help="print the agent's tool trace")
    args = parser.parse_args()

    try:
        from groq import Groq
    except ImportError:
        raise SystemExit("Missing package: pip install groq")

    images = [Image.open(p).convert("RGB") for p in args.photos]
    names = [Path(p).name for p in args.photos]

    # 1) fast CNN assessment
    predictor = SneakerPredictor(args.checkpoint)
    result = predictor.predict(images, filenames=names, explain=False)
    cnn = {
        "fake_probability": result.fake_probability,
        "verdict": result.verdict,
        "per_image": [round(i.fake_probability, 3) for i in result.per_image],
        "model_top": result.model_top,
    }
    print(f"CNN: p(fake)={result.fake_probability:.2f} ({result.verdict}); "
          f"likely model: {result.model_top[0][0] if result.model_top else 'unknown'}")
    print("Running authentication agent…\n")

    # 2) bounded agent escalation
    client = Groq()  # reads GROQ_API_KEY from the environment
    agent = AuthenticationAgent(client, images, cnn,
                                loop_model=args.loop_model,
                                vision_model=args.vision_model,
                                max_steps=args.max_steps)
    report = agent.run()

    # 3) print the cited report
    official_mark = {"official": "✅ official Nike release", "not_official": "🔴 NOT an official Nike colorway",
                     "unverified": "🟡 could not verify (maybe brand-new)", "unknown": "—"}
    print(VERDICT_LABEL.get(report.verdict, report.verdict))
    print(f"  confidence : {report.confidence:.0%}")
    print(f"  model      : {report.model or 'unknown'}")
    if report.colorway:
        print(f"  colorway   : {report.colorway} — {official_mark.get(report.colorway_official, report.colorway_official)}")
    if report.cnn_probability is not None:
        print(f"  CNN p(fake): {report.cnn_probability:.2f}")
    if report.checks:
        print("\n  Checkpoints:")
        for c in report.checks:
            mark = STATUS_MARK.get(c.get("status", ""), "·")
            print(f"    {mark} {c.get('aspect', ''):12s} {c.get('finding', '')}")
    print(f"\n  {report.summary}")
    if report.source:
        print(f"\n  Reference: {report.source}")
    print(f"  ({report.steps} agent steps)")
    print("\n  ⚠️ Decision-support only — not a certification. Confirm with a human "
          "authenticator for high-value pairs.")
    if args.verbose:
        print("\n  Trace:")
        for t in report.trace:
            print(f"    - {t}")


if __name__ == "__main__":
    main()
