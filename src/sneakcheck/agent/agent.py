"""The bounded authentication agent: a manual Groq tool-calling loop.

The agent is given the uploaded photos and the CNN's assessment, then decides
which reference checkpoints to verify and which photo aspects to inspect,
looping until it submits a report or hits the step cap. It is intentionally
constrained: a fixed tool set, a capped number of steps, and an explicit
instruction to return "uncertain" rather than guess.

Provider-agnostic by design: it talks to any object exposing the
OpenAI-style ``client.chat.completions.create(...)`` (the Groq SDK does). Tests
inject a scripted fake client, so the loop is validated without a network call.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from PIL import Image

from .knowledge import reference_for
from .tools import TOOL_SCHEMAS, verify_colorway, vision_inspect

SYSTEM_PROMPT = """You are a sneaker authentication assistant that escalates \
UNCERTAIN cases. You reason like a human legit-checker, but you are an aid, not \
an oracle: gather evidence and cite it.

Workflow:
1. Call get_cnn_assessment first to see the in-house model's score and the \
likely silhouette.
2. Call get_reference_checks for that silhouette to learn the model-specific \
points to verify (and any colorway caveats, e.g. intentionally reversed swooshes).
3. Determine the colorway from the photos (use inspect_aspect with aspect \
"overall" if unsure), then call verify_colorway to check it is a genuine Nike \
release.
4. Use inspect_aspect to visually verify the most informative checkpoints on the \
uploaded photos (swoosh, stitching, size_label, toe_box, etc.). Inspect only \
what matters; you have a limited number of steps.
5. Call submit_report with a verdict, a confidence in [0,1], the colorway and its \
colorway_official status, per-check findings, and a short justification.

Rules:
- A colorway Nike never officially released cannot be an authentic Nike product. \
If verify_colorway returns "not_official", treat it as a strong counterfeit/custom \
signal and cite it. But "unverified" only means you could not confirm it (it may be \
a brand-new or obscure release) — treat that as caution and lean "uncertain"; never \
condemn on "unverified" alone.
- If there is NO reference for the silhouette, or the evidence is weak or \
contradictory, return verdict "uncertain" and recommend human review. Do not guess.
- Respect colorway caveats: never flag an intentional design trait (e.g. the \
Travis Scott reversed swoosh) as counterfeit.
- The CNN score is one signal among several; weigh it with what you actually see."""


@dataclass
class AuthReport:
    verdict: str                       # likely_authentic | uncertain | likely_counterfeit
    confidence: float
    summary: str
    checks: list[dict] = field(default_factory=list)
    model: str = ""
    colorway: str = ""
    colorway_official: str = ""
    cnn_probability: float | None = None
    source: str | None = None
    steps: int = 0
    trace: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "verdict": self.verdict,
            "confidence": round(float(self.confidence), 3),
            "summary": self.summary,
            "checks": self.checks,
            "model": self.model,
            "colorway": self.colorway,
            "colorway_official": self.colorway_official,
            "cnn_probability": self.cnn_probability,
            "source": self.source,
            "steps": self.steps,
            "trace": self.trace,
        }


class AuthenticationAgent:
    def __init__(self, client, images: list[Image.Image], cnn_assessment: dict,
                 loop_model: str = "meta-llama/llama-4-scout-17b-16e-instruct",
                 vision_model: str = "meta-llama/llama-4-scout-17b-16e-instruct",
                 search_model: str = "groq/compound-mini",
                 max_steps: int = 8) -> None:
        self.client = client
        self.images = images
        self.cnn = cnn_assessment           # {"fake_probability","verdict","per_image","model_top":[(name,p)]}
        self.loop_model = loop_model
        self.vision_model = vision_model
        self.search_model = search_model
        self.max_steps = max_steps
        self.trace: list[str] = []
        self._ref_source: str | None = None
        self._ref_model: str = ""
        self._last_colorway: str = ""
        self._last_official: str = ""

    # ---- tool dispatch -------------------------------------------------

    def _dispatch(self, name: str, args: dict):
        if name == "get_cnn_assessment":
            top = self.cnn.get("model_top") or []
            return {
                "counterfeit_probability": self.cnn.get("fake_probability"),
                "verdict": self.cnn.get("verdict"),
                "n_photos": len(self.images),
                "per_photo": self.cnn.get("per_image", []),
                "likely_model": top[0][0] if top else "unknown",
                "model_candidates": [{"model": m, "p": p} for m, p in top[:3]],
            }
        if name == "get_reference_checks":
            ref = reference_for(args.get("model", ""))
            self._ref_source = ref.get("source")
            self._ref_model = ref.get("model", "")
            return ref
        if name == "inspect_aspect":
            idx = int(args.get("photo_index", 0))
            aspect = args.get("aspect", "overall")
            if not (0 <= idx < len(self.images)):
                return {"error": f"photo_index out of range (have {len(self.images)} photos)"}
            desc = vision_inspect(self.client, self.vision_model, self.images[idx], aspect)
            return {"photo_index": idx, "aspect": aspect, "observation": desc}
        if name == "verify_colorway":
            cw = args.get("colorway", "")
            res = verify_colorway(self.client, self.search_model,
                                  args.get("model", self._ref_model), cw)
            self._last_colorway = cw
            self._last_official = res.get("official", "")
            return res
        return {"error": f"unknown tool {name}"}

    # ---- main loop -----------------------------------------------------

    def run(self) -> AuthReport:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content":
                f"Authenticate this pair. {len(self.images)} photo(s) uploaded "
                f"(indices 0..{len(self.images) - 1}). Begin with get_cnn_assessment."},
        ]
        steps = 0
        for steps in range(1, self.max_steps + 1):
            resp = self.client.chat.completions.create(
                model=self.loop_model, messages=messages,
                tools=TOOL_SCHEMAS, tool_choice="auto",
                temperature=0, max_tokens=900,
            )
            msg = resp.choices[0].message
            tool_calls = getattr(msg, "tool_calls", None) or []
            # echo the assistant turn (with tool_calls) back into the history
            messages.append({
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {"id": tc.id, "type": "function",
                     "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                    for tc in tool_calls
                ],
            })
            if not tool_calls:
                # model answered without a tool — nudge it to submit, then stop
                self.trace.append(f"step {steps}: assistant spoke without a tool call")
                messages.append({"role": "user", "content":
                                 "Call submit_report now with your best assessment."})
                continue

            for tc in tool_calls:
                name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                if name == "submit_report":
                    self.trace.append(f"step {steps}: submit_report")
                    return self._finalize(args, steps)
                self.trace.append(f"step {steps}: {name}({json.dumps(args)[:80]})")
                result = self._dispatch(name, args)
                messages.append({"role": "tool", "tool_call_id": tc.id,
                                 "content": json.dumps(result, ensure_ascii=False)})

        # step cap reached without a report → honest fallback
        self.trace.append(f"step cap ({self.max_steps}) reached without submit_report")
        return AuthReport(
            verdict="uncertain", confidence=0.0,
            summary="The agent did not reach a confident conclusion within its step "
                    "budget. Recommend human review.",
            model=self._ref_model, colorway=self._last_colorway,
            colorway_official=self._last_official,
            cnn_probability=self.cnn.get("fake_probability"),
            source=self._ref_source, steps=steps, trace=self.trace,
        )

    def _finalize(self, args: dict, steps: int) -> AuthReport:
        verdict = args.get("verdict", "uncertain")
        if verdict not in ("likely_authentic", "uncertain", "likely_counterfeit"):
            verdict = "uncertain"
        try:
            conf = float(args.get("confidence", 0.0))
        except (TypeError, ValueError):
            conf = 0.0
        return AuthReport(
            verdict=verdict, confidence=max(0.0, min(1.0, conf)),
            summary=str(args.get("summary", "")),
            checks=args.get("checks", []) or [],
            model=self._ref_model,
            colorway=str(args.get("colorway", "") or self._last_colorway),
            colorway_official=str(args.get("colorway_official", "") or self._last_official),
            cnn_probability=self.cnn.get("fake_probability"),
            source=self._ref_source, steps=steps, trace=self.trace,
        )
