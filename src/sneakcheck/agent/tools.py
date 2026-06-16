"""Tool implementations + JSON schemas for the authentication agent.

The agent loop runs as text + tool calls (no images in the loop messages).
Image inspection happens *inside* ``inspect_aspect`` via a separate Groq vision
call, which returns a short text description back to the loop — this keeps the
loop cheap and avoids mixing images with tool-calling in one request.
"""

from __future__ import annotations

import base64
import io
import json
import re

from PIL import Image

ASPECTS = ["overall", "swoosh", "stitching", "toe_box", "heel",
           "size_label", "sole", "materials", "box_label"]

ASPECT_QUESTION = {
    "overall": "Describe this sneaker overall: silhouette, colorway, build quality, anything that looks off.",
    "swoosh": "Focus on the Nike swoosh: its shape, placement, and the stitching around it. Note any irregularity.",
    "stitching": "Focus on the stitching across panels: is it even, tight, and consistent, or loose/crooked?",
    "toe_box": "Focus on the toe box: perforation holes (size/evenness) and whether the toe looks bulbous or correctly shaped.",
    "heel": "Focus on the heel: embossing/branding crispness and shape.",
    "size_label": "Focus on the size/tongue label: read any text, and judge font crispness and alignment.",
    "sole": "Focus on the sole/midsole: shape, proportions, glue cleanliness, and any visible Air unit.",
    "materials": "Focus on the materials: leather grain vs plasticky/glossy look, panel thickness, finish.",
    "box_label": "Focus on the shoe BOX label / size tag if present: read the text (model name, size, style/SKU code, country) and judge font, spacing, and alignment. Fakes often get the style code, fonts, or spacing wrong.",
}


def _data_uri(image: Image.Image, max_side: int = 640) -> str:
    rgb = image.convert("RGB")
    if max(rgb.size) > max_side:
        ratio = max_side / max(rgb.size)
        rgb = rgb.resize((round(rgb.width * ratio), round(rgb.height * ratio)),
                         Image.LANCZOS)
    buf = io.BytesIO()
    rgb.save(buf, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def vision_inspect(client, vision_model: str, image: Image.Image,
                   aspect: str) -> str:
    """One focused Groq vision call describing a given aspect of one photo."""
    question = ASPECT_QUESTION.get(aspect, ASPECT_QUESTION["overall"])
    resp = client.chat.completions.create(
        model=vision_model,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": question + " Answer in 2-3 sentences, "
                 "factual and specific. Do not give a final real/fake verdict."},
                {"type": "image_url", "image_url": {"url": _data_uri(image)}},
            ],
        }],
        temperature=0,
        max_tokens=220,
    )
    return resp.choices[0].message.content.strip()


_OFFICIAL_VALUES = {"official", "not_official", "unverified", "unknown"}


def verify_colorway(client, search_model: str, model: str, colorway: str) -> dict:
    """Check whether a colorway is an OFFICIAL Nike/Jordan release via live web
    search (Groq compound system, server-side). A colorway Nike never released
    cannot be an authentic Nike product — but failing to confirm is NOT proof of
    fake (could be brand-new or obscure), so we return 'unverified' in that case.
    """
    if not colorway or not colorway.strip():
        return {"official": "unknown", "releases": [],
                "note": "No colorway provided to verify."}
    prompt = (
        f'Is the sneaker colorway "{colorway}" an OFFICIAL Nike/Jordan release for '
        f'the {model} silhouette? Search the web to check.\n'
        'Respond ONLY as JSON: {"official": "official|not_official|unverified", '
        '"releases": ["release name + year if known"], "note": "one sentence"}.\n'
        'Use "official" only with positive evidence of a genuine Nike release. Use '
        '"unverified" if you cannot confirm it (it may be brand-new or obscure) — do '
        'NOT answer "not_official" unless you find evidence it is a custom/fantasy '
        'colorway Nike never made.')
    try:
        resp = client.chat.completions.create(
            model=search_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0, max_tokens=500,
        )
        content = resp.choices[0].message.content or ""
    except Exception as exc:  # noqa: BLE001
        return {"official": "unverified", "releases": [],
                "note": f"web verification unavailable: {str(exc)[:90]}"}

    match = re.search(r"\{.*\}", content, re.S)
    if match:
        try:
            data = json.loads(match.group(0))
            official = str(data.get("official", "unverified")).lower()
            return {
                "official": official if official in _OFFICIAL_VALUES else "unverified",
                "releases": data.get("releases", []) or [],
                "note": str(data.get("note", ""))[:240],
            }
        except json.JSONDecodeError:
            pass
    return {"official": "unverified", "releases": [], "note": content[:240]}


# ---- JSON tool schemas exposed to the agent (OpenAI / Groq convention) ----

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "get_cnn_assessment",
            "description": "Get the in-house CNN's assessment of the uploaded pair: "
                           "aggregated counterfeit probability, per-photo scores, and "
                           "the most likely model. Call this first.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_reference_checks",
            "description": "Look up the model-specific authentication checkpoints "
                           "(what to verify, with the source) for a given silhouette. "
                           "Returns 'no reference' for unknown models.",
            "parameters": {
                "type": "object",
                "properties": {
                    "model": {"type": "string",
                              "description": "silhouette id, e.g. jordan1, jordan4, dunk, dunk_sb, airforce1, airmax90"},
                },
                "required": ["model"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_aspect",
            "description": "Visually inspect one aspect of one uploaded photo and get a "
                           "factual description. Use it to verify the reference checkpoints.",
            "parameters": {
                "type": "object",
                "properties": {
                    "photo_index": {"type": "integer", "description": "0-based index of the photo"},
                    "aspect": {"type": "string", "enum": ASPECTS},
                },
                "required": ["photo_index", "aspect"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "verify_colorway",
            "description": "Check via live web search whether a colorway is an OFFICIAL "
                           "Nike/Jordan release. A colorway Nike never released cannot be an "
                           "authentic Nike product. Returns official / not_official / unverified "
                           "(unverified = could not confirm, NOT proof of fake).",
            "parameters": {
                "type": "object",
                "properties": {
                    "model": {"type": "string", "description": "silhouette id, e.g. jordan1"},
                    "colorway": {"type": "string",
                                 "description": "the colorway you observed, e.g. 'bred', 'tropical pink', 'dark mocha'"},
                },
                "required": ["model", "colorway"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_report",
            "description": "Submit the final authentication report. Call this once you have "
                           "gathered enough evidence, or to report 'uncertain' when evidence "
                           "is weak or no reference exists.",
            "parameters": {
                "type": "object",
                "properties": {
                    "verdict": {"type": "string", "enum": ["likely_authentic", "uncertain", "likely_counterfeit"]},
                    "confidence": {"type": "number", "description": "0.0 to 1.0"},
                    "colorway": {"type": "string", "description": "the colorway you identified"},
                    "colorway_official": {"type": "string",
                                          "enum": ["official", "unverified", "not_official", "unknown"],
                                          "description": "result of verify_colorway"},
                    "checks": {
                        "type": "array",
                        "description": "per-checkpoint findings",
                        "items": {
                            "type": "object",
                            "properties": {
                                "aspect": {"type": "string"},
                                "finding": {"type": "string"},
                                "status": {"type": "string", "enum": ["consistent", "suspicious", "inconclusive"]},
                            },
                            "required": ["aspect", "finding", "status"],
                            "additionalProperties": False,
                        },
                    },
                    "summary": {"type": "string", "description": "2-4 sentence justification citing what was checked"},
                },
                "required": ["verdict", "confidence", "summary"],
                "additionalProperties": False,
            },
        },
    },
]
