"""Local reference of model-specific authentication checkpoints.

Distilled from public legit-check guides (legitcheck.app universal guides).
Using a curated local KB rather than live web scraping makes the agent robust
(no flaky network at inference) and honest about its sources. Each entry is
cited; colorway notes capture intentional design quirks (e.g. the Travis Scott
reversed swoosh) so the agent does NOT flag them as fake.

This is intentionally small — it covers the well-represented silhouettes. An
unknown model returns no reference, which the agent treats as a reason to stay
uncertain rather than guess.
"""

from __future__ import annotations

# aspect values must match tools.ASPECTS
KNOWN_CHECKS: dict[str, dict] = {
    "jordan1": {
        "source": "legitcheck.app — Air Jordan 1 universal guide",
        "checks": [
            {"aspect": "swoosh", "look_for": "smooth even curvature with short, consistent stitching; fakes show uneven/long stitches or a misshapen swoosh"},
            {"aspect": "toe_box", "look_for": "fully punched, evenly spaced perforations; not bulbous. Fakes: shallow/irregular holes, puffy toe"},
            {"aspect": "size_label", "look_for": "crisp, correctly spaced font on the tongue size tag with the Jumpman; fakes blur or misalign the text"},
            {"aspect": "heel", "look_for": "deeply embossed Wings logo with sharp lines; fakes are shallow or soft"},
            {"aspect": "materials", "look_for": "genuine leather grain and matte finish; fakes look plasticky or over-glossy"},
        ],
        "colorway_notes": {
            "travis scott": "The sideways/REVERSED swoosh is CORRECT by design on Travis Scott AJ1 — never flag it as fake.",
            "fragment": "Fragment collabs can have unusual swoosh/branding placement by design.",
        },
    },
    "jordan4": {
        "source": "legitcheck.app — Air Jordan 4 guide",
        "checks": [
            {"aspect": "swoosh", "look_for": "clean small swoosh on the side with tidy stitching"},
            {"aspect": "toe_box", "look_for": "the plastic 'wings'/eyelets are crisp and correctly shaped; mesh is evenly woven, not too coarse"},
            {"aspect": "heel", "look_for": "the heel tab Jumpman and font are sharp and correctly sized"},
            {"aspect": "sole", "look_for": "midsole shape and translucency correct; clean glue lines, no excess glue"},
            {"aspect": "size_label", "look_for": "inner size tag font crisp and aligned"},
        ],
        "colorway_notes": {},
    },
    "dunk": {
        "source": "legitcheck.app — Nike Dunk guide",
        "checks": [
            {"aspect": "swoosh", "look_for": "even stitching, correct thickness; panels meet cleanly"},
            {"aspect": "materials", "look_for": "panel leather is full and creases naturally; fakes look thin/cardboard-like"},
            {"aspect": "size_label", "look_for": "tongue tag font and layout correct"},
            {"aspect": "sole", "look_for": "midsole proportions correct, clean foxing tape, no glue stains"},
        ],
        "colorway_notes": {},
    },
    "dunk_sb": {
        "source": "legitcheck.app — Nike SB Dunk guide",
        "checks": [
            {"aspect": "materials", "look_for": "premium SB materials and zoom-air tongue tag where applicable"},
            {"aspect": "swoosh", "look_for": "clean stitching and correct shape"},
            {"aspect": "size_label", "look_for": "SB-specific tongue branding and crisp font"},
            {"aspect": "sole", "look_for": "thick SB insole and correct midsole shape"},
        ],
        "colorway_notes": {},
    },
    "airforce1": {
        "source": "legitcheck.app — Air Force 1 guide",
        "checks": [
            {"aspect": "swoosh", "look_for": "stitching even, swoosh correctly proportioned"},
            {"aspect": "heel", "look_for": "embossed 'AIR' and rear branding crisp and correctly spaced"},
            {"aspect": "size_label", "look_for": "tongue tag font and spacing correct"},
            {"aspect": "sole", "look_for": "midsole shape correct, clean stitching around the sole, no glue"},
        ],
        "colorway_notes": {},
    },
    "airmax90": {
        "source": "legitcheck.app — Air Max 90 guide",
        "checks": [
            {"aspect": "overall", "look_for": "panel layout and TPU accents correctly shaped"},
            {"aspect": "sole", "look_for": "visible Air unit clear and correctly sized; clean midsole"},
            {"aspect": "size_label", "look_for": "tongue tag crisp"},
        ],
        "colorway_notes": {},
    },
}

# silhouettes we don't have a reference for resolve here
GENERIC_NOTE = ("No model-specific reference on file for this silhouette. "
                "Without a known-good reference, authenticity cannot be judged "
                "confidently — recommend human review.")


def reference_for(model: str) -> dict:
    """Return the checklist + source for a model, or a 'no reference' marker."""
    entry = KNOWN_CHECKS.get((model or "").lower())
    if not entry:
        return {"model": model, "has_reference": False, "note": GENERIC_NOTE,
                "source": None, "checks": [], "colorway_notes": {}}
    # The box label (style/SKU code, fonts) is a strong, model-agnostic signal —
    # append it so the agent inspects it whenever a box photo is provided.
    checks = list(entry["checks"]) + [
        {"aspect": "box_label",
         "look_for": "if a box is shown: the style/SKU code, size, and fonts match "
                     "official Nike formatting; fakes often have a wrong style code, "
                     "spacing, or font"},
    ]
    return {"model": model, "has_reference": True, "note": "",
            "source": entry["source"], "checks": checks,
            "colorway_notes": entry.get("colorway_notes", {})}
