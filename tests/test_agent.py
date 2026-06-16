"""Offline test of the authentication agent loop with a scripted fake client.

Validates that the tool-calling loop dispatches tools (CNN assessment,
reference lookup, vision inspection) and produces an AuthReport — without any
network call to Groq.
"""

import json
from types import SimpleNamespace

from PIL import Image

from sneakcheck.agent.agent import AuthenticationAgent


def _tool_call(call_id, name, args):
    return SimpleNamespace(
        id=call_id, type="function",
        function=SimpleNamespace(name=name, arguments=json.dumps(args)),
    )


def _message(content="", tool_calls=None):
    return SimpleNamespace(content=content, tool_calls=tool_calls)


def _resp(message):
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class FakeGroq:
    """Scripts the loop: each create() with `tools` returns the next planned
    tool call; a create() without `tools` is a vision call → canned text."""

    def __init__(self):
        self.loop_script = [
            _message(tool_calls=[_tool_call("c1", "get_cnn_assessment", {})]),
            _message(tool_calls=[_tool_call("c2", "get_reference_checks", {"model": "jordan1"})]),
            _message(tool_calls=[_tool_call("c3", "verify_colorway", {"model": "jordan1", "colorway": "bred"})]),
            _message(tool_calls=[_tool_call("c4", "inspect_aspect", {"photo_index": 0, "aspect": "swoosh"})]),
            _message(tool_calls=[_tool_call("c5", "submit_report", {
                "verdict": "likely_authentic",
                "confidence": 0.78,
                "colorway": "bred",
                "colorway_official": "official",
                "checks": [{"aspect": "swoosh", "finding": "even stitching, correct curvature", "status": "consistent"}],
                "summary": "Bred is a genuine release, swoosh stitching is consistent, and the CNN score is low.",
            })]),
        ]
        self._i = 0
        self.vision_calls = 0
        self.compound_calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        if "compound" in (kwargs.get("model") or ""):  # verify_colorway web search
            self.compound_calls += 1
            return _resp(_message(content='{"official": "official", "releases": ["Air Jordan 1 Bred (2016)"], "note": "Genuine OG colorway."}'))
        if "tools" in kwargs:                       # agent loop turn
            msg = self.loop_script[self._i]
            self._i += 1
            return _resp(msg)
        self.vision_calls += 1                      # vision inspect call
        return _resp(_message(content="The swoosh shows even, tight stitching and a clean curve."))


def test_agent_loop_produces_report():
    client = FakeGroq()
    images = [Image.new("RGB", (200, 200), (180, 180, 180))]
    cnn = {"fake_probability": 0.12, "verdict": "authentic",
           "per_image": [0.12], "model_top": [("jordan1", 0.9)]}

    report = AuthenticationAgent(client, images, cnn).run()

    assert report.verdict == "likely_authentic"
    assert 0.0 <= report.confidence <= 1.0
    assert report.model == "jordan1"
    assert report.colorway == "bred"
    assert report.colorway_official == "official"
    assert report.cnn_probability == 0.12
    assert report.source and "legitcheck" in report.source.lower()
    assert len(report.checks) == 1 and report.checks[0]["aspect"] == "swoosh"
    assert client.vision_calls == 1          # inspect_aspect made one vision call
    assert client.compound_calls == 1        # verify_colorway hit the web-search model
    assert any("verify_colorway" in t for t in report.trace)


def test_agent_step_cap_falls_back_to_uncertain():
    """If the model never submits, the agent returns an honest 'uncertain'."""
    client = FakeGroq()
    # script only non-terminal tool calls → never submits
    client.loop_script = [
        _message(tool_calls=[_tool_call(f"c{i}", "get_cnn_assessment", {})])
        for i in range(10)
    ]
    images = [Image.new("RGB", (200, 200), (180, 180, 180))]
    cnn = {"fake_probability": 0.5, "verdict": "uncertain", "per_image": [0.5], "model_top": []}

    report = AuthenticationAgent(client, images, cnn, max_steps=4).run()
    assert report.verdict == "uncertain"
    assert report.steps == 4
