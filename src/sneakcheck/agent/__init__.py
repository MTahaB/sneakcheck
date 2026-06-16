"""Bounded authentication agent (Groq tool-calling + vision).

Escalation layer for UNCERTAIN CNN verdicts: the agent reasons like a human
authenticator — looks up the model-specific checkpoints, inspects the relevant
aspects of the photos, and returns a cited, per-check evidence report. It is
deliberately bounded (fixed tools, capped steps) and never an oracle: weak
evidence or an unknown release → "uncertain, human review".
"""

from .agent import AuthenticationAgent, AuthReport

__all__ = ["AuthenticationAgent", "AuthReport"]
