"""Single shared synthesis LLM (Claude) - identical for all three engines for a fair benchmark.

Credentials come from the environment only (never written to disk):
  - OPENROUTER_API_KEY -> Anthropic SDK pointed at OpenRouter's Anthropic-compatible endpoint (no beta/fallback params)
  - otherwise ANTHROPIC_API_KEY / `ant auth login` -> first-party API with server-side refusal fallbacks
"""
from __future__ import annotations
import os
import anthropic

MODEL = "claude-opus-5-5"
OPENROUTER_MODEL = "anthropic/claude-opus-5.5"


class ClaudeLLM:
    def __init__(self, model: str | None = None, effort: str = "medium", max_tokens: int = 4000):
        key = os.environ.get("OPENROUTER_API_KEY")
        self.via_openrouter = bool(key)
        if self.via_openrouter:
            self.client = anthropic.Anthropic(base_url="https://openrouter.ai/api", auth_token=key, api_key=None)
            self.model = model or OPENROUTER_MODEL
        else:
            self.client, self.model = anthropic.Anthropic(), model or MODEL
        self.effort, self.max_tokens = effort, max_tokens

    def generate(self, system: str, user: str) -> dict:
        kw = dict(model=self.model, max_tokens=self.max_tokens, system=system,
                  messages=[{"role": "user", "content": user}], output_config={"effort": self.effort})
        if self.via_openrouter:
            msg = self.client.messages.create(**kw)
        else:
            with self.client.beta.messages.stream(**kw, betas=["server-side-fallback-2026-07-01"], fallbacks="default") as s:
                msg = s.get_final_message()
        if msg.stop_reason == "refusal":
            return {"text": "The request was declined by the model's safety policy. No answer produced.", "output_tokens": msg.usage.output_tokens}
        return {"text": "".join(b.text for b in msg.content if b.type == "text"), "output_tokens": msg.usage.output_tokens}
