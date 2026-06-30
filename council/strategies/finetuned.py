"""Identical to single; only the model tag (in the config) points to the fine-tuned model.
No fine-tuning code lives here -- the fine-tuned model is a separate artifact pulled into
Ollama and referenced by name."""

from __future__ import annotations

from .single import SingleStrategy


class FineTunedStrategy(SingleStrategy):
    name = "finetuned"
