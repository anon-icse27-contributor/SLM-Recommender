"""Hybrid cascade (selective escalation): a cheap single judge by default, a council only when
the single judge is unsure.

This is the deployable answer to "no configuration wins outright" (Section~\\ref{sec:eval}). The
single model is the most balanced and by far the cheapest judge, while a council only helps once
the agents genuinely disagree, which is rare. The cascade runs the single judge on every item and
pays for a council ONLY on the items whose single-judge confidence falls below ``escalate_below``.
The gate is the single judge's OWN confidence, which is available before any council call, so the
policy is realizable at deployment -- there is no oracle peeking at the label.

``escalate_to`` names the council (default ``round_robin``, the strongest council on hard queries)
and ``escalate_below`` is the confidence threshold. Every verdict is tagged in ``raw['_cascade']``
with whether it escalated and the base judge's verdict/confidence, so eval can recover the
escalation fraction and the blended cost from the stored result alone.
"""

from __future__ import annotations

from ..data import Item, Verdict
from .base import BaseStrategy
from .game_debate import GameDebateStrategy
from .game_market import GameMarketStrategy
from .round_robin import RoundRobinStrategy
from .single import SingleStrategy

# Councils the cascade may escalate to (a single judge can never escalate to itself).
_ESCALATORS: dict[str, type[BaseStrategy]] = {
    "round_robin": RoundRobinStrategy,
    "game_market": GameMarketStrategy,
    "game_debate": GameDebateStrategy,
}


class CascadeStrategy(BaseStrategy):
    """Run ``single``; escalate to a council only when single confidence < ``escalate_below``."""

    name = "cascade"

    def __init__(self, cfg, chat_fn):
        super().__init__(cfg, chat_fn)
        extra = cfg.extra or {}
        # Default threshold 1.0 == "escalate whenever the single judge is not maximally certain":
        # a parameter-free, interpretable policy. Lower it to escalate fewer items.
        self.escalate_below = float(extra.get("escalate_below", 1.0))
        esc_name = str(extra.get("escalate_to", "round_robin"))
        if esc_name not in _ESCALATORS:
            raise ValueError(f"cascade: unknown escalate_to {esc_name!r}; "
                             f"known: {sorted(_ESCALATORS)}")
        self.escalate_to_name = esc_name
        # Both sub-judges share the SAME StrategyConfig and chat_fn (same model, temperature,
        # seed), so the cascade's sub-verdicts are bit-for-bit the standalone single/council
        # verdicts -- the cascade is a faithful composition, not a re-tuned re-run.
        self.base = SingleStrategy(cfg, chat_fn)
        self.escalator = _ESCALATORS[esc_name](cfg, chat_fn)

    def judge(self, item: Item) -> Verdict:
        v0 = self.base.judge(item)
        if v0.confidence >= self.escalate_below:
            v0.raw["_cascade"] = {
                "escalated": False,
                "escalate_below": self.escalate_below,
                "base_verdict": v0.verdict,
                "base_confidence": v0.confidence,
            }
            return v0
        v1 = self.escalator.judge(item)
        v1.raw["_cascade"] = {
            "escalated": True,
            "escalate_to": self.escalate_to_name,
            "escalate_below": self.escalate_below,
            "base_verdict": v0.verdict,
            "base_confidence": v0.confidence,
        }
        return v1
