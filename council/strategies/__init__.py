"""The five council configurations, behind one Strategy protocol."""

from __future__ import annotations

from ..llm import ChatFn
from .base import BaseStrategy, Strategy, StrategyConfig, parse_verdict
from .cascade import CascadeStrategy
from .finetuned import FineTunedStrategy
from .game_debate import GameDebateStrategy
from .game_market import GameMarketStrategy
from .round_robin import RoundRobinStrategy
from .single import SingleStrategy
from .single_hq import SingleHQStrategy

STRATEGIES: dict[str, type[BaseStrategy]] = {
    cls.name: cls
    for cls in (SingleStrategy, RoundRobinStrategy, GameDebateStrategy,
                GameMarketStrategy, FineTunedStrategy, SingleHQStrategy, CascadeStrategy)
}


def make_strategy(name: str, cfg: StrategyConfig, chat_fn: ChatFn) -> Strategy:
    try:
        cls = STRATEGIES[name]
    except KeyError:
        raise ValueError(f"unknown strategy {name!r}; known: {sorted(STRATEGIES)}") from None
    return cls(cfg, chat_fn)


__all__ = [
    "Strategy", "StrategyConfig", "BaseStrategy", "parse_verdict",
    "STRATEGIES", "make_strategy",
    "SingleStrategy", "RoundRobinStrategy", "GameDebateStrategy",
    "GameMarketStrategy", "FineTunedStrategy", "SingleHQStrategy", "CascadeStrategy",
]
