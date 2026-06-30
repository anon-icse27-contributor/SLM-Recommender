"""Baseline: one SLM, one prompt, one verdict."""

from __future__ import annotations

from .. import prompts
from ..data import Item, Verdict
from .base import BaseStrategy


class SingleStrategy(BaseStrategy):
    name = "single"

    def judge(self, item: Item) -> Verdict:
        xml = self.read_xml(item)
        return self.judge_call(prompts.judge_prompt(item, xml, debias=self.cfg.debias_prompt),
                               self.cfg.seed, item_id=item.id)
