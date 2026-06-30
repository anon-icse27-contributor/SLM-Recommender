"""Game-theoretic game 1 -- COMPETITIVE debate (zero-sum).

A proponent argues the candidate is correct, an opponent argues it is incorrect (and proposes
a fix); an impartial judge then decides. The payoff structure (judge rewards the more rigorous
side) forces explicit naming of the defect.
"""

from __future__ import annotations

from .. import prompts
from ..data import Alternative, Item, Verdict
from ..llm import extract_json
from .base import BaseStrategy


class GameDebateStrategy(BaseStrategy):
    name = "game_debate"

    def judge(self, item: Item) -> Verdict:
        xml = self.read_xml(item)
        seed = self.cfg.seed

        db = self.cfg.debias_prompt
        pro_raw = self.complete(prompts.debate_proponent_prompt(item, xml, debias=db), seed)
        pro_arg = (extract_json(pro_raw) or {}).get("argument", pro_raw).strip()
        opp_raw = self.complete(prompts.debate_opponent_prompt(item, xml, prior_argument=pro_arg, debias=db), seed + 1)
        opp_obj = extract_json(opp_raw) or {}
        opp_arg = str(opp_obj.get("argument", opp_raw)).strip()
        opp_correction = opp_obj.get("correction")
        if isinstance(opp_correction, str):
            opp_correction = opp_correction.strip() or None

        verdict = self.judge_call(
            prompts.debate_judge_prompt(item, xml, pro_arg, opp_arg, debias=db), seed + 2,
            item_id=item.id)

        # Recommender list: the judge's own alternatives win. If it gave only a single legacy
        # correction, promote it; if it gave neither, borrow the opponent's proposed fix.
        if verdict.is_incorrect and not verdict.alternatives:
            if verdict.correction:
                verdict.alternatives = [Alternative(verdict.correction, "")]
            elif opp_correction:
                verdict.alternatives = [Alternative(opp_correction, "proposed by the opponent")]
                verdict.correction = opp_correction

        verdict.raw = {
            "proponent": pro_raw,
            "opponent": opp_raw,
            "judge": verdict.raw,
        }
        return verdict
