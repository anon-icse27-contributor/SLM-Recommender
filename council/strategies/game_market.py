"""Game-theoretic game 2 -- COLLABORATIVE confidence market (contrast to the competitive
debate). N agents each give a verdict AND a stake; the decision is stake-weighted. Because a
wrong high-stake call is penalised post-hoc against the label (see eval calibration), the game
rewards honest confidence rather than out-arguing an opponent."""

from __future__ import annotations

from .. import prompts
from ..data import Item, Verdict
from .base import BaseStrategy, merge_alternatives, merge_highlights


class GameMarketStrategy(BaseStrategy):
    name = "game_market"

    def _roles(self):
        roles = prompts.ROLES_OPEN if self.cfg.debias_prompt else prompts.ROLES
        return [roles[i % len(roles)] for i in range(self.cfg.n_agents)]

    def judge(self, item: Item) -> Verdict:
        xml = self.read_xml(item)
        agents = []
        for i, (role_name, role_instr) in enumerate(self._roles()):
            v = self.judge_call(prompts.market_prompt(item, xml, role_instr,
                                                      debias=self.cfg.debias_prompt),
                                 self.cfg.seed + i, item_id=item.id)
            agents.append((role_name, v))

        # Stake-weighted vote (confidence carries the stake parsed from the response).
        w_inc = sum(v.confidence for _, v in agents if v.verdict == "incorrect")
        w_cor = sum(v.confidence for _, v in agents if v.verdict == "correct")
        total = w_inc + w_cor
        # Collaborative market: require the incorrect side to genuinely OUTWEIGH, not merely tie.
        # Ties (and the all-equal-stake degenerate case) default to "correct" -- the baseline
        # already has perfect recall, so the only headroom is specificity on correct items.
        final = "incorrect" if w_inc > w_cor else "correct"
        confidence = (w_inc if final == "incorrect" else w_cor) / total if total > 0 else 0.0

        # Evidence/recommendation from the winning side (highest stake first), merged.
        winners = sorted((v for _, v in agents if v.verdict == final),
                         key=lambda v: v.confidence, reverse=True)
        highlights = merge_highlights(winners)
        # Always recommend: 3 corrected queries if incorrect, 1 alternative reading if correct.
        alternatives = merge_alternatives(winners, limit=3 if final == "incorrect" else 1)
        correction = alternatives[0].tctl if (final == "incorrect" and alternatives) else None

        rationale = "; ".join(
            f"{name}:{v.verdict}(stake {v.confidence:.2f})" for name, v in agents)
        n_fb = sum(1 for _, v in agents if "_fallback" in v.raw)
        n_defaulted = sum(1 for _, v in agents if v.raw.get("_confidence_defaulted"))
        winner_defaulted = any(
            v.raw.get("_confidence_defaulted") for _, v in agents if v.verdict == final)
        raw = {
            "weights": {"incorrect": round(w_inc, 4), "correct": round(w_cor, 4),
                        "n_staked": len(agents) - n_defaulted, "n_defaulted": n_defaulted},
            # All stakes fabricated -> the market degenerated to a plain majority vote.
            "market_degenerated": bool(agents) and n_defaulted == len(agents),
            "agents": [{"role": name, **v.to_dict()} for name, v in agents],
        }
        # When every agent fell back, mark the council verdict as fallback (eval keys off this).
        if agents and n_fb == len(agents):
            raw["_fallback"] = "all_agents_fallback"
        # When the decisive (winning-side) stake was fabricated, the aggregate confidence is not
        # genuine -> flag it so eval keeps it out of Brier/ECE.
        if winner_defaulted:
            raw["_confidence_defaulted"] = True
        return Verdict(final, confidence, correction, rationale, raw=raw,
                       highlights=highlights, alternatives=alternatives)
