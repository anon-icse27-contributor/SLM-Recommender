"""Sequential round-robin deliberation (collaborative).

N role-based agents speak in turn, each seeing the discussion so far, for up to two rounds.
The panel stops early on consensus (a unanimous verdict); otherwise the final verdict is the
majority of the last round, ties leaning ``incorrect`` (missing a real fault is the costly
error). Confidence is the agreement share of the final round. This is the sequential,
collaborative council -- the contrast to the parallel game_market and the competitive
game_debate.
"""

from __future__ import annotations

from .. import prompts
from ..data import Item, Verdict
from .base import BaseStrategy, merge_alternatives, merge_highlights

MAX_ROUNDS = 2


class RoundRobinStrategy(BaseStrategy):
    name = "round_robin"

    def _roles(self):
        roles = prompts.ROLES_OPEN if self.cfg.debias_prompt else prompts.ROLES
        return [roles[i % len(roles)] for i in range(self.cfg.n_agents)]

    def judge(self, item: Item) -> Verdict:
        xml = self.read_xml(item)
        roles = self._roles()
        transcript: list[dict] = []                 # every turn, all rounds, in speaking order
        last_round: list[tuple[str, Verdict]] = []
        rounds_run = 0

        for rnd in range(1, MAX_ROUNDS + 1):
            rounds_run = rnd
            round_turns: list[tuple[str, Verdict]] = []

            # Identify the highest-confidence dissenter from the previous round (round 2+).
            # The dissenter is the agent whose verdict differs from the majority but had the
            # highest confidence -- forcing all agents in this round to engage with them.
            dissenter = None
            if rnd > 1 and last_round:
                majority = (
                    "incorrect"
                    if sum(1 for _, v in last_round if v.verdict == "incorrect") >= len(last_round) / 2
                    else "correct"
                )
                dissenters = [(name, v) for name, v in last_round if v.verdict != majority]
                if dissenters:
                    name, v = max(dissenters, key=lambda x: x[1].confidence)
                    dissenter = {"role": name, "confidence": v.confidence, "rationale": v.rationale}

            for seat, (role_name, role_instr) in enumerate(roles):
                msgs = prompts.deliberation_prompt(item, xml, role_instr, transcript, rnd,
                                                   dissenter=dissenter,
                                                   debias=self.cfg.debias_prompt)
                v = self.judge_call(msgs, self.cfg.seed + rnd * 100 + seat,
                                    item_id=item.id)
                transcript.append({"role": role_name, "round": rnd, **v.to_dict()})
                round_turns.append((role_name, v))
            last_round = round_turns
            if len({v.verdict for _, v in round_turns}) == 1:    # consensus -> stop early
                break

        n_inc = sum(1 for _, v in last_round if v.verdict == "incorrect")
        n_cor = len(last_round) - n_inc
        final = "incorrect" if n_inc >= n_cor else "correct"
        confidence = (n_inc if final == "incorrect" else n_cor) / max(1, len(last_round))
        consensus = len({v.verdict for _, v in last_round}) == 1

        # Evidence/recommendation from the winning side (highest confidence first), merged.
        winners = sorted((v for _, v in last_round if v.verdict == final),
                         key=lambda v: v.confidence, reverse=True)
        highlights = merge_highlights(winners)
        # Always recommend: 3 corrected queries if incorrect, 1 alternative reading if correct.
        alternatives = merge_alternatives(winners, limit=3 if final == "incorrect" else 1)
        correction = alternatives[0].tctl if (final == "incorrect" and alternatives) else None

        n_fb = sum(1 for _, v in last_round if "_fallback" in v.raw)
        mode = "consensus" if consensus else "majority"
        rationale = (f"{mode} after {rounds_run} round(s): "
                     + "; ".join(f"{name}:{v.verdict}({v.confidence:.2f})"
                                 for name, v in last_round))
        raw = {
            "rounds": rounds_run,
            "consensus": consensus,
            "final_round_votes": {"incorrect": n_inc, "correct": n_cor},
            "n_fallback_agents": n_fb,
            "transcript": transcript,
        }
        # Mark the council verdict as a fallback only when EVERY agent in the final round fell
        # back (eval keys off raw["_fallback"]); a real majority must not be nuked.
        if last_round and n_fb == len(last_round):
            raw["_fallback"] = "all_agents_fallback"
        return Verdict(final, confidence, correction, rationale, raw=raw,
                       highlights=highlights, alternatives=alternatives)
