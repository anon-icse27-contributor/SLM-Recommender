"""All prompt templates in one place. Thesis-aligned: expert role, zero-shot, explicit
analysis steps, UPPAAL hints, enforced JSON output. The council sees the NL requirement, the
model XML, and the candidate TCTL -- never the ground truth."""

from __future__ import annotations

from .data import Item
from .llm import Message

TCTL_REFERENCE = """UPPAAL TCTL query syntax:
- A[] phi   : phi holds in every reachable state (invariant / safety).
- E<> phi   : phi holds in some reachable state (reachability / possibility).
- A<> phi   : on every path phi eventually holds (liveness).
- E[] phi   : there exists a path on which phi always holds.
- phi --> psi : "leads to" (whenever phi holds, psi eventually holds).
- Atomic props reference model locations (Process.Location) and variables.
- Quantifiers over scalar/int ranges: forall (i : T) ... , exists (i : T) ...
- Boolean operators: not, &&, ||, imply ; "deadlock" is a keyword.
- IMPORTANT: path quantifiers (A/E) must NOT be nested (no A[] (E<> ...))."""

# De-biased reference for the prompt-circularity ablation (single_open): identical to TCTL_REFERENCE
# but WITHOUT the "no nested path quantifiers" line, which names one of the injected fault types.
TCTL_REFERENCE_OPEN = """UPPAAL TCTL query syntax:
- A[] phi   : phi holds in every reachable state (invariant / safety).
- E<> phi   : phi holds in some reachable state (reachability / possibility).
- A<> phi   : on every path phi eventually holds (liveness).
- E[] phi   : there exists a path on which phi always holds.
- phi --> psi : "leads to" (whenever phi holds, psi eventually holds).
- Atomic props reference model locations (Process.Location) and variables.
- Quantifiers over scalar/int ranges: forall (i : T) ... , exists (i : T) ...
- Boolean operators: not, &&, ||, imply ; "deadlock" is a keyword."""

ANALYSIS_STEPS = """Work through these steps before judging:
1. Decompose the requirement into its atomic conditions and its temporal intent.
2. Note any genuine ambiguities -- but do not invent them. A natural-language indefinite
   ("a train", "ein Zug") may be faithfully formalized by a single representative instance or
   by symmetry; it does not necessarily require a universal quantifier.
3. Map the NL concepts onto the model's locations and variables. Before treating a state/value
   meaning as a defect (e.g. "s==7 must be the Leader"), confirm it from the model XML; if the
   XML does not let you confirm the mapping, do NOT count it against the candidate.
4. Decide whether the candidate faithfully formalizes the requirement. A query that is
   syntactically different from how you would write it can still be correct: semantic and
   commutative equivalence (reordered &&/|| operands, equivalent quantifier forms, an invariant
   encoding of a bounded property) counts as CORRECT. Judge meaning, not style. A requirement may
   admit MORE THAN ONE faithful reading (an ambiguous "or", a bound that could be inclusive or
   exclusive); the candidate is CORRECT as long as it is one defensible reading -- the mere
   existence of other valid readings is NEVER a defect.
5. Vote "incorrect" ONLY if you can name a specific, concrete defect -- which token is wrong and
   what it should be. Vague unease, stylistic preference, or an unconfirmable mapping is NOT
   grounds for "incorrect"; when no concrete defect is nameable, vote "correct".
6. Decide the verdict from steps 1-5 FIRST and on its own merits. THEN point at your evidence
   (highlights) and add the recommendation exactly as the schema requires -- the recommendation is
   reported after the verdict and NEVER changes it."""

# De-biased steps for the prompt-circularity ablation (single_open): step 4 keeps the
# meaning-not-style and ambiguity-is-not-a-defect PRINCIPLES (so specificity guidance is unchanged)
# but drops the operator/quantifier/bound EXAMPLES, which name the kinds of fault we inject.
ANALYSIS_STEPS_OPEN = """Work through these steps before judging:
1. Decompose the requirement into its atomic conditions and its temporal intent.
2. Note any genuine ambiguities -- but do not invent them. A natural-language indefinite
   ("a train", "ein Zug") may be faithfully formalized by a single representative instance or
   by symmetry; it does not necessarily require a universal quantifier.
3. Map the NL concepts onto the model's locations and variables. Before treating a state/value
   meaning as a defect (e.g. "s==7 must be the Leader"), confirm it from the model XML; if the
   XML does not let you confirm the mapping, do NOT count it against the candidate.
4. Decide whether the candidate faithfully formalizes the requirement. A query written differently
   from how you would write it can still be correct as long as it means the same thing. Judge
   meaning, not style. A requirement may admit MORE THAN ONE faithful reading; the candidate is
   CORRECT as long as it is one defensible reading -- the mere existence of other valid readings is
   NEVER a defect.
5. Vote "incorrect" ONLY if you can name a specific, concrete defect -- which token is wrong and
   what it should be. Vague unease, stylistic preference, or an unconfirmable mapping is NOT
   grounds for "incorrect"; when no concrete defect is nameable, vote "correct".
6. Decide the verdict from steps 1-5 FIRST and on its own merits. THEN point at your evidence
   (highlights) and add the recommendation exactly as the schema requires -- the recommendation is
   reported after the verdict and NEVER changes it."""

VERDICT_SCHEMA = """You may reason through the steps first. Then END your reply with EXACTLY ONE
JSON object in this schema -- it must be the LAST thing you output, with no text after it:
{
  "verdict": "correct" | "incorrect",
  "confidence": <number between 0 and 1>,
  "highlights": [
    {
      "source": "candidate_tctl" | "requirement_nl" | "model_xml",
      "quote": "<a SHORT span copied VERBATIM from that source -- the exact words you point at>",
      "polarity": "supports_correct" | "supports_incorrect" | "suspect",
      "reason": "<why this span matters, in a few words>"
    }
  ],
  "alternatives": [
    {"tctl": "<an alternative or corrected TCTL query>",
     "reason": "<what it fixes, or which equally-valid reading of the requirement it captures>"}
  ],
  "rationale": "<one or two sentences>"
}

Rules for the evidence fields:
- highlights: cite the DECISIVE spans. Copy each "quote" EXACTLY as it appears in the source
  (do NOT paraphrase and do NOT count character positions -- just copy the words). If the
  verdict is "correct", give at least one "supports_correct" span showing WHY the query is
  faithful. If "incorrect", give at least one "suspect"/"supports_incorrect" span on the
  candidate_tctl marking precisely which token(s) must be re-examined. One to four spans suffice.
- alternatives: filled AFTER and independently of the verdict -- it NEVER changes the verdict.
  If the verdict is "incorrect", give EXACTLY 3 corrected queries, best FIRST. If the verdict is
  "correct", the candidate is faithful and STAYS correct; additionally give EXACTLY 1 alternative
  formalization that an engineer could equally accept -- a different valid way to write the SAME
  property. This is an optional suggestion, never a defect and never a correction. Each "reason"
  refers back to the requirement."""

_ROLE_INTRO = (
    "You are an expert in formal methods, temporal logic, and requirements engineering. "
    "You judge whether a candidate UPPAAL-TCTL query correctly formalizes a natural-language "
    "requirement for a given timed-automata model. You reason precisely and concisely.\n\n"
)
SYSTEM_ROLE = _ROLE_INTRO + TCTL_REFERENCE
SYSTEM_ROLE_OPEN = _ROLE_INTRO + TCTL_REFERENCE_OPEN


def _model_block(model_xml: str) -> str:
    if not model_xml.strip():
        return "(model XML not available)"
    return f"```xml\n{model_xml}\n```"


def _task_block(item: Item, model_xml: str) -> str:
    return (
        f"## Natural-language requirement\n{item.requirement_nl}\n\n"
        f"## UPPAAL model\n{_model_block(model_xml)}\n\n"
        f"## Candidate TCTL query (to be judged)\n{item.candidate_tctl}"
    )


# ----------------------------------------------------------------- single / role

def judge_prompt(item: Item, model_xml: str, debias: bool = False) -> list[Message]:
    # debias=True drops the fault-type hints (no-nesting rule, operator/quantifier/bound examples)
    # for the prompt-circularity ablation; everything else is identical.
    system = SYSTEM_ROLE_OPEN if debias else SYSTEM_ROLE
    steps = ANALYSIS_STEPS_OPEN if debias else ANALYSIS_STEPS
    user = (
        f"{_task_block(item, model_xml)}\n\n{steps}\n\n{VERDICT_SCHEMA}"
    )
    return [{"role": "system", "content": system},
            {"role": "user", "content": user}]


# Distinct reviewer roles for round_robin / game_market (perspective diversity, one model).
ROLES: list[tuple[str, str]] = [
    ("literalist",
     "You are the LITERALIST reviewer. Your ONLY job: compare each token in the candidate "
     "against the requirement, one-by-one. Check in this exact order:\n"
     "1. Path quantifier: is A[]/E<>/A<>/E[] the right one?\n"
     "2. Logical operators: are &&/|| used where the requirement says 'and'/'or'?\n"
     "3. Comparison operators: ==, !=, <=, >=, <, > — do they match the requirement's bound direction?\n"
     "4. Numeric bounds: does every number in the candidate match the requirement exactly?\n"
     "5. Location/variable names: do they refer to real names in the model XML?\n"
     "Do not reason about meaning — only match tokens against the requirement."),

    ("semanticist",
     "You are the SEMANTICIST reviewer. Your ONLY job: check whether the TEMPORAL MEANING "
     "of the candidate matches the requirement's intent. Ask yourself:\n"
     "1. Is this property safety (bad thing never happens: A[]) or liveness (good thing eventually: E<>)?\n"
     "2. Does the path quantifier encode the right modality? A[] = always on all paths; "
     "E<> = exists a path where eventually; A<> = all paths eventually; E[] = exists a path always.\n"
     "3. Does the formula scope cover the right time window (e.g., 'within N time units' -> Pr[<=N])?\n"
     "4. Could the formula diverge from the intent while still parsing? Flag it ONLY if you can state the\n"
     "   specific divergence; equivalent-but-differently-written formulas are correct.\n"
     "Focus on intent, not syntax."),

    ("auditor",
     "You are the AUDITOR reviewer. Run this fault checklist; vote 'incorrect' if and ONLY if "
     "you can name a SPECIFIC triggering defect (quote the exact wrong token). If you cannot "
     "point to a concrete defect, the candidate is correct -- do not flag vague doubt:\n"
     "1. ILLEGAL NESTING: Does the candidate contain nested path quantifiers like A[] E<> or E<> A[]? "
     "UPPAAL does not allow this.\n"
     "2. OPERATOR FLIP: Is && used where the requirement means || (or vice versa) so it parses but means the opposite?\n"
     "3. BOUND OFF-BY-ONE: Is a numeric bound off from what the requirement says? (ANY mismatch counts -- 1500 vs 1501 is a defect, not a rounding nicety.)\n"
     "4. MISSING NEGATION: Does the requirement say 'never' or 'not' but the candidate lacks 'not'?\n"
     "5. QUANTIFIER CONFUSION: Is forall used where exists is needed (or vice versa)?\n"
     "6. PATH QUANTIFIER SWAP: A[] vs E<> -- the most commonly confused pair.\n"
     "Vote 'incorrect' only with a named, checkable defect from this list; otherwise vote 'correct'."),
]


# De-biased roles for the prompt-circularity ablation: same three perspectives (token match,
# temporal meaning, concrete-defect gate) but WITHOUT the explicit fault checklists that name the
# injected fault types. The concrete-defect / equivalent-is-correct gates are kept, so specificity
# guidance is unchanged.
ROLES_OPEN: list[tuple[str, str]] = [
    ("literalist",
     "You are the LITERALIST reviewer. Your ONLY job: compare each token in the candidate against "
     "the requirement, one-by-one, and decide whether each token faithfully reflects what the "
     "requirement asks. Do not reason about meaning -- only match tokens against the requirement."),
    ("semanticist",
     "You are the SEMANTICIST reviewer. Your ONLY job: check whether the temporal meaning of the "
     "candidate matches the requirement's intent. Flag a divergence ONLY if you can state the "
     "specific divergence; equivalent-but-differently-written formulas are correct. Focus on "
     "intent, not syntax."),
    ("auditor",
     "You are the AUDITOR reviewer. Judge whether the candidate faithfully formalizes the "
     "requirement and vote 'incorrect' if and ONLY if you can name a SPECIFIC triggering defect "
     "(quote the exact wrong token). If you cannot point to a concrete defect, the candidate is "
     "correct -- do not flag vague doubt."),
]


def role_judge_prompt(item: Item, model_xml: str, role_instruction: str) -> list[Message]:
    user = (
        f"{role_instruction}\n\n{_task_block(item, model_xml)}\n\n{ANALYSIS_STEPS}\n\n"
        f"{VERDICT_SCHEMA}"
    )
    return [{"role": "system", "content": SYSTEM_ROLE},
            {"role": "user", "content": user}]


# ----------------------------------------------------------------- round_robin (deliberation)

def _deliberation_transcript(prior_turns: list[dict]) -> str:
    """Format the discussion so far for the next speaker (verdict + short rationale per turn)."""
    if not prior_turns:
        return "(You speak first -- there is no prior discussion yet.)"
    lines = []
    for t in prior_turns:
        corr = f" Proposed correction: {t['correction']}." if t.get("correction") else ""
        lines.append(
            f"- {t['role']} (round {t.get('round')}) judged \"{t['verdict']}\" "
            f"[confidence {float(t.get('confidence', 0.0)):.2f}]: {t.get('rationale', '')}{corr}")
    return "\n".join(lines)


def deliberation_prompt(item: Item, model_xml: str, role_instruction: str,
                        prior_turns: list[dict], round_no: int,
                        dissenter: dict | None = None, debias: bool = False) -> list[Message]:
    """One agent's turn in the sequential round-robin: it sees the discussion so far and adds
    its own judgement. Round > 1 explicitly invites reconsideration. When a dissenter is
    supplied (round 2+), the agent must explicitly CHALLENGE or CONCEDE to the dissenter."""
    reconsider = ""
    if round_no > 1:
        if dissenter:
            reconsider = (
                f"The highest-confidence dissenter was **{dissenter['role']}** "
                f"(confidence {dissenter['confidence']:.2f}): \"{dissenter['rationale']}\"\n\n"
                "You MUST do one of the following:\n"
                "  (a) CHALLENGE: quote the specific claim you disagree with and explain the error, OR\n"
                "  (b) CONCEDE: state exactly which point changed your mind and update your verdict.\n"
                "Do not repeat arguments already made. Move the discussion forward.\n\n"
            )
        else:
            reconsider = (
                "The panel has not yet reached consensus. Reconsider in light of the "
                "discussion -- change your mind if a colleague is right, or hold firm and "
                "explain why.\n\n"
            )
    steps = ANALYSIS_STEPS_OPEN if debias else ANALYSIS_STEPS
    user = (
        f"{role_instruction}\n\n{_task_block(item, model_xml)}\n\n"
        f"## Panel discussion so far\n{_deliberation_transcript(prior_turns)}\n\n"
        f"{reconsider}Give YOUR own judgement. Engage with your colleagues' points; if one is "
        f"mistaken, say which and why.\n\n{steps}\n\n{VERDICT_SCHEMA}"
    )
    return [{"role": "system", "content": SYSTEM_ROLE_OPEN if debias else SYSTEM_ROLE},
            {"role": "user", "content": user}]


# ----------------------------------------------------------------- debate (competitive)

def debate_proponent_prompt(item: Item, model_xml: str, debias: bool = False) -> list[Message]:
    user = (
        f"{_task_block(item, model_xml)}\n\n"
        "You are the PROPONENT. Argue, as convincingly and specifically as you can, that the "
        "candidate TCTL CORRECTLY formalizes the requirement. Cite concrete model elements.\n\n"
        'Respond with EXACTLY ONE JSON object: {"argument": "<your argument>"}'
    )
    return [{"role": "system", "content": SYSTEM_ROLE_OPEN if debias else SYSTEM_ROLE},
            {"role": "user", "content": user}]


def debate_opponent_prompt(item: Item, model_xml: str, prior_argument: str | None = None,
                           debias: bool = False) -> list[Message]:
    rebuttal = ""
    if prior_argument:
        rebuttal = (
            f"\n\n## Proponent's argument (rebut this specifically)\n{prior_argument}\n\n"
            "Your task: Argue the candidate is INCORRECT. Name the SPECIFIC TOKEN that is wrong. "
            "If the proponent made a valid point, concede it -- then explain why the candidate is still wrong overall."
        )
    user = (
        f"{_task_block(item, model_xml)}\n\n"
        "You are the OPPONENT. Search hard for a real defect; if you find one, argue as "
        "specifically as you can that the candidate is INCORRECT, naming the precise wrong token "
        "and proposing a corrected query. But do NOT fabricate: if after a genuine search you "
        "find no concrete defect, say so plainly and set correction to null -- conceding a "
        f"correct candidate is a valid and rewarded move.{rebuttal}\n\n"
        'Respond with EXACTLY ONE JSON object: '
        '{"argument": "<your argument>", "correction": "<corrected TCTL or null>"}'
    )
    return [{"role": "system", "content": SYSTEM_ROLE_OPEN if debias else SYSTEM_ROLE},
            {"role": "user", "content": user}]


def debate_judge_prompt(item: Item, model_xml: str, proponent: str, opponent: str,
                        debias: bool = False) -> list[Message]:
    bound_note = "" if debias else (
        "Note: ANY numeric bound mismatch (e.g. 1500 vs 1501) is a real defect, never negligible.\n\n")
    user = (
        f"{_task_block(item, model_xml)}\n\n"
        f"## PROPONENT (argues correct)\n{proponent}\n\n"
        f"## OPPONENT (argues incorrect)\n{opponent}\n\n"
        "You are the impartial JUDGE. Decide what is TRUE, not who argued better. Check the "
        "candidate token-by-token against the requirement and model YOURSELF -- do not restrict "
        "yourself to the point the opponent happened to attack. Vote 'incorrect' ONLY if there is "
        "a specific, verifiable defect (a concrete wrong token you can confirm). A polished "
        "argument with no confirmable defect does not win; a vague or fabricated objection loses. "
        + bound_note
        + VERDICT_SCHEMA
    )
    return [{"role": "system", "content": SYSTEM_ROLE_OPEN if debias else SYSTEM_ROLE},
            {"role": "user", "content": user}]


# ----------------------------------------------------------------- market (collaborative)

def market_prompt(item: Item, model_xml: str, role_instruction: str | None = None,
                  debias: bool = False) -> list[Message]:
    role = f"{role_instruction}\n\n" if role_instruction else ""
    steps = ANALYSIS_STEPS_OPEN if debias else ANALYSIS_STEPS
    user = (
        f"{role}{_task_block(item, model_xml)}\n\n{steps}\n\n"
        "Give your verdict AND a stake between 0 and 1 expressing how much you would bet on "
        "being right. Stake high only when you are sure -- a wrong high-stake call costs you.\n\n"
        "Also cite the decisive spans (highlights, quoted VERBATIM). Separately from and after your "
        "verdict (it does NOT change the verdict), always add a recommendation: if incorrect, "
        "EXACTLY 3 corrected queries; if correct, EXACTLY 1 alternative formalization an engineer "
        "could equally accept (a valid way to write the same property, never a defect).\n\n"
        "You may reason first, then END your reply with EXACTLY ONE JSON object (the LAST thing "
        "you output, nothing after it):\n"
        '{\n  "verdict": "correct" | "incorrect",\n  "stake": <number between 0 and 1>,\n'
        '  "highlights": [{"source": "candidate_tctl"|"requirement_nl"|"model_xml", '
        '"quote": "<verbatim span>", "polarity": "supports_correct"|"supports_incorrect"|"suspect", '
        '"reason": "<why>"}],\n'
        '  "alternatives": [{"tctl": "<corrected query (3 if incorrect) or alternative reading (1 if correct)>", '
        '"reason": "<why, refer to the requirement>"}],\n'
        '  "rationale": "<one or two sentences>"\n}'
    )
    return [{"role": "system", "content": SYSTEM_ROLE_OPEN if debias else SYSTEM_ROLE},
            {"role": "user", "content": user}]
