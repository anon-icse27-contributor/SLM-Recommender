from council import prompts
from council.data import Item

ITEM = Item.from_dict({
    "id": "m__q0",
    "model_name": "fischer",
    "model_path": "Demos/Symbolic/fischer.xml",
    "requirement_nl": "Two processes never enter the critical section simultaneously.",
    "candidate_tctl": "A[] forall (i:id_t) forall (j:id_t) P(i).cs && P(j).cs imply i==j",
    "ground_truth_tctl": "SECRET_GROUND_TRUTH_FORMULA_XYZ",
    "label": "correct",
})
XML = "<nta><declaration>int x;</declaration></nta>"


def _flatten(msgs):
    return "\n".join(m["content"] for m in msgs)


def test_judge_prompt_structure_and_content():
    msgs = prompts.judge_prompt(ITEM, XML)
    assert [m["role"] for m in msgs] == ["system", "user"]
    text = _flatten(msgs)
    assert ITEM.requirement_nl in text
    assert ITEM.candidate_tctl in text
    assert XML in text
    assert "JSON" in text


def test_no_prompt_leaks_ground_truth():
    builders = [
        prompts.judge_prompt(ITEM, XML),
        prompts.role_judge_prompt(ITEM, XML, prompts.ROLES[0][1]),
        prompts.debate_proponent_prompt(ITEM, XML),
        prompts.debate_opponent_prompt(ITEM, XML),
        prompts.debate_judge_prompt(ITEM, XML, "pro arg", "opp arg"),
        prompts.market_prompt(ITEM, XML),
    ]
    for msgs in builders:
        assert "SECRET_GROUND_TRUTH_FORMULA_XYZ" not in _flatten(msgs)


def test_missing_model_xml_is_graceful():
    text = _flatten(prompts.judge_prompt(ITEM, ""))
    assert "model XML not available" in text


def test_debate_judge_includes_both_arguments():
    text = _flatten(prompts.debate_judge_prompt(ITEM, XML, "PRO_TEXT", "OPP_TEXT"))
    assert "PRO_TEXT" in text and "OPP_TEXT" in text


def test_market_prompt_asks_for_stake():
    assert "stake" in _flatten(prompts.market_prompt(ITEM, XML)).lower()


def test_judge_prompt_asks_for_highlights_and_alternatives():
    text = _flatten(prompts.judge_prompt(ITEM, XML))
    assert "highlights" in text and "alternatives" in text
    assert "quote" in text and "polarity" in text


def test_market_prompt_asks_for_highlights_and_alternatives():
    text = _flatten(prompts.market_prompt(ITEM, XML))
    assert "highlights" in text and "alternatives" in text


def test_debate_judge_prompt_asks_for_highlights_and_alternatives():
    text = _flatten(prompts.debate_judge_prompt(ITEM, XML, "p", "o"))
    assert "highlights" in text and "alternatives" in text


def test_roles_are_distinct():
    names = [r[0] for r in prompts.ROLES]
    assert len(names) == len(set(names)) >= 3
