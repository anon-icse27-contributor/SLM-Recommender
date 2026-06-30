import json

import pytest

from council.data import Alternative, Highlight, Item, Verdict
from council.llm import FakeChat
from council.strategies import (
    FineTunedStrategy,
    GameDebateStrategy,
    GameMarketStrategy,
    RoundRobinStrategy,
    SingleStrategy,
    StrategyConfig,
    make_strategy,
    parse_verdict,
)
from council.strategies.base import merge_alternatives, merge_highlights

ITEM = Item.from_dict({
    "id": "m__q0",
    "model_name": "fischer",
    "model_path": "x/fischer.xml",
    "requirement_nl": "mutual exclusion",
    "candidate_tctl": "A[] x",
    "ground_truth_tctl": "A[] x",
    "label": "correct",
})


def cfg(tmp_path, **kw):
    kw.setdefault("model", "qwen3.5:9b")
    kw.setdefault("models_dir", str(tmp_path))
    return StrategyConfig(**kw)


# ----------------------------------------------------------------- parse_verdict

def test_parse_verdict_correct_drops_correction():
    v = parse_verdict('{"verdict":"correct","confidence":0.9,"correction":"A[] z"}')
    assert v.verdict == "correct" and v.confidence == 0.9 and v.correction is None


def test_parse_verdict_incorrect_keeps_correction():
    v = parse_verdict('{"verdict":"incorrect","confidence":0.8,"correction":"A[] z"}')
    assert v.correction == "A[] z"


def test_parse_verdict_stake_as_confidence():
    assert parse_verdict('{"verdict":"incorrect","stake":0.7}').confidence == 0.7


def test_parse_verdict_clamps_and_defaults():
    assert parse_verdict('{"verdict":"incorrect","confidence":5}').confidence == 1.0
    assert parse_verdict('{"verdict":"correct"}').confidence == 0.5  # default


@pytest.mark.parametrize("bad", ["garbage", '{"foo":1}', '{"verdict":"maybe"}', ""])
def test_parse_verdict_none(bad):
    assert parse_verdict(bad) is None


@pytest.mark.parametrize("value,expected", [
    ("Correct.", "correct"),
    ("INCORRECT (the bound is wrong)", "incorrect"),
    ("the query is correct", "correct"),
])
def test_parse_verdict_tolerant_variants(value, expected):
    assert parse_verdict('{"verdict": "%s", "confidence": 0.6}' % value).verdict == expected


def test_parse_verdict_flags_defaulted_confidence():
    v = parse_verdict('{"verdict":"correct"}')                 # no confidence reported
    assert v.confidence == 0.5 and v.raw.get("_confidence_defaulted") is True
    v2 = parse_verdict('{"verdict":"correct","confidence":0.9}')
    assert "_confidence_defaulted" not in v2.raw


# ----------------------------------------------------------- parse_verdict: recommender fields

def test_parse_verdict_parses_alternatives_and_sets_correction():
    v = parse_verdict(json.dumps({
        "verdict": "incorrect", "confidence": 0.7,
        "alternatives": [
            {"tctl": "A[] x", "reason": "safety as invariant"},
            {"tctl": "A[] not (E<> y)", "reason": "via negation"},
        ],
    }))
    assert [a.tctl for a in v.alternatives] == ["A[] x", "A[] not (E<> y)"]
    assert v.alternatives[0].reason == "safety as invariant"
    assert v.correction == "A[] x"          # best (first) alternative


def test_parse_verdict_caps_alternatives_at_three():
    alts = [{"tctl": f"A[] q{i}"} for i in range(5)]
    v = parse_verdict(json.dumps({"verdict": "incorrect", "confidence": 0.5, "alternatives": alts}))
    assert len(v.alternatives) == 3


def test_parse_verdict_keeps_one_alternative_reading_when_correct():
    # all-recommender: a correct verdict keeps EXACTLY 1 alternative valid reading; correction stays None
    v = parse_verdict(json.dumps({
        "verdict": "correct", "confidence": 0.9,
        "alternatives": [{"tctl": "A[] x"}, {"tctl": "A[] y"}]}))
    assert len(v.alternatives) == 1 and v.alternatives[0].tctl == "A[] x"
    assert v.correction is None   # a reading, not a fix


def test_parse_verdict_legacy_correction_without_alternatives():
    v = parse_verdict('{"verdict":"incorrect","confidence":0.8,"correction":"A[] y"}')
    assert v.correction == "A[] y" and v.alternatives == []


def test_parse_verdict_coerces_list_correction_to_first_string():
    # an off-spec model may emit correction as a list; correction must stay str|None and the
    # downstream merger (run inside multi-agent strategies) must not crash.
    v = parse_verdict(json.dumps({"verdict": "incorrect", "confidence": 0.7,
                                  "correction": ["A[] x", "E<> y"]}))
    assert v.correction == "A[] x"
    assert merge_alternatives([v])[0].tctl == "A[] x"      # no AttributeError


def test_parse_verdict_non_string_correction_becomes_none():
    v = parse_verdict(json.dumps({"verdict": "incorrect", "confidence": 0.7,
                                  "correction": {"weird": 1}}))
    assert v.correction is None


def test_parse_verdict_parses_highlights_with_defaults():
    v = parse_verdict(json.dumps({
        "verdict": "incorrect", "confidence": 0.6,
        "highlights": [
            {"source": "candidate_tctl", "quote": "E<>", "polarity": "suspect", "reason": "should be A[]"},
            {"quote": "never", "polarity": "BOGUS"},        # missing source, bad polarity -> defaults
            {"quote": "", "polarity": "suspect"},           # empty quote -> dropped
        ],
    }))
    assert len(v.highlights) == 2
    assert v.highlights[0].quote == "E<>"
    assert v.highlights[1].source == "candidate_tctl"       # default source
    assert v.highlights[1].polarity == "suspect"            # bad polarity -> default


# ------------------------------------------------------------------------- mergers

def test_merge_highlights_dedups():
    v1 = Verdict("incorrect", 0.8, None, "r",
                 highlights=[Highlight("candidate_tctl", "E<>", "suspect", "a")])
    v2 = Verdict("incorrect", 0.7, None, "r",
                 highlights=[Highlight("candidate_tctl", "E<>", "suspect", "dup"),
                             Highlight("requirement_nl", "never", "supports_incorrect", "b")])
    merged = merge_highlights([v1, v2])
    keys = {(h.source, h.quote) for h in merged}
    assert keys == {("candidate_tctl", "E<>"), ("requirement_nl", "never")}


def test_merge_alternatives_dedups_and_caps():
    v1 = Verdict("incorrect", 0.9, None, "r", alternatives=[Alternative("A[] x", "p")])
    v2 = Verdict("incorrect", 0.6, None, "r",
                 alternatives=[Alternative("A[]  x", "dup-ws"), Alternative("A[] y", "q")])
    v3 = Verdict("incorrect", 0.5, None, "r", alternatives=[Alternative("A[] z")])
    merged = merge_alternatives([v1, v2, v3], limit=3)
    assert [a.tctl for a in merged] == ["A[] x", "A[] y", "A[] z"]


def test_merge_alternatives_falls_back_to_legacy_correction():
    v = Verdict("incorrect", 0.8, "A[] legacy", "rat")
    merged = merge_alternatives([v])
    assert merged[0].tctl == "A[] legacy"


def test_merge_highlights_is_case_sensitive():
    # TCTL identifiers are case-sensitive (constant CS vs location cs) -> distinct spans kept.
    v = Verdict("incorrect", 0.8, None, "r", highlights=[
        Highlight("candidate_tctl", "CS", "suspect", "a"),
        Highlight("candidate_tctl", "cs", "suspect", "b")])
    assert {h.quote for h in merge_highlights([v])} == {"CS", "cs"}


# ----------------------------------------------------------------- single / finetuned

def test_single(tmp_path):
    fc = FakeChat(['{"verdict":"incorrect","confidence":0.8,"correction":"A[] y","rationale":"r"}'])
    v = SingleStrategy(cfg(tmp_path), fc.chat).judge(ITEM)
    assert v.verdict == "incorrect" and v.confidence == 0.8 and v.correction == "A[] y"
    assert len(fc.calls) == 1


def test_single_fallback_after_retry(tmp_path):
    fc = FakeChat(["nonsense", "still nonsense"])           # retries=1 -> 2 calls
    v = SingleStrategy(cfg(tmp_path), fc.chat).judge(ITEM)
    assert v.verdict == "incorrect" and v.confidence == 0.0
    assert v.rationale.startswith("fallback")
    assert len(fc.calls) == 2


def test_finetuned_is_single_with_name(tmp_path):
    fc = FakeChat(['{"verdict":"correct","confidence":0.6}'])
    s = FineTunedStrategy(cfg(tmp_path), fc.chat)
    assert s.name == "finetuned"
    assert s.judge(ITEM).verdict == "correct"


# ----------------------------------------------------------------- round_robin (deliberation)

def test_round_robin_consensus_round1_stops_early(tmp_path):
    # All three agree in round 1 -> consensus -> no second round (3 calls only).
    fc = FakeChat([
        '{"verdict":"incorrect","confidence":0.8,"correction":"A[] fix"}',
        '{"verdict":"incorrect","confidence":0.7}',
        '{"verdict":"incorrect","confidence":0.6}',
    ])
    v = RoundRobinStrategy(cfg(tmp_path, n_agents=3), fc.chat).judge(ITEM)
    assert v.verdict == "incorrect" and v.confidence == 1.0
    assert v.raw["consensus"] is True and v.raw["rounds"] == 1
    assert v.correction == "A[] fix"          # highest-confidence incorrect of the final round
    assert len(fc.calls) == 3


def test_round_robin_second_round_converges(tmp_path):
    # Round 1 splits -> a second round runs; agents converge in round 2 (mind change).
    fc = FakeChat([
        '{"verdict":"correct","confidence":0.6}',                        # r1 seat0
        '{"verdict":"incorrect","confidence":0.7,"correction":"A[] y"}',  # r1 seat1
        '{"verdict":"correct","confidence":0.6}',                        # r1 seat2 -> no consensus
        '{"verdict":"incorrect","confidence":0.8,"correction":"A[] y"}',  # r2 seat0 (changed mind)
        '{"verdict":"incorrect","confidence":0.7}',                      # r2 seat1
        '{"verdict":"incorrect","confidence":0.6}',                      # r2 seat2 -> consensus
    ])
    v = RoundRobinStrategy(cfg(tmp_path, n_agents=3), fc.chat).judge(ITEM)
    assert v.verdict == "incorrect" and v.confidence == 1.0
    assert v.raw["rounds"] == 2 and v.raw["consensus"] is True
    assert v.correction == "A[] y"
    assert len(fc.calls) == 6


def test_round_robin_no_consensus_majority_of_final_round(tmp_path):
    # Still split after round 2 -> majority of the final round (2 incorrect / 1 correct).
    inc, cor = '{"verdict":"incorrect","confidence":0.7}', '{"verdict":"correct","confidence":0.7}'
    fc = FakeChat([inc, inc, cor, inc, inc, cor])
    v = RoundRobinStrategy(cfg(tmp_path, n_agents=3), fc.chat).judge(ITEM)
    assert v.verdict == "incorrect" and v.confidence == pytest.approx(2 / 3)
    assert v.raw["rounds"] == 2 and v.raw["consensus"] is False
    assert len(fc.calls) == 6


def test_round_robin_tie_leans_incorrect(tmp_path):
    # Even panel, persistent tie after 2 rounds -> lean incorrect, confidence 0.5.
    inc, cor = '{"verdict":"incorrect","confidence":0.6}', '{"verdict":"correct","confidence":0.6}'
    fc = FakeChat([inc, cor, inc, cor])
    v = RoundRobinStrategy(cfg(tmp_path, n_agents=2), fc.chat).judge(ITEM)
    assert v.verdict == "incorrect" and v.confidence == 0.5
    assert v.raw["rounds"] == 2 and v.raw["consensus"] is False
    assert len(fc.calls) == 4


def test_round_robin_all_fallback_propagates(tmp_path):
    # Every agent unparseable -> all fall back to incorrect/0.0 -> unanimous -> stop after r1.
    # retries=1 default => 2 calls per agent => 6 calls for 3 agents.
    fc = FakeChat(["garbage"] * 6)
    v = RoundRobinStrategy(cfg(tmp_path, n_agents=3), fc.chat).judge(ITEM)
    assert v.verdict == "incorrect"
    assert v.raw["consensus"] is True and v.raw["rounds"] == 1
    assert v.raw["_fallback"] == "all_agents_fallback" and v.raw["n_fallback_agents"] == 3
    assert len(fc.calls) == 6


# --------------------------------------------------- multi-agent recommender aggregation

def _hl(quote, source="candidate_tctl", polarity="suspect"):
    return {"source": source, "quote": quote, "polarity": polarity, "reason": "r"}


def test_round_robin_aggregates_highlights_and_alternatives(tmp_path):
    # All three agree "incorrect" in round 1 (consensus). Highlights/alternatives from the
    # winning side are merged (deduped), best (highest-confidence) first.
    fc = FakeChat([
        json.dumps({"verdict": "incorrect", "confidence": 0.9,
                    "alternatives": [{"tctl": "A[] a", "reason": "p"}], "highlights": [_hl("E<>")]}),
        json.dumps({"verdict": "incorrect", "confidence": 0.8,
                    "alternatives": [{"tctl": "A[] b", "reason": "q"}],
                    "highlights": [_hl("never", "requirement_nl", "supports_incorrect")]}),
        json.dumps({"verdict": "incorrect", "confidence": 0.7,
                    "alternatives": [{"tctl": "A[]  a"}], "highlights": [_hl("E<>")]}),  # dups
    ])
    v = RoundRobinStrategy(cfg(tmp_path, n_agents=3), fc.chat).judge(ITEM)
    assert v.verdict == "incorrect"
    assert [a.tctl for a in v.alternatives] == ["A[] a", "A[] b"]   # deduped, best first
    assert v.correction == "A[] a"
    assert {(h.source, h.quote) for h in v.highlights} == {
        ("candidate_tctl", "E<>"), ("requirement_nl", "never")}


def test_game_market_aggregates_highlights_and_alternatives(tmp_path):
    # incorrect side outweighs (0.9+0.6 > 0.3); winners merged, sorted by stake.
    fc = FakeChat([
        json.dumps({"verdict": "incorrect", "stake": 0.9,
                    "alternatives": [{"tctl": "A[] m1"}], "highlights": [_hl("E<>")]}),
        json.dumps({"verdict": "correct", "stake": 0.3}),
        json.dumps({"verdict": "incorrect", "stake": 0.6,
                    "alternatives": [{"tctl": "A[] m2"}],
                    "highlights": [_hl("never", "requirement_nl", "supports_incorrect")]}),
    ])
    v = GameMarketStrategy(cfg(tmp_path, n_agents=3), fc.chat).judge(ITEM)
    assert v.verdict == "incorrect"
    assert [a.tctl for a in v.alternatives] == ["A[] m1", "A[] m2"]
    assert v.correction == "A[] m1"
    assert len(v.highlights) == 2


def test_game_debate_uses_judge_highlights_and_alternatives(tmp_path):
    fc = FakeChat([
        '{"argument":"fine"}',
        '{"argument":"flip","correction":"A[] opp_fix"}',
        json.dumps({"verdict": "incorrect", "confidence": 0.7,
                    "alternatives": [{"tctl": "A[] judge_fix", "reason": "best"}],
                    "highlights": [_hl("E<>")]}),
    ])
    v = GameDebateStrategy(cfg(tmp_path), fc.chat).judge(ITEM)
    assert v.alternatives[0].tctl == "A[] judge_fix"   # judge's own alternatives win
    assert v.correction == "A[] judge_fix"
    assert len(v.highlights) == 1


def test_game_debate_borrows_opponent_when_judge_has_no_alternatives(tmp_path):
    fc = FakeChat([
        '{"argument":"fine"}',
        '{"argument":"flip","correction":"A[] opp_fix"}',
        json.dumps({"verdict": "incorrect", "confidence": 0.7, "highlights": [_hl("E<>")]}),
    ])
    v = GameDebateStrategy(cfg(tmp_path), fc.chat).judge(ITEM)
    assert v.correction == "A[] opp_fix"
    assert [a.tctl for a in v.alternatives] == ["A[] opp_fix"]


# ----------------------------------------------------------------- game_debate

def test_game_debate_borrows_opponent_correction(tmp_path):
    fc = FakeChat([
        '{"argument":"it is fine"}',                                  # proponent
        '{"argument":"operator flipped","correction":"A[] opp_fix"}',  # opponent
        '{"verdict":"incorrect","confidence":0.7}',                    # judge (no correction)
    ])
    v = GameDebateStrategy(cfg(tmp_path), fc.chat).judge(ITEM)
    assert v.verdict == "incorrect" and v.correction == "A[] opp_fix"
    assert v.raw["proponent"] and v.raw["opponent"] and v.raw["judge"]
    assert len(fc.calls) == 3


# ----------------------------------------------------------------- game_market

def test_game_market_stake_weighted(tmp_path):
    fc = FakeChat([
        '{"verdict":"incorrect","stake":0.9,"correction":"A[] m"}',
        '{"verdict":"correct","stake":0.3}',
        '{"verdict":"correct","stake":0.3}',
    ])
    v = GameMarketStrategy(cfg(tmp_path, n_agents=3), fc.chat).judge(ITEM)
    assert v.verdict == "incorrect"                      # 0.9 > 0.6
    assert v.confidence == pytest.approx(0.9 / 1.5)
    assert v.correction == "A[] m"


# ----------------------------------------------------------------- registry

def test_make_strategy_known_and_unknown(tmp_path):
    fc = FakeChat(['{"verdict":"correct","confidence":1.0}'])
    s = make_strategy("single", cfg(tmp_path), fc.chat)
    assert isinstance(s, SingleStrategy)
    with pytest.raises(ValueError, match="unknown strategy"):
        make_strategy("nope", cfg(tmp_path), fc.chat)
