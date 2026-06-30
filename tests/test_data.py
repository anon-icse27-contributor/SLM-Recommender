import json

import pytest

from council.data import (
    FAULT_TYPES,
    Alternative,
    FaultType,
    Highlight,
    Item,
    Verdict,
    flatten_model_path,
    load_items,
    read_model_xml,
    resolve_highlight_offsets,
    resolve_model_xml,
    write_items,
)

GOOD = {
    "id": "train-gate__q5",
    "model_name": "train-gate",
    "model_path": "Demos/Symbolic/train-gate.xml",
    "requirement_nl": "Train 0 can cross while others wait.",
    "candidate_tctl": "E<> Train(0).Cross",
    "ground_truth_tctl": "E<> Train(0).Cross",
    "label": "correct",
    "fault_type": "none",
    "source": "DEIS-Tools/uppaal-models",
    "query_class": "reachability_E",
    "nl_quality": 4,
}


def test_from_dict_happy_path():
    it = Item.from_dict(GOOD)
    assert it.id == "train-gate__q5"
    assert it.label == "correct"
    assert it.nl_quality == 4
    assert it.split == "main"


def test_model_xml_path_alias():
    d = dict(GOOD)
    d["model_xml_path"] = d.pop("model_path")
    it = Item.from_dict(d)
    assert it.model_path == "Demos/Symbolic/train-gate.xml"


def test_unknown_fields_preserved_in_extra_and_roundtrip():
    d = dict(GOOD, has_nl=True, extraction="xml_embedded")
    it = Item.from_dict(d)
    assert it.extra["has_nl"] is True
    assert it.extra["extraction"] == "xml_embedded"
    # round-trip keeps the extras
    again = Item.from_dict(it.to_dict())
    assert again.extra["extraction"] == "xml_embedded"
    assert again.candidate_tctl == it.candidate_tctl


@pytest.mark.parametrize("missing", ["id", "candidate_tctl", "ground_truth_tctl", "label"])
def test_missing_required_raises(missing):
    d = dict(GOOD)
    d.pop(missing)
    with pytest.raises(ValueError, match="missing required"):
        Item.from_dict(d)


def test_invalid_label_raises():
    with pytest.raises(ValueError, match="invalid label"):
        Item.from_dict(dict(GOOD, label="maybe"))


def test_load_items_skips_blanks_and_comments(tmp_path):
    p = tmp_path / "items.jsonl"
    p.write_text(
        "\n# a comment\n" + json.dumps(GOOD) + "\n  \n" + json.dumps(dict(GOOD, id="x2")) + "\n",
        encoding="utf-8",
    )
    items = load_items(p)
    assert [i.id for i in items] == ["train-gate__q5", "x2"]


def test_load_items_reports_bad_line(tmp_path):
    p = tmp_path / "bad.jsonl"
    p.write_text(json.dumps(GOOD) + "\n{not json}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"bad.jsonl:2:"):
        load_items(p)


def test_write_then_load_roundtrip(tmp_path):
    p = tmp_path / "out.jsonl"
    write_items([Item.from_dict(GOOD)], p)
    (it,) = load_items(p)
    assert it.id == GOOD["id"]


def test_flatten_and_resolve(tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    flat = flatten_model_path("Demos/Symbolic/train-gate.xml")
    assert flat == "Demos__Symbolic__train-gate.xml"
    (models / flat).write_text("<nta>hi</nta>", encoding="utf-8")
    it = Item.from_dict(GOOD)
    assert resolve_model_xml(it, models).name == flat
    assert read_model_xml(it, models) == "<nta>hi</nta>"


def test_read_model_xml_truncates(tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    (models / flatten_model_path(GOOD["model_path"])).write_text("x" * 1000, encoding="utf-8")
    out = read_model_xml(Item.from_dict(GOOD), models, max_bytes=100)
    assert "truncated" in out
    assert len(out) < 1000


def test_resolve_missing_returns_none(tmp_path):
    assert resolve_model_xml(Item.from_dict(GOOD), tmp_path) is None
    assert read_model_xml(Item.from_dict(GOOD), tmp_path) == ""


def test_verdict_helpers():
    v = Verdict("incorrect", 0.8, "E<> x", "because", raw={"k": 1})
    assert v.is_incorrect
    assert v.to_dict()["correction"] == "E<> x"


def test_fault_types_enum():
    assert "operator_flip" in FAULT_TYPES
    assert FaultType.NONE.value == "none"


# ---------------------------------------------------------------- highlights / alternatives

def test_highlight_to_dict():
    h = Highlight(source="candidate_tctl", quote="E<>", polarity="suspect", reason="why",
                  start=0, end=3)
    assert h.to_dict() == {"source": "candidate_tctl", "quote": "E<>", "polarity": "suspect",
                           "reason": "why", "start": 0, "end": 3}


def test_alternative_to_dict():
    assert Alternative("A[] x", "because").to_dict() == {"tctl": "A[] x", "reason": "because"}


def test_verdict_carries_highlights_and_alternatives():
    v = Verdict("incorrect", 0.8, None, "r",
                highlights=[Highlight("candidate_tctl", "E<>", "suspect", "w")],
                alternatives=[Alternative("A[] x", "fix")])
    d = v.to_dict()
    assert d["alternatives"][0]["tctl"] == "A[] x"
    assert d["highlights"][0]["polarity"] == "suspect"
    # correction is auto-derived from the best (first) alternative for backward compatibility
    assert v.correction == "A[] x"


def test_verdict_without_new_fields_is_empty_lists():
    d = Verdict("correct", 0.9, None, "r").to_dict()
    assert d["highlights"] == [] and d["alternatives"] == []


ITEM_FOR_OFFSETS = Item.from_dict({
    "id": "m__q0", "model_name": "fischer", "model_path": "x/fischer.xml",
    "requirement_nl": "Zu keinem Zeitpunkt zwei Prozesse.",
    "candidate_tctl": "E<> forall (i:id_t) P(i).cs",
    "ground_truth_tctl": "A[] forall (i:id_t) P(i).cs", "label": "incorrect",
})


def test_resolve_highlight_offsets_finds_quote_in_candidate():
    v = Verdict("incorrect", 0.8, None, "r",
                highlights=[Highlight("candidate_tctl", "E<>", "suspect", "w")])
    resolve_highlight_offsets(v, ITEM_FOR_OFFSETS, "<nta/>")
    h = v.highlights[0]
    assert (h.start, h.end) == (0, 3)
    assert ITEM_FOR_OFFSETS.candidate_tctl[h.start:h.end] == "E<>"


def test_resolve_highlight_offsets_requirement_source():
    v = Verdict("incorrect", 0.8, None, "r",
                highlights=[Highlight("requirement_nl", "keinem Zeitpunkt", "supports_incorrect", "w")])
    resolve_highlight_offsets(v, ITEM_FOR_OFFSETS, "")
    h = v.highlights[0]
    assert ITEM_FOR_OFFSETS.requirement_nl[h.start:h.end] == "keinem Zeitpunkt"


def test_resolve_highlight_offsets_quote_absent_is_minus_one():
    v = Verdict("incorrect", 0.8, None, "r",
                highlights=[Highlight("candidate_tctl", "NOTPRESENT", "suspect", "w")])
    resolve_highlight_offsets(v, ITEM_FOR_OFFSETS, "")
    assert (v.highlights[0].start, v.highlights[0].end) == (-1, -1)
