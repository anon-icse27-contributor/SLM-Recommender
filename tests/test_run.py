import json

from council.data import Item
from council.eval import compute_metrics, records_from_results
from council.run import build_strategy_config, load_items_multi, run_experiment


def item(_id, label="incorrect", nl="requirement", ft="operator_flip"):
    return Item.from_dict({
        "id": _id, "model_name": "fischer", "model_path": "x/f.xml",
        "requirement_nl": nl, "candidate_tctl": "A[] x", "ground_truth_tctl": "A[] y",
        "label": label, "fault_type": ft, "split": "famous",
    })


def good_chat(messages, *, temperature, seed):
    text = "".join(m["content"] for m in messages)
    if "RAISE_ME" in text:
        raise RuntimeError("boom")
    return '{"verdict":"incorrect","confidence":0.9,"correction":"A[] y","rationale":"r"}'


def cfg(tmp_path, **kw):
    base = {"name": "t", "strategy": "single", "model": "qwen3.5:9b",
            "models_dir": str(tmp_path), "seed": 0, "temperature": 0.1}
    base.update(kw)
    return base


def test_run_experiment_structure_and_provenance(tmp_path):
    items = [item("a"), item("b")]
    res = run_experiment(cfg(tmp_path), items, good_chat, commit="abc123", timestamp="T")
    assert res["strategy"] == "single" and res["model"] == "qwen3.5:9b"
    assert res["commit"] == "abc123" and res["n_items"] == 2
    assert res["config"]["seed"] == 0          # config copied verbatim
    assert res["results"][0]["verdict"]["verdict"] == "incorrect"
    assert res["results"][0]["ground_truth_tctl"] == "A[] y"


def test_run_experiment_isolates_item_errors(tmp_path):
    items = [item("ok"), item("boom", nl="please RAISE_ME now")]
    res = run_experiment(cfg(tmp_path), items, good_chat, timestamp="T")
    by_id = {r["id"]: r for r in res["results"]}
    assert by_id["ok"]["verdict"]["verdict"] == "incorrect"
    # the failing item still produced a (conservative) verdict, no crash
    assert by_id["boom"]["verdict"]["confidence"] == 0.0
    assert "error:RuntimeError" in by_id["boom"]["verdict"]["rationale"]


def test_run_then_eval_pipeline(tmp_path):
    items = [item("a", label="incorrect"), item("b", label="incorrect")]
    res = run_experiment(cfg(tmp_path), items, good_chat, timestamp="T")
    metrics = compute_metrics(records_from_results(res))
    # both faults detected as incorrect -> recall 1.0
    assert metrics["overall"]["recall_incorrect"] == 1.0


def test_load_items_multi_dedups_by_id(tmp_path):
    from council.data import write_items
    p1, p2 = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    write_items([item("dup"), item("x")], p1)
    write_items([item("dup"), item("y")], p2)
    items = load_items_multi([str(p1), str(p2)])
    assert sorted(i.id for i in items) == ["dup", "x", "y"]   # dup collapsed


def test_build_strategy_config_defaults(tmp_path):
    sc = build_strategy_config(cfg(tmp_path))
    assert sc.model == "qwen3.5:9b" and sc.temperature == 0.1 and sc.n_agents == 3


def hl_chat(messages, *, temperature, seed):
    return json.dumps({
        "verdict": "incorrect", "confidence": 0.9,
        "alternatives": [{"tctl": "A[] y", "reason": "r"}],
        "highlights": [{"source": "candidate_tctl", "quote": "A[]", "polarity": "suspect",
                        "reason": "r"}],
        "rationale": "r",
    })


def test_run_experiment_resolves_highlight_offsets(tmp_path):
    # item candidate_tctl == "A[] x"; the quoted "A[]" must be located by run.py.
    res = run_experiment(cfg(tmp_path), [item("a")], hl_chat, timestamp="T")
    v = res["results"][0]["verdict"]
    hl = v["highlights"][0]
    assert hl["quote"] == "A[]" and (hl["start"], hl["end"]) == (0, 3)
    assert v["alternatives"][0]["tctl"] == "A[] y"
