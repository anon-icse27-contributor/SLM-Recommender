import pytest

from council.data import Item
from council.faultgen import (
    INJECTABLE,
    faults_for_item,
    generate_faults,
    inject_fault,
    make_balanced,
    tokenize,
)

# Real-shaped formulas from the DEIS dataset.
MUTEX = "A[] forall (i:id_t) forall (j:id_t) P(i).cs && P(j).cs imply i==j"
TRAIN = "E<> Train(0).Cross and (forall (i : id_t) i != 0 imply Train(i).Stop)"
DEADLOCK = "A[] not deadlock"
PROB = "Pr[<=100] (<> Done) >= 0.5"


def _norm(s):
    return "".join(s.split())


# ----------------------------------------------------------------- tokenizer

def test_tokenize_roundtrip_and_multichar():
    for f in (MUTEX, TRAIN, DEADLOCK, PROB):
        toks = tokenize(f)
        assert "".join(toks) == f                      # exact rejoin
    assert "A[]" in tokenize(DEADLOCK)
    assert "E<>" in tokenize(TRAIN)
    assert "-->" in tokenize("a --> b")


# ----------------------------------------------------------------- per-mutator

def test_operator_flip_symbol():
    out, desc = inject_fault(MUTEX, "operator_flip")
    assert "||" in out and "operator_flip" in desc


def test_operator_flip_word_operator():
    out, _ = inject_fault(TRAIN, "operator_flip")     # "and" -> "or"
    assert " or " in out and " and " not in out


def test_bound_change_targets_ordering_threshold():
    out, desc = inject_fault("A[] (Train(0).x > 10)", "bound_change")   # x>10 -> x>11
    assert "> 11" in out and "10 -> 11" in desc


def test_bound_change_skips_equality_state_value():
    # ==/!= values are state references now (-> wrong_state_reference), not magnitude bounds
    assert inject_fault("E<> (node1.s == 8)", "bound_change") is None


def test_bound_change_skips_bare_pr_estimation_horizon():
    # a bare Pr estimation horizon is left to missing_time_bound (contestable off-by-one label)
    assert inject_fault("Pr[<= 181] (<> node1.s == 8)", "bound_change") is None


def test_bound_change_inside_brackets_when_comparison_query():
    # a COMPARISON query (top-level >=) -> the Pr horizon IS a real asymmetric bound
    out, desc = inject_fault(PROB, "bound_change")    # Pr[<=100] (...) >= 0.5  -> 101
    assert "101" in out and "100 -> 101" in desc


def test_bound_change_strictness_when_no_bound_number():
    out, desc = inject_fault("A[] (x.t <= TLRI)", "bound_change")
    assert "<" in out and "<=" not in out and "<= -> <" in desc


def test_bound_change_not_applicable_without_numbers_or_cmp():
    assert inject_fault(DEADLOCK, "bound_change") is None


def test_quantifier_swap():
    assert inject_fault(DEADLOCK, "quantifier_swap")[0] == "E<> not deadlock"
    assert inject_fault(TRAIN, "quantifier_swap")[0].startswith("A[]")


def test_path_quantifier_nesting_is_illegal_nesting():
    out, desc = inject_fault(DEADLOCK, "path_quantifier_nesting")
    assert out == "A[] (E<> not deadlock)"
    assert "illegal" in desc


def test_path_quantifier_nesting_requires_leading_quantifier():
    assert inject_fault("Pr[<=100] (<> Done) >= 0.5", "path_quantifier_nesting") is None


def test_negation_remove():
    assert inject_fault(DEADLOCK, "negation")[0] == "A[] deadlock"


def test_negation_insert_when_none_present():
    out, _ = inject_fault("A[] x.safe", "negation")
    assert out == "A[] not (x.safe)"


def test_scope_quantifier_swap():
    out, _ = inject_fault(MUTEX, "scope_quantifier_swap")
    assert out.count("exists") == 1 and out.count("forall") == 1   # only first swapped


# --------------------------------------------------------- new mutators (ICSE expansion)

def test_wrong_state_reference_value_swap_no_xml():
    out, _ = inject_fault(TRAIN, "wrong_state_reference")   # i != 0 -> i != 1 (different index)
    assert "i != 1" in _norm(out).replace("!=", " != ") or "!=1" in _norm(out)


def test_wrong_state_reference_value_in_range_from_model():
    xml = "<template><name>Node</name><declaration>s := 0; s := 8;</declaration></template>"
    out, desc = inject_fault("E<> (node1.s == 8)", "wrong_state_reference", xml)
    assert "node1.s == 0" in out and "== 0 ->" not in desc   # picks the model's other value


def test_wrong_state_reference_location_swap():
    xml = ('<template><name>P</name>'
           '<location id="a"><name>cs</name></location>'
           '<location id="b"><name>wait</name></location></template>')
    out, _ = inject_fault("A[] P(1).cs", "wrong_state_reference", xml)
    assert out == "A[] P(1).wait"


def test_leadsto_imply_rewrites_leadsto():
    out, _ = inject_fault("P(1).req --> P(1).wait", "leadsto_imply")
    assert out == "A[] (P(1).req imply P(1).wait)"


def test_leadsto_imply_does_not_touch_imply_inside_quantifier():
    assert inject_fault(MUTEX, "leadsto_imply") is None     # the forall-scoped imply is left alone


def test_missing_conjunct_drops_operand():
    out, _ = inject_fault("E<> (node1.s == 8 && node2.s == 7)", "missing_conjunct")
    assert out == "E<> (node1.s == 8)"


def test_missing_conjunct_requires_conjunction():
    assert inject_fault(DEADLOCK, "missing_conjunct") is None


def test_missing_time_bound_drops_pr_horizon():
    out, _ = inject_fault("Pr[<= 181] (<> node1.s == 8)", "missing_time_bound")
    assert out == "Pr[] (<> node1.s == 8)"


def test_missing_time_bound_requires_pr():
    assert inject_fault(MUTEX, "missing_time_bound") is None


# ----------------------------------------------------------------- guards / determinism

def test_non_equivalence_guard_rejects_noop():
    # No flippable operator, no quantifier -> these faults simply don't apply (None).
    assert inject_fault("x.foo", "operator_flip") is None
    assert inject_fault("x.foo", "quantifier_swap") is None


def test_inject_is_deterministic():
    for ft in INJECTABLE:
        a = inject_fault(MUTEX, ft)
        b = inject_fault(MUTEX, ft)
        assert a == b


def test_every_fault_changes_the_formula():
    for ft in INJECTABLE:
        res = inject_fault(MUTEX, ft)
        if res is not None:
            assert _norm(res[0]) != _norm(MUTEX)


# ----------------------------------------------------------------- regression fixes

def test_bare_eventually_operator_is_atomic():
    assert "<>" in tokenize("Pr[<=60] (<> Kim.Done)")        # not split into '<' '>'


def test_operator_flip_never_produces_double_angle():
    # Pr-only query has no depth-0 logical/relational operator -> flip does not apply (no '>>').
    assert inject_fault("Pr[<=60] (<> Kim.Done)", "operator_flip") is None


def test_operator_flip_targets_depth0_comparison_between_queries():
    out, _ = inject_fault("Pr[<=60] (<> A) >= Pr[<=60] (<> B)", "operator_flip")
    assert ">>" not in out and "<<" not in out and out.count("(") == out.count(")")
    assert " <= " in out or "<=" in out          # the depth-0 >= became <=


def test_messy_formula_skips_body_wrapping():
    messy = "Pr[<=60] (<> Kim.Sydney) under GoSafe"
    assert inject_fault(messy, "path_quantifier_nesting") is None
    assert inject_fault(messy, "negation") is None


def test_inline_comment_is_stripped_before_mutation():
    out, _ = inject_fault("A[] not deadlock // expected pass", "negation")
    assert out == "A[] deadlock"                  # comment dropped, not wrapped


def test_all_generated_faults_are_well_formed():
    # exhaustive guard over the realistic shapes -> never unbalanced / garbled
    for f in (MUTEX, TRAIN, DEADLOCK, PROB,
              "Pr[<=60] (<> Kim.Done) under GoSafe",
              "A[] (x.t <= TLRI) // note"):
        for ft in INJECTABLE:
            res = inject_fault(f, ft)
            if res is None:
                continue
            m = res[0]
            assert m.count("(") == m.count(")") and ">>" not in m and "<<" not in m


# ----------------------------------------------------------------- item-level

def _item(tctl, _id="x__q0"):
    return Item.from_dict({
        "id": _id, "model_name": "fischer", "model_path": "x/f.xml",
        "requirement_nl": "r", "candidate_tctl": tctl, "ground_truth_tctl": tctl,
        "label": "correct", "split": "famous",
    })


def test_faults_for_item_metadata():
    faults = faults_for_item(_item(MUTEX))
    assert len(faults) >= 4
    for f in faults:
        assert f.label == "incorrect"
        assert f.source == "faultgen"
        assert f.ground_truth_tctl == MUTEX            # original kept for RQ-C grading
        assert f.candidate_tctl != MUTEX
        assert f.id.endswith(f.fault_type)
        assert f.mutation


def test_generate_faults_stats_and_unique_ids():
    items = [_item(MUTEX, "a"), _item(DEADLOCK, "b")]
    faults, stats = generate_faults(items)
    assert stats["total_faults"] == len(faults)
    assert len({f.id for f in faults}) == len(faults)   # ids unique
    assert stats["clean_items"] == 2


def test_make_balanced_is_seeded_and_roughly_5050():
    clean = [_item(MUTEX, f"c{i}") for i in range(10)]
    faults, _ = generate_faults(clean)
    bal_a = make_balanced(clean, faults, seed=1)
    bal_b = make_balanced(clean, faults, seed=1)
    assert [i.id for i in bal_a] == [i.id for i in bal_b]   # deterministic
    n_correct = sum(1 for i in bal_a if i.label == "correct")
    n_incorrect = sum(1 for i in bal_a if i.label == "incorrect")
    assert n_correct == 10 and n_incorrect == 10
