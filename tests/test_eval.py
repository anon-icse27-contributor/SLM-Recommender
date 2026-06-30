import pytest

from council.eval import (
    compute_metrics,
    grade_correction,
    records_from_results,
    review_rows,
)


def rec(label, pred, conf=0.5, ft="none", split="main", model="m", corr=None, gt="",
        is_fallback=False, confidence_defaulted=False, alternatives=None, highlights=None,
        candidate="", rationale=""):
    return {"id": f"{label}-{pred}-{ft}", "label": label, "pred": pred, "confidence": conf,
            "rationale": rationale,
            "fault_type": ft, "split": split, "model_name": model,
            "correction": corr, "ground_truth_tctl": gt,
            "is_fallback": is_fallback, "confidence_defaulted": confidence_defaulted,
            "alternatives": alternatives or [], "highlights": highlights or [],
            "candidate_tctl": candidate}


def test_prf_and_recall_is_lead_metric():
    records = [
        rec("incorrect", "incorrect"),   # tp
        rec("incorrect", "incorrect"),   # tp
        rec("incorrect", "correct"),     # fn  (missed fault)
        rec("correct", "incorrect"),     # fp
        rec("correct", "correct"),       # tn
    ]
    o = compute_metrics(records)["overall"]
    assert o["confusion"] == {"tp": 2, "fp": 1, "fn": 1, "tn": 1}
    assert o["recall_incorrect"] == 0.6667        # rounded to 4 dp
    assert o["precision_incorrect"] == 0.6667
    assert o["accuracy"] == 0.6


def test_by_fault_type_is_detection_rate():
    records = [
        rec("incorrect", "incorrect", ft="operator_flip"),
        rec("incorrect", "correct", ft="operator_flip"),
        rec("incorrect", "incorrect", ft="negation"),
    ]
    bft = compute_metrics(records)["by_fault_type"]
    assert bft["operator_flip"]["n"] == 2 and bft["operator_flip"]["recall_incorrect"] == 0.5
    assert len(bft["operator_flip"]["recall_incorrect_ci95"]) == 2   # Wilson CI present
    assert bft["negation"]["recall_incorrect"] == 1.0


def test_imbalance_robust_metrics_present_and_correct():
    # 3 incorrect (all caught) + 1 correct (false-alarmed): accuracy looks ok but specificity=0.
    records = [
        rec("incorrect", "incorrect"), rec("incorrect", "incorrect"),
        rec("incorrect", "incorrect"), rec("correct", "incorrect"),
    ]
    o = compute_metrics(records)["overall"]
    assert o["recall_incorrect"] == 1.0
    assert o["specificity"] == 0.0                      # the false alarm is now visible
    assert o["balanced_accuracy"] == 0.5               # (1.0 + 0.0)/2 -- not the 0.75 accuracy
    assert o["mcc"] == 0.0                              # no better than chance on the skew
    assert len(o["recall_incorrect_ci95"]) == 2 and len(o["specificity_ci95"]) == 2


def test_best_of_k_labeled_oracle_upper_bound():
    cq = compute_metrics([rec("incorrect", "incorrect", gt="A[] x",
                              alternatives=[{"tctl": "A[] x"}])])["correction_quality"]
    assert cq["best_of_k_is_oracle_upper_bound"] is True


def test_structural_fallback_does_not_match_error_rationale():
    # a genuine rationale beginning "error state ..." must NOT be misread as a fallback
    obj = {"strategy": "s", "results": [
        {"id": "a", "label": "incorrect", "fault_type": "negation", "model_name": "m",
         "ground_truth_tctl": "A[] x",
         "verdict": {"verdict": "incorrect", "confidence": 0.7, "rationale": "error state is wrong"}},
    ]}
    assert records_from_results(obj)[0]["is_fallback"] is False


def test_localization_counts_skipped_deletion_faults():
    # negation-removal leaves no candidate-side token to point at -> unlocalizable, surfaced
    records = [rec("incorrect", "incorrect", ft="negation", candidate="A[] deadlock",
                   gt="A[] not deadlock",
                   highlights=[{"source": "candidate_tctl", "quote": "deadlock", "polarity": "suspect"}])]
    loc = compute_metrics(records)["highlight_localization"]
    assert loc["n_localizable"] == 0 and loc["n_skipped_unlocalizable"] == 1


def test_commutative_key_strips_outer_parens():
    # a parenthesised conjunction body now canonicalises (previously left uncredited)
    assert grade_correction("A[] (P(j).cs && P(i).cs)", "A[] (P(i).cs && P(j).cs)") \
        == "commutative_equivalent"


def test_recommendation_coverage():
    # all-recommender: correct verdicts should carry an alternative reading; incorrect -> 3
    records = [
        rec("correct", "correct", alternatives=[{"tctl": "A[] y"}]),   # correct WITH a reading
        rec("correct", "correct", alternatives=[]),                    # correct, no reading
        rec("incorrect", "incorrect", alternatives=[{"tctl": "a"}, {"tctl": "b"}, {"tctl": "c"}]),
    ]
    rc = compute_metrics(records)["recommendation_coverage"]
    assert rc["n_correct_pred"] == 2 and rc["correct_with_reading"] == 1
    assert rc["reading_coverage"] == 0.5
    assert rc["avg_alternatives_when_incorrect"] == 3.0


def test_by_split_and_model():
    records = [rec("incorrect", "incorrect", split="famous", model="fischer"),
               rec("correct", "incorrect", split="obscure", model="pacemaker")]
    m = compute_metrics(records)
    assert "famous" in m["by_split"] and "obscure" in m["by_split"]
    assert "fischer" in m["by_model"]


def test_calibration_perfect_low_brier():
    # confident & right, or unconfident & wrong -> well calibrated
    records = [rec("incorrect", "incorrect", conf=1.0), rec("correct", "correct", conf=1.0)]
    cal = compute_metrics(records)["calibration"]
    assert cal["brier"] == 0.0 and cal["ece"] == 0.0


def test_calibration_overconfident_high_brier():
    records = [rec("incorrect", "correct", conf=1.0), rec("correct", "incorrect", conf=1.0)]
    cal = compute_metrics(records)["calibration"]
    assert cal["brier"] == 1.0


def test_grade_correction_buckets():
    assert grade_correction("A[] not deadlock", "A[] not deadlock") == "exact"
    assert grade_correction("A[]  not   deadlock", "A[] not deadlock") == "exact"  # ws-insensitive
    assert grade_correction(None, "A[] x") == "no_correction"
    assert grade_correction("E<> totally.different", "A[] x.y") == "plausible_different"


def test_grade_correction_commutative():
    gt = "A[] P(i).cs && P(j).cs"
    proposal = "A[] P(j).cs && P(i).cs"
    assert grade_correction(proposal, gt) == "commutative_equivalent"


def test_grade_correction_does_not_commute_across_imply():
    # implication is not commutative -> must NOT be graded equivalent
    assert grade_correction("A[] b imply a", "A[] a imply b") == "plausible_different"


def test_robustness_surfaces_fallback_and_excludes_from_recall():
    records = [
        rec("incorrect", "incorrect"),                       # real detection
        rec("incorrect", "incorrect", is_fallback=True),     # fallback (free credit)
        rec("incorrect", "correct"),                         # miss
    ]
    m = compute_metrics(records)
    assert m["overall"]["recall_incorrect"] == 0.6667        # 2/3 incl. fallback
    rob = m["robustness"]
    assert rob["n_fallback"] == 1 and rob["fallback_rate"] == round(1 / 3, 4)
    assert rob["recall_incorrect_excl_fallback"] == 0.5      # 1/2 without the free credit


def test_calibration_excludes_defaulted_confidence():
    records = [rec("correct", "correct", conf=0.5, confidence_defaulted=True),
               rec("incorrect", "incorrect", conf=1.0)]
    cal = compute_metrics(records)["calibration"]
    assert cal["n"] == 1 and cal["n_excluded_defaulted_confidence"] == 1


def test_correction_quality_excludes_fallback_detections():
    records = [
        rec("incorrect", "incorrect", corr="A[] x", gt="A[] x"),                  # real
        rec("incorrect", "incorrect", corr=None, gt="A[] x", is_fallback=True),   # fallback
    ]
    cq = compute_metrics(records)["correction_quality"]
    assert cq["n_detected_faults"] == 1


def test_correction_quality_only_counts_detected_faults():
    records = [
        rec("incorrect", "incorrect", corr="A[] x", gt="A[] x"),       # detected, exact
        rec("incorrect", "incorrect", corr="A[] y", gt="A[] x"),       # detected, plausible
        rec("incorrect", "correct", corr=None, gt="A[] x"),            # missed -> not counted
        rec("correct", "correct"),                                     # not a fault
    ]
    cq = compute_metrics(records)["correction_quality"]
    assert cq["n_detected_faults"] == 2
    assert cq["grades"]["exact"] == 1
    assert cq["grades"]["plausible_different"] == 1


def test_review_rows_excludes_exact():
    records = [
        rec("incorrect", "incorrect", corr="A[] x", gt="A[] x"),       # exact -> excluded
        rec("incorrect", "incorrect", corr="A[] wrong", gt="A[] x"),   # included
    ]
    rows = review_rows(records)
    assert len(rows) == 1 and rows[0]["correction"] == "A[] wrong"


def test_records_from_results_adapter():
    obj = {"strategy": "single", "results": [
        {"id": "a", "label": "incorrect", "fault_type": "negation", "model_name": "fischer",
         "split": "famous", "ground_truth_tctl": "A[] x",
         "verdict": {"verdict": "incorrect", "confidence": 0.7, "correction": "A[] y"}},
    ]}
    recs = records_from_results(obj)
    assert recs[0]["pred"] == "incorrect" and recs[0]["confidence"] == 0.7
    assert recs[0]["correction"] == "A[] y"


# ----------------------------------------------------------- recommender (best-of-K) + localization

def test_correction_quality_best_of_k_beats_top1():
    # top-1 alternative is only plausible, but a later alternative is an exact match.
    records = [rec("incorrect", "incorrect", gt="A[] x",
                   alternatives=[{"tctl": "A[] y"}, {"tctl": "A[] x"}])]
    cq = compute_metrics(records)["correction_quality"]
    assert cq["grades"]["plausible_different"] == 1          # top-1 only
    assert cq["grades_best_of_k"]["exact"] == 1              # best over all alternatives
    assert cq["exact_rate"] == 0.0
    assert cq["exact_rate_best_of_k"] == 1.0
    assert cq["k_distribution"] == {2: 1}


def test_correction_quality_best_of_k_falls_back_to_legacy_correction():
    records = [rec("incorrect", "incorrect", corr="A[] x", gt="A[] x")]  # no alternatives list
    cq = compute_metrics(records)["correction_quality"]
    assert cq["grades_best_of_k"]["exact"] == 1
    assert cq["k_distribution"] == {1: 1}


def test_highlight_localization_hits_mutated_token():
    records = [rec("incorrect", "incorrect", ft="quantifier_swap",
                   candidate="E<> P", gt="A[] P",
                   highlights=[{"source": "candidate_tctl", "quote": "E<>", "polarity": "suspect"}])]
    loc = compute_metrics(records)["highlight_localization"]
    assert loc["n_localizable"] == 1 and loc["n_hit"] == 1
    assert loc["fault_localization_rate"] == 1.0
    assert loc["by_fault_type"]["quantifier_swap"]["rate"] == 1.0


def test_highlight_localization_misses_wrong_span():
    records = [rec("incorrect", "incorrect", ft="quantifier_swap",
                   candidate="E<> P", gt="A[] P",
                   highlights=[{"source": "candidate_tctl", "quote": "P", "polarity": "suspect"}])]
    loc = compute_metrics(records)["highlight_localization"]
    assert loc["n_hit"] == 0 and loc["fault_localization_rate"] == 0.0


def test_highlight_localization_ignores_clean_and_fallback():
    records = [
        rec("correct", "correct", candidate="A[] P", gt="A[] P"),                 # clean
        rec("incorrect", "incorrect", ft="negation", candidate="A[] P", gt="A[] not P",
            is_fallback=True),                                                     # fallback
    ]
    loc = compute_metrics(records)["highlight_localization"]
    assert loc["n_localizable"] == 0


def test_grade_correction_tolerates_non_string():
    # a stray non-string correction (e.g. from an off-spec/old result file) must not crash eval.
    assert grade_correction(["A[] x"], "A[] x") == "no_correction"
    assert grade_correction({"a": 1}, "A[] x") == "no_correction"


def test_highlight_localization_pqn_innocent_body_misses():
    # path_quantifier_nesting INSERTS an inner quantifier; a highlight on the untouched body
    # must NOT score a hit (the inserted A[] is the defect, not the body).
    records = [rec("incorrect", "incorrect", ft="path_quantifier_nesting",
                   candidate="E<> (A[] forall (i) P(i).cs)", gt="E<> forall (i) P(i).cs",
                   highlights=[{"source": "candidate_tctl", "quote": "P(i).cs", "polarity": "suspect"}])]
    loc = compute_metrics(records)["highlight_localization"]
    assert loc["n_localizable"] == 1 and loc["n_hit"] == 0


def test_highlight_localization_pqn_hits_inserted_quantifier():
    records = [rec("incorrect", "incorrect", ft="path_quantifier_nesting",
                   candidate="E<> (A[] forall (i) P(i).cs)", gt="E<> forall (i) P(i).cs",
                   highlights=[{"source": "candidate_tctl", "quote": "A[]", "polarity": "suspect"}])]
    loc = compute_metrics(records)["highlight_localization"]
    assert loc["n_hit"] == 1


def test_highlight_localization_negation_insertion_innocent_body_misses():
    records = [rec("incorrect", "incorrect", ft="negation",
                   candidate="A[] not (p.cs && q.cs)", gt="A[] p.cs && q.cs",
                   highlights=[{"source": "candidate_tctl", "quote": "q.cs", "polarity": "suspect"}])]
    loc = compute_metrics(records)["highlight_localization"]
    assert loc["n_hit"] == 0


# ----------------------------------------------------------- degeneracy guard (T6)

def test_degeneracy_flags_memorized_collapse():
    # Reproduces the finetuned-collapse signature: every item -> 'correct', conf 1.0, one rationale.
    records = [rec("correct" if i % 3 else "incorrect", "correct", conf=1.0,
                   rationale="no defect is present") for i in range(40)]
    deg = compute_metrics(records)["degeneracy"]
    assert deg["is_degenerate"] is True
    assert deg["top_verdict"] == "correct"
    assert deg["top_verdict_share"] == 1.0
    assert deg["distinct_rationales"] == 1
    assert deg["distinct_confidence"] == 1


def test_degeneracy_not_flagged_on_healthy_run():
    records = [
        rec("incorrect", "incorrect", conf=0.82, rationale="operator is flipped"),
        rec("correct", "correct", conf=0.88, rationale="faithful formalization"),
        rec("incorrect", "incorrect", conf=0.72, rationale="bound is off"),
        rec("correct", "incorrect", conf=0.61, rationale="missing negation"),
    ]
    deg = compute_metrics(records)["degeneracy"]
    assert deg["is_degenerate"] is False
    assert deg["distinct_rationales"] == 4
    assert deg["distinct_confidence"] == 4
    assert deg["top_verdict_share"] == 0.75   # 3/4 preds 'incorrect' -- still under the 0.97 gate


def test_degeneracy_single_confidence_value_flags():
    # Verdicts and rationales vary, but a single hardcoded confidence is itself degenerate (E3).
    records = [
        rec("incorrect", "incorrect", conf=1.0, rationale="a"),
        rec("correct", "correct", conf=1.0, rationale="b"),
        rec("incorrect", "correct", conf=1.0, rationale="c"),
    ]
    deg = compute_metrics(records)["degeneracy"]
    assert deg["is_degenerate"] is True
    assert deg["distinct_confidence"] == 1


def test_records_from_results_extracts_alternatives_and_highlights():
    obj = {"strategy": "single", "results": [
        {"id": "a", "label": "incorrect", "fault_type": "negation", "model_name": "m",
         "split": "main", "candidate_tctl": "E<> x", "ground_truth_tctl": "A[] x",
         "verdict": {"verdict": "incorrect", "confidence": 0.7,
                     "alternatives": [{"tctl": "A[] x", "reason": "r"}],
                     "highlights": [{"source": "candidate_tctl", "quote": "E<>",
                                     "polarity": "suspect", "reason": "r"}]}},
    ]}
    recs = records_from_results(obj)
    assert recs[0]["candidate_tctl"] == "E<> x"
    assert recs[0]["alternatives"][0]["tctl"] == "A[] x"
    assert recs[0]["highlights"][0]["quote"] == "E<>"
