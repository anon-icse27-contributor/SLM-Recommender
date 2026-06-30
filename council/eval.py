"""Evaluation: the load-bearing numbers for RQ-A/B/C.

Positive class is ``incorrect`` (missing a real fault is the safety-critical error, so
**recall on incorrect** is the lead metric). Correction quality (RQ-C) is graded offline by
string normalization; disputed cases are exported to CSV for human review -- no verifyta at
runtime.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import re
import sys
from collections import Counter
from pathlib import Path

log = logging.getLogger("council.eval")


def _norm(s: str) -> str:
    return "".join((s or "").split())


def _wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    """Wilson score 95% interval for a binomial proportion. This is DESCRIPTIVE uncertainty on a
    single rate (the small-n honesty the benchmark needs), NOT a significance test between configs."""
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def _norm_ws(s: str) -> str:
    return " ".join((s or "").split())


# ----------------------------------------------------------------- classification

def _counts(records: list[dict]) -> tuple[int, int, int, int]:
    tp = fp = fn = tn = 0
    for r in records:
        truth_inc = r["label"] == "incorrect"
        pred_inc = r["pred"] == "incorrect"
        if truth_inc and pred_inc:
            tp += 1
        elif pred_inc:
            fp += 1
        elif truth_inc:
            fn += 1
        else:
            tn += 1
    return tp, fp, fn, tn


def _prf(records: list[dict]) -> dict:
    tp, fp, fn, tn = _counts(records)
    n = tp + fp + fn + tn
    acc = (tp + tn) / n if n else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    # The eval set is class-imbalanced (far more incorrect than correct), so accuracy and recall
    # alone are gameable by an always-"incorrect" judge. Report the correct-class side
    # (specificity = 1 - false-alarm rate) plus balanced accuracy and MCC, which are robust to skew.
    spec = tn / (tn + fp) if (tn + fp) else 0.0          # recall on the CORRECT class
    prec_c = tn / (tn + fn) if (tn + fn) else 0.0
    f1_c = 2 * prec_c * spec / (prec_c + spec) if (prec_c + spec) else 0.0
    bal_acc = (rec + spec) / 2
    mcc_den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / mcc_den if mcc_den else 0.0
    return {
        "n": n,
        "accuracy": round(acc, 4),
        "accuracy_ci95": _wilson(tp + tn, n),
        "balanced_accuracy": round(bal_acc, 4),
        "mcc": round(mcc, 4),
        "precision_incorrect": round(prec, 4),
        "recall_incorrect": round(rec, 4),       # <- lead metric (safety-critical: missed faults)
        "recall_incorrect_ci95": _wilson(tp, tp + fn),
        "f1_incorrect": round(f1, 4),
        "specificity": round(spec, 4),           # recall on correct = 1 - false-alarm rate
        "specificity_ci95": _wilson(tn, tn + fp),
        "precision_correct": round(prec_c, 4),
        "f1_correct": round(f1_c, 4),
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


def _by_group(records: list[dict], key: str) -> dict:
    out = {}
    for g in sorted({str(r.get(key, "?")) for r in records}):
        out[g] = _prf([r for r in records if str(r.get(key, "?")) == g])
    return out


def _by_fault_type(records: list[dict]) -> dict:
    """Per fault type: detection rate among the items that carry that fault (all incorrect)."""
    out = {}
    faults = [r for r in records if r["label"] == "incorrect"]
    for ft in sorted({r.get("fault_type", "none") for r in faults}):
        sub = [r for r in faults if r.get("fault_type", "none") == ft]
        detected = sum(1 for r in sub if r["pred"] == "incorrect")
        out[ft] = {"n": len(sub),
                   "recall_incorrect": round(detected / len(sub), 4) if sub else 0.0,
                   "recall_incorrect_ci95": _wilson(detected, len(sub))}
    return out


# ----------------------------------------------------------------- calibration

def _calibration(records: list[dict], n_bins: int = 10) -> dict:
    # Exclude verdicts whose confidence was fabricated (defaulted) so the numbers reflect
    # genuinely reported confidence only.
    usable = [r for r in records if not r.get("confidence_defaulted")]
    pairs = [(max(0.0, min(1.0, float(r.get("confidence", 0.0)))),
              1.0 if r["pred"] == r["label"] else 0.0) for r in usable]
    if not pairs:
        return {}
    brier = sum((c - o) ** 2 for c, o in pairs) / len(pairs)
    bins: list[list] = [[] for _ in range(n_bins)]
    for c, o in pairs:
        bins[max(0, min(n_bins - 1, int(c * n_bins)))].append((c, o))
    ece = 0.0
    for b in bins:
        if not b:
            continue
        avg_conf = sum(c for c, _ in b) / len(b)
        acc = sum(o for _, o in b) / len(b)
        ece += len(b) / len(pairs) * abs(avg_conf - acc)
    return {"brier": round(brier, 4), "ece": round(ece, 4), "n": len(pairs),
            "n_excluded_defaulted_confidence": len(records) - len(usable)}


# ----------------------------------------------------------------- RQ-C corrections

def _strip_outer_parens(s: str) -> str:
    """Drop fully-enclosing outer parens ('(a && b)' -> 'a && b') so the flat conjunct sorter is
    not garbled by a wrapping paren. Only strips when the first '(' matches the last ')'."""
    s = s.strip()
    while s.startswith("(") and s.endswith(")"):
        depth, matched = 0, True
        for i, ch in enumerate(s):
            depth += (ch == "(") - (ch == ")")
            if depth == 0 and i != len(s) - 1:
                matched = False
                break
        if not matched:
            break
        s = s[1:-1].strip()
    return s


def _commutative_key(s: str) -> str:
    """Heuristic canonical form: sort operands of and/or and ==/!=. Approximate (ignores deep
    paren scoping) -- it only buckets candidates for review, it does not decide truth."""
    s = _norm_ws(s).replace("&&", " and ").replace("||", " or ")
    s = _norm_ws(s)

    # Implication is not commutative, and mixed and/or has precedence this flat sorter ignores;
    # in those cases do NOT canonicalize (return as-is) so the pair only matches when textually
    # equal -- otherwise it falls to "plausible_different" and a human reviews it.
    if "imply" in s or "-->" in s or "->" in s:
        return _norm(s)
    if " and " in s and " or " in s:
        return _norm(s)

    # A leading path quantifier (incl. an SMC Pr[<=N] horizon) binds the whole formula; hold it
    # aside so it does not get sorted into the conjuncts, then strip a wrapping outer paren so a
    # parenthesised body like 'A[] (a && b)' canonicalises (previously left uncanonicalised).
    prefix = ""
    pr = re.match(r"Pr\s*\[[^\]]*\]\s*", s)
    if pr:
        prefix, s = pr.group(0), s[pr.end():].strip()
    for q in ("A[]", "E[]", "A<>", "E<>"):
        if s == q or s.startswith(q + " "):
            prefix, s = prefix + q + " ", s[len(q):].strip()
            break
    s = _strip_outer_parens(s)

    def sort_cmp(expr: str) -> str:
        for op in ("==", "!="):
            parts = expr.split(op)
            if len(parts) == 2:
                return op.join(sorted(p.strip() for p in parts))
        return expr.strip()

    conjuncts = sorted(c.strip() for c in s.split(" and "))
    rebuilt = []
    for c in conjuncts:
        disjuncts = sorted(sort_cmp(d) for d in c.split(" or "))
        rebuilt.append(" or ".join(disjuncts))
    return _norm(prefix + " and ".join(rebuilt))


def grade_correction(correction: str | None, ground_truth: str) -> str:
    if not isinstance(correction, str) or not correction.strip():
        return "no_correction"
    if _norm(correction) == _norm(ground_truth):
        return "exact"
    if _commutative_key(correction) == _commutative_key(ground_truth):
        return "commutative_equivalent"
    return "plausible_different"


# Better is a higher rank; used to pick the best grade across the recommender alternatives.
_GRADE_RANK = {"exact": 3, "commutative_equivalent": 2, "plausible_different": 1, "no_correction": 0}


def _candidate_corrections(r: dict) -> list[str]:
    """The proposed fixes to grade, best first: the recommender ``alternatives`` list, or the
    legacy single ``correction`` when no alternatives were emitted."""
    alts = [a.get("tctl") for a in (r.get("alternatives") or [])
            if isinstance(a, dict) and a.get("tctl")]
    if not alts and r.get("correction"):
        alts = [r["correction"]]
    return alts


def _best_grade(cands: list[str], ground_truth: str) -> str:
    """Best (highest-ranked) grade over all proposed corrections -- the best-of-K metric."""
    if not cands:
        return "no_correction"
    return max((grade_correction(c, ground_truth) for c in cands), key=lambda g: _GRADE_RANK[g])


def _correction_quality(records: list[dict]) -> dict:
    # Only genuinely-detected faults: a parse-failure/error fallback predicts "incorrect"
    # without a real correction and must not count as a detection here.
    detected = [r for r in records if r["label"] == "incorrect"
                and r["pred"] == "incorrect" and not r.get("is_fallback")]
    n = len(detected)

    # Top-1 = the best (first) proposed correction -> continuity with the single-correction
    # numbers. best_of_k = the best grade across all up-to-3 recommender alternatives.
    grades, best_grades, k_dist = Counter(), Counter(), Counter()
    for r in detected:
        gt = r.get("ground_truth_tctl", "")
        cands = _candidate_corrections(r)
        k_dist[len(cands)] += 1
        grades[grade_correction(cands[0] if cands else None, gt)] += 1
        best_grades[_best_grade(cands, gt)] += 1
    exact_rate = grades.get("exact", 0) / n if n else 0.0
    exact_rate_best_of_k = best_grades.get("exact", 0) / n if n else 0.0

    def _top1_grade(r: dict) -> str:
        cands = _candidate_corrections(r)
        return grade_correction(cands[0] if cands else None, r.get("ground_truth_tctl", ""))

    # per fault-type breakdown (top-1)
    by_fault_type: dict = {}
    for r in detected:
        ft = r.get("fault_type", "none")
        bucket = by_fault_type.setdefault(ft, Counter())
        bucket[_top1_grade(r)] += 1
    by_fault_type = {ft: dict(c) for ft, c in by_fault_type.items()}

    # per confidence-bucket breakdown (top-1)
    _BUCKETS = {"low": (0.0, 0.5), "medium": (0.5, 0.8), "high": (0.8, 1.01)}
    by_conf: dict = {k: Counter() for k in _BUCKETS}
    for r in detected:
        conf = max(0.0, min(1.0, float(r.get("confidence", 0.0))))
        g = _top1_grade(r)
        for bname, (lo, hi) in _BUCKETS.items():
            if lo <= conf < hi:
                by_conf[bname][g] += 1
                by_conf[bname]["n"] += 1
                break
    by_confidence_bucket = {k: dict(v) for k, v in by_conf.items()}

    return {
        "n_detected_faults": n,
        "grades": dict(grades),                          # top-1: the realizable deployment metric
        "exact_rate": round(exact_rate, 4),              # <- headline RQ-C (the user gets the 1st fix)
        "grades_best_of_k": dict(best_grades),           # best over up-to-3 recommender alternatives
        "exact_rate_best_of_k": round(exact_rate_best_of_k, 4),
        # best-of-k is an ORACLE UPPER BOUND: it scores the best of K alternatives AGAINST the hidden
        # ground truth. A deployed user has no ground truth and cannot pick the right one, so this is
        # a ceiling on the recommender, not a deployment number. Report it as such; headline is top-1.
        "best_of_k_is_oracle_upper_bound": True,
        "k_distribution": dict(k_dist),                  # how many alternatives were offered
        "by_fault_type": by_fault_type,
        "by_confidence_bucket": by_confidence_bucket,
    }


def _highlight_localization(records: list[dict]) -> dict:
    """Did the council point at the REAL defect? For faultgen items the mutated token is known
    (token diff candidate vs. ground truth), so we can check automatically whether a
    suspect/supports_incorrect highlight on the candidate overlaps it. Offset-independent: it
    compares tokens, not character spans. Correct-side highlights and non-injected faults have
    no ground truth here and stay qualitative."""
    faults = [r for r in records if r["label"] == "incorrect" and r["pred"] == "incorrect"
              and not r.get("is_fallback") and r.get("fault_type", "none") not in ("none", "")]
    n_localizable = n_hit = n_skipped = 0
    by_ft: dict = {}
    for r in faults:
        mutated = _mutated_tokens(r.get("candidate_tctl", ""), r.get("ground_truth_tctl", ""))
        if not mutated:                       # deletion faults (e.g. removed 'not') have no
            n_skipped += 1                    # candidate-side token to point at -> not localizable
            continue
        n_localizable += 1
        suspect = [h.get("quote", "") for h in (r.get("highlights") or [])
                   if h.get("source") == "candidate_tctl"
                   and h.get("polarity") in ("suspect", "supports_incorrect")]
        hit = any(t in mutated for q in suspect for t in _tctl_tokens(q))
        ft = r.get("fault_type", "none")
        b = by_ft.setdefault(ft, {"n": 0, "n_hit": 0})
        b["n"] += 1
        if hit:
            n_hit += 1
            b["n_hit"] += 1
    return {
        "n_localizable": n_localizable,
        "n_hit": n_hit,
        "n_skipped_unlocalizable": n_skipped,   # deletion faults: no candidate token to localize
        "fault_localization_rate": round(n_hit / n_localizable, 4) if n_localizable else 0.0,
        "by_fault_type": {ft: {"n": b["n"], "n_hit": b["n_hit"],
                               "rate": round(b["n_hit"] / b["n"], 4) if b["n"] else 0.0}
                          for ft, b in by_ft.items()},
    }


def _tctl_tokens(s: str) -> list[str]:
    from .faultgen import tokenize          # reuse the TCTL-aware tokenizer (no new tokenizer)
    return [t for t in tokenize(s or "") if t.strip()]


# Structural delimiters are never the unique defect a highlight should point at; faultgen's
# wrapping mutations (path_quantifier_nesting, negation-insertion) add parentheses around the
# whole body, so counting them as "mutated" would credit any paren-containing span as a hit.
_STRUCTURAL_TOKENS = {"(", ")", "[", "]", "{", "}", ",", "."}


def _mutated_tokens(candidate: str, ground_truth: str) -> set:
    """The candidate tokens that were changed or inserted relative to the ground truth -- i.e.
    the actual defect site. Uses an edit-script diff (not prefix/suffix stripping) so that
    INSERTION faults (a quantifier nested in ``q (q2 body)``, an inserted ``not (body)``) yield
    just the added construct, not the whole untouched body. Structural delimiters are excluded."""
    from difflib import SequenceMatcher
    ct, gt = _tctl_tokens(candidate), _tctl_tokens(ground_truth)
    mutated: set = set()
    for tag, _i1, _i2, j1, j2 in SequenceMatcher(None, gt, ct, autojunk=False).get_opcodes():
        if tag in ("replace", "insert"):       # candidate-side tokens that are new/changed
            mutated.update(t for t in ct[j1:j2] if t not in _STRUCTURAL_TOKENS)
    return mutated


def _robustness(records: list[dict]) -> dict:
    """Surface how much of the result is real vs. conservative fallback, so the lead metric
    (recall on incorrect) stays interpretable -- a model that is merely bad at emitting JSON
    must not look good at catching faults."""
    n = len(records)
    n_fallback = sum(1 for r in records if r.get("is_fallback"))
    n_defaulted = sum(1 for r in records if r.get("confidence_defaulted"))
    non_fallback = [r for r in records if not r.get("is_fallback")]
    return {
        "n": n,
        "n_fallback": n_fallback,
        "fallback_rate": round(n_fallback / n, 4) if n else 0.0,
        "n_confidence_defaulted": n_defaulted,
        # recall on incorrect with fallback-predicted verdicts removed (no free credit)
        "recall_incorrect_excl_fallback": _prf(non_fallback)["recall_incorrect"],
    }


def _degeneracy(records: list[dict]) -> dict:
    """Catch a model that recites ONE memorized output instead of judging (the finetuned-collapse
    failure mode: every item -> verdict 'correct', confidence 1.0, identical rationale). Flagged
    when one verdict covers > 97% of items, OR there is a single distinct rationale, OR confidence
    has a single distinct value. Cheap insurance surfaced on every run (fix-plan T6)."""
    n = len(records)
    if not n:
        return {"n": 0, "top_verdict": None, "top_verdict_share": 0.0,
                "distinct_rationales": 0, "distinct_confidence": 0, "is_degenerate": False}
    vc = Counter(r["pred"] for r in records)
    top_verdict, top_n = vc.most_common(1)[0]
    top_share = top_n / n
    distinct_rationales = len({_norm_ws(r.get("rationale", "")) for r in records})
    distinct_conf = len({round(float(r.get("confidence", 0.0)), 4) for r in records})
    is_degenerate = top_share > 0.97 or distinct_rationales <= 1 or distinct_conf <= 1
    return {
        "n": n,
        "top_verdict": top_verdict,
        "top_verdict_share": round(top_share, 4),
        "distinct_rationales": distinct_rationales,
        "distinct_confidence": distinct_conf,
        "is_degenerate": is_degenerate,
    }


def _cost(records: list[dict]) -> dict:
    """Per-item wall-clock cost, sourced from the run artifact (run.py logs ``elapsed_s`` per
    item). The median is the headline s/item; reported so the cost-accuracy trade-off and the
    cascade's blended cost rebuild from the recorded inputs rather than an external stopwatch."""
    times = sorted(float(r["elapsed_s"]) for r in records if r.get("elapsed_s") is not None)
    n = len(times)
    if not n:
        return {}
    median = times[n // 2] if n % 2 else (times[n // 2 - 1] + times[n // 2]) / 2
    return {"n_timed": n, "median_s_per_item": round(median, 2),
            "mean_s_per_item": round(sum(times) / n, 2), "total_s": round(sum(times), 1)}


def _cascade_summary(records: list[dict]) -> dict:
    """For the hybrid cascade only: how often the cheap single judge escalated to the council.
    Empty for non-cascade configs. The escalation fraction is the knob that sets the blended
    cost -- avg model calls per item is 1 (single, always) plus the council's calls on the
    escalated share."""
    casc = [r["cascade"] for r in records if r.get("cascade")]
    if not casc:
        return {}
    n = len(records)
    n_esc = sum(1 for c in casc if c.get("escalated"))
    return {
        "n": n,
        "n_escalated": n_esc,
        "escalation_fraction": round(n_esc / n, 4) if n else 0.0,
        "escalate_below": casc[0].get("escalate_below"),
        "escalate_to": next((c.get("escalate_to") for c in casc if c.get("escalate_to")), None),
    }


def _recommendation_coverage(records: list[dict]) -> dict:
    """The 'all-recommender' feature: a verdict ALWAYS carries a recommendation -- 3 corrected
    queries when 'incorrect', 1 alternative valid reading when 'correct'. This reports how often
    that actually happens (NL is rarely perfectly formalizable, so even a correct query gets one
    'you could also read it this way' suggestion)."""
    corr_pred = [r for r in records if r["pred"] == "correct"]
    inc_det = [r for r in records if r["pred"] == "incorrect" and not r.get("is_fallback")]
    n_corr_alt = sum(1 for r in corr_pred if (r.get("alternatives") or []))
    n_alts_inc = [len(r.get("alternatives") or []) for r in inc_det]
    return {
        "n_correct_pred": len(corr_pred),
        "correct_with_reading": n_corr_alt,
        "reading_coverage": round(n_corr_alt / len(corr_pred), 4) if corr_pred else 0.0,
        "avg_alternatives_when_incorrect": round(sum(n_alts_inc) / len(n_alts_inc), 2) if n_alts_inc else 0.0,
    }


def review_rows(records: list[dict]) -> list[dict]:
    """Detected faults whose correction is not an exact match -> for human review."""
    rows = []
    for r in records:
        if r["label"] == "incorrect" and r["pred"] == "incorrect":
            grade = grade_correction(r.get("correction"), r.get("ground_truth_tctl", ""))
            if grade in ("commutative_equivalent", "plausible_different"):
                rows.append({
                    "id": r.get("id", ""),
                    "fault_type": r.get("fault_type", ""),
                    "grade": grade,
                    "ground_truth_tctl": r.get("ground_truth_tctl", ""),
                    "correction": r.get("correction") or "",
                })
    return rows


# ----------------------------------------------------------------- top level

def compute_metrics(records: list[dict]) -> dict:
    return {
        "overall": _prf(records),
        "robustness": _robustness(records),
        "calibration": _calibration(records),
        "by_fault_type": _by_fault_type(records),
        "by_split": _by_group(records, "split"),
        "by_model": _by_group(records, "model_name"),
        "correction_quality": _correction_quality(records),
        "highlight_localization": _highlight_localization(records),
        "recommendation_coverage": _recommendation_coverage(records),
        "cost": _cost(records),
        "cascade": _cascade_summary(records),
        "degeneracy": _degeneracy(records),
    }


_LABELS = ("correct", "incorrect")


def records_from_results(results_obj: dict) -> list[dict]:
    """Adapt a result file into eval records. Malformed rows (bad label/verdict) are skipped
    and counted under the special id ``__malformed__`` so they are visible, not fabricated."""
    recs, malformed = [], 0
    for r in results_obj.get("results", []):
        v = r.get("verdict", {}) or {}
        label, pred = r.get("label"), v.get("verdict")
        if label not in _LABELS or pred not in _LABELS:
            malformed += 1
            continue
        raw = v.get("raw", {}) or {}
        rationale = str(v.get("rationale", ""))
        # Structural fallback detection: the conservative fallback sets raw["_fallback"] and a
        # "fallback:<reason>" rationale (base.BaseStrategy.fallback). Do NOT match a bare "error"
        # substring -- a genuine model rationale may legitimately begin "error state ...".
        is_fallback = bool(raw.get("_fallback")) or rationale.startswith("fallback:")
        try:
            conf = max(0.0, min(1.0, float(v.get("confidence", 0.0))))
        except (TypeError, ValueError):
            conf = 0.0
        recs.append({
            "id": r.get("id", ""),
            "label": label,
            "pred": pred,
            "confidence": conf,
            "rationale": rationale,
            "fault_type": r.get("fault_type", "none"),
            "model_name": r.get("model_name", "?"),
            "split": r.get("split", "main"),
            "correction": v.get("correction"),
            "alternatives": v.get("alternatives") or [],
            "highlights": v.get("highlights") or [],
            "candidate_tctl": r.get("candidate_tctl", ""),
            "ground_truth_tctl": r.get("ground_truth_tctl", ""),
            "is_fallback": is_fallback,
            "confidence_defaulted": bool(raw.get("_confidence_defaulted")),
            "elapsed_s": r.get("elapsed_s"),
            "cascade": raw.get("_cascade"),
        })
    if malformed:
        log.warning("skipped %d malformed result row(s) (bad label/verdict)", malformed)
    return recs


def _write_csv(rows: list[dict], path: str) -> None:
    fields = ["id", "fault_type", "grade", "ground_truth_tctl", "correction"]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Compute RQ-A/B/C metrics from result file(s).")
    ap.add_argument("results", nargs="+", help="one or more results/<config>.json files")
    ap.add_argument("--out", default="results/metrics.json")
    ap.add_argument("--export-review", default=None, help="CSV of disputed corrections")
    args = ap.parse_args(argv)

    all_metrics, review = {}, []
    for path in args.results:
        obj = json.loads(Path(path).read_text(encoding="utf-8"))
        # Skip metrics sidecars: a real run-result file has a top-level "results" key. Files
        # lacking it (e.g. a *.metrics.json sidecar accidentally matched by the input glob)
        # would aggregate to n=0 junk keyed by their filename stem -- drop them defensively.
        if "results" not in obj:
            print(f"  skipping {path}: no top-level 'results' key (not a run-result file)",
                  file=sys.stderr)
            continue
        recs = records_from_results(obj)
        strategy = obj.get("strategy") or Path(path).stem
        all_metrics[strategy] = compute_metrics(recs)
        review.extend(review_rows(recs))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(all_metrics, indent=2, ensure_ascii=False),
                              encoding="utf-8")
    print(f"Wrote metrics -> {args.out}")
    for strat, m in all_metrics.items():
        o = m["overall"]
        print(f"  [{strat}] acc={o['accuracy']} recall_incorrect={o['recall_incorrect']} "
              f"f1={o['f1_incorrect']} (n={o['n']})")

    if args.export_review:
        _write_csv(review, args.export_review)
        print(f"Wrote {len(review)} review rows -> {args.export_review}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
