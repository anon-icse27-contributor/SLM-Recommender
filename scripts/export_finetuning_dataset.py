#!/usr/bin/env python3
"""Export council items to ChatML JSONL for QLoRA / unsloth fine-tuning of the *judge* model.

The fine-tuned model is a drop-in for the ``finetuned`` (single-agent) config: it must read the
NL requirement + (truncated) model XML + candidate TCTL and emit the Verdict JSON. So the
training prompt is built from the EXACT same constants used at inference
(``council.prompts.SYSTEM_ROLE / ANALYSIS_STEPS / VERDICT_SCHEMA``).

Scientific guarantees enforced here:
  * LEAKAGE GUARD (hard): asserts no training requirement_nl / ground_truth_tctl occurs in the
    held-out evaluation set (``--eval-guard``). train ∩ test = ∅.
  * GROUPED SPLIT: train/val split is over *base items* (id before the ``__<fault>`` suffix), so
    a correct pair and all faults derived from it land in the SAME split — no within-item leak.
  * CLASS BALANCING: the incorrect class is down-sampled (seeded, stratified by fault_type) to
    at most ``--balance-ratio`` × the correct count, so the judge is not biased toward
    "incorrect" (the documented council failure mode).
  * MODEL XML: resolved via the canonical ``council.data.read_model_xml`` (fixes the old
    path-flattening bug where 100% of examples got the placeholder) and truncated to
    ``--max-xml-bytes`` so train ≈ inference without blowing the QLoRA token budget.

Usage:
    python3 scripts/export_finetuning_dataset.py \
        --input data/finetuning/pairs_all.jsonl \
        --models-dir data/finetuning/models \
        --eval-guard data/items/thesis_all.jsonl \
        --max-xml-bytes 6000 --balance-ratio 1.5 \
        --output data/finetuning/train.jsonl --val-split 0.1 --seed 42
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import random
import re
import sys
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from council.data import Item, read_model_xml  # noqa: E402
from council.faultgen import tokenize  # noqa: E402
from council.prompts import ANALYSIS_STEPS, SYSTEM_ROLE, VERDICT_SCHEMA  # noqa: E402
from council.strategies.base import parse_verdict  # noqa: E402

_WS = re.compile(r"\s+")
XML_PLACEHOLDER = "(model XML not available for this item)"

# When True, the assistant target is a short grounded analysis followed by the JSON (the JSON
# stays the LAST thing, as the inference parser keeps the last JSON object). Training on bare
# JSON suppressed the model's reasoning and collapsed recall on subtle faults; a reason-then-
# verdict target restores the checking behaviour. Set False with --no-reasoning.
REASONING = True

# ---------------------------------------------------------------------------
# Diverse, input-grounded, LEAK-FREE target construction (fixes E1+E2).
#
# Earlier versions used ~7 fixed reasoning strings and interpolated the injected ``mutation``
# (e.g. "bound_change: 1500 -> 1501") into the target -- so the model learned to PARAPHRASE A
# FAULT IT WAS TOLD ABOUT, not to FIND one; at inference there is no mutation hint, so it fell
# back to the single dominant "correct" string (recall 0.00). Here every target instead:
#   * quotes the ACTUAL candidate token that differs (located by token diff, not by the label),
#   * is phrased by a per-item, hash-selected variant so no single string dominates a class,
#   * NEVER names the fault_type / mutation / ground-truth query in its PROSE (the corrected
#     query appears only in the structured ``alternatives`` field, never in the justification).
# A hard leak guard (``_assert_target_clean``) aborts the export if any target prose leaks the
# fault identity, and ``_self_check`` round-trips every target through the real inference parser.
# ---------------------------------------------------------------------------

_STRUCTURAL = {"(", ")", "[", "]", "{", "}", ",", "."}
_PATHQ_RE = re.compile(r"A\[\]|E<>|A<>|E\[\]")


def _ws(s: str) -> str:
    return _WS.sub(" ", (s or "").strip())


def _idx(item_id: str, salt: str, n: int) -> int:
    """Deterministic, run-stable index into a phrasing bank (no RNG state, no Math.random)."""
    if n <= 0:
        return 0
    digest = hashlib.sha256(f"{item_id}|{salt}".encode("utf-8")).hexdigest()
    return int(digest, 16) % n


def _pick(bank: list[str], item_id: str, salt: str) -> str:
    return bank[_idx(item_id, salt, len(bank))]


def _suspect_tokens(candidate: str, ground_truth: str) -> list[str]:
    """Candidate-side tokens that are new/changed vs. the ground truth -- i.e. the defect site,
    located the SAME way eval does (token edit-script). Excludes structural delimiters. Empty for
    a pure deletion fault (e.g. a removed 'not'), where there is no wrong token to point at."""
    ct = [t for t in tokenize(candidate) if t.strip()]
    gt = [t for t in tokenize(ground_truth) if t.strip()]
    out: list[str] = []
    for tag, _i1, _i2, j1, j2 in SequenceMatcher(None, gt, ct, autojunk=False).get_opcodes():
        if tag in ("replace", "insert"):
            out.extend(t for t in ct[j1:j2] if t not in _STRUCTURAL)
    return out


def _salient_span(candidate: str) -> str:
    """A short verbatim span of the candidate to point a supports_correct highlight at: the
    leading path quantifier if present, else the first token."""
    m = _PATHQ_RE.search(candidate or "")
    if m:
        return m.group(0)
    toks = [t for t in tokenize(candidate or "") if t.strip()]
    return toks[0] if toks else (candidate or "").strip()[:24]


def _req_snippet(req: str, n: int = 48) -> str:
    """A verbatim prefix of the requirement (trimmed at a word boundary) -- grounds the reasoning
    in this item's actual wording and adds per-item entropy so no skeleton dominates."""
    s = _ws(req)
    if len(s) <= n:
        return s
    cut = s[:n]
    return cut[:cut.rfind(" ")] if " " in cut else cut


# Fault subtlety -> confidence base (T3): an off-by-one bound is genuinely subtle; an illegal
# nesting is blatant. A small per-item jitter spreads the values so confidence is never a single
# memorized constant (the old `1.0` for everything).
_FAULT_CONF = {
    "bound_change": 0.72, "operator_flip": 0.82, "negation": 0.80,
    "scope_quantifier_swap": 0.82, "quantifier_swap": 0.86, "path_quantifier_nesting": 0.93,
}


def _confidence(item: dict[str, Any]) -> float:
    base = 0.85 if item.get("label") == "correct" else _FAULT_CONF.get(item.get("fault_type", ""), 0.80)
    jitter = (_idx(item["id"], "conf", 11) - 5) / 100.0   # -0.05 .. +0.05, deterministic
    return round(min(0.99, max(0.55, base + jitter)), 2)


# --- phrasing banks (leak-free: NO fault_type token, NO mutation arrow, NO ground-truth) -----
_OPENINGS = [
    "Working through the requirement and the candidate token by token,",
    "Reading the candidate against the natural-language requirement,",
    "Comparing the candidate query with what the requirement states,",
    "Checking the candidate against the requirement and the model,",
    "Mapping the requirement onto the candidate query,",
]

_CORE = {
    "operator_flip": [
        "the connective `{tok}` combines the conditions the opposite way from what the requirement asks, so the asserted property is inverted.",
        "the operator `{tok}` expresses the reverse relation to the one the requirement describes, so the candidate means the opposite of the requirement.",
        "`{tok}` flips the logical relationship the requirement states between its conditions, so the candidate does not hold as required.",
        "the candidate uses `{tok}` where the requirement's wording calls for the opposite relation.",
    ],
    "bound_change": [
        "the bound `{tok}` does not match the threshold the requirement specifies, so the constraint is off.",
        "the candidate's `{tok}` is not the limit the requirement states, leaving the timing constraint wrong.",
        "comparing the numeric limit, the candidate carries `{tok}`, which is shifted from the value the requirement asks for.",
        "the comparison at `{tok}` does not capture the boundary the requirement intends.",
    ],
    "quantifier_swap": [
        "the leading `{tok}` encodes the wrong temporal modality for what the requirement describes, turning the intended guarantee into a different one.",
        "the candidate opens with `{tok}`, but the requirement's safety/liveness intent calls for the other modality.",
        "`{tok}` at the head asserts a different kind of guarantee (all-paths vs. exists, invariance vs. eventuality) than the requirement wants.",
    ],
    "path_quantifier_nesting": [
        "the candidate places a second path quantifier `{tok}` underneath the outer one; UPPAAL does not allow one path quantifier inside another, so the query is not well formed.",
        "there is a path quantifier `{tok}` sitting inside another path quantifier, an illegal construction UPPAAL rejects.",
    ],
    "negation": [   # negation-INSERTION (tok == the added 'not')
        "the candidate adds a `{tok}` that the requirement does not call for, inverting the property that should hold.",
        "`{tok}` here negates a condition the requirement wants to hold, so the candidate asserts the opposite.",
    ],
    "scope_quantifier_swap": [
        "the scalar quantifier `{tok}` ranges over the wrong set (one instance vs. all) compared with the requirement.",
        "the candidate quantifies with `{tok}`, but the requirement covers the set of processes the other way.",
    ],
    "wrong_state_reference": [   # tok == the wrong location/value the candidate names
        "the candidate refers to `{tok}`, which is not the state the requirement describes, so it checks the wrong situation.",
        "`{tok}` names a different location/value than the one the requirement is about, so the property does not match.",
        "the candidate points at `{tok}`, but the requirement concerns another state, so the formalization is unfaithful.",
    ],
    "leadsto_imply": [   # tok == the introduced 'imply'/'A[]'
        "the candidate uses `{tok}` to tie the two conditions in the same state instead of a leads-to, dropping the 'eventually' the requirement asks for.",
        "with `{tok}` the candidate states a same-state implication, not the response-over-time the requirement describes.",
    ],
}
# Deletion faults remove a token, so there is no wrong token to quote -- ground the reasoning in
# the span/requirement instead (mirrors _NEG_REMOVED_CORE for the removed-'not' case).
_MISSING_CONJUNCT_CORE = [
    "the candidate omits one of the conditions the requirement conjoins, so it asserts strictly less than the requirement.",
    "a condition the requirement includes is dropped from the candidate's conjunction, leaving the property too weak.",
    "the candidate checks only part of the conjunction the requirement states, so it holds in cases the requirement forbids.",
]
_MISSING_TIME_BOUND_CORE = [
    "the candidate leaves out the time horizon the requirement specifies, so the bounded property is no longer expressed.",
    "the requirement bounds the property within a time window, but the candidate drops that horizon, changing what is measured.",
    "without the time bound the requirement states, the candidate checks something weaker than the requirement.",
]
_NEG_REMOVED_CORE = [   # negation-REMOVAL (no wrong token present; a required 'not' is absent)
    "the candidate does not negate the condition the requirement says must not hold, so it asserts the opposite of the requirement.",
    "a condition the requirement forbids is left un-negated in the candidate, so the property is the reverse of what is required.",
]
_GENERIC_CORE = [
    "a token in the candidate does not match the requirement, so the formalization is not faithful.",
    "the candidate diverges from the requirement at one token, so it does not formalize it.",
]
_CORRECT_CORE = [
    "`{span}` and the remaining tokens line up with the requirement: the modality, the logical structure, and every bound agree, so the formalization is faithful.",
    "the candidate's `{span}` matches the requirement's intent and no operator, bound, or quantifier contradicts the natural-language statement.",
    "reading `{span}` against the requirement, the temporal intent and the conditions agree and the path quantifiers are not nested, so the candidate is correct.",
    "`{span}` captures the property the requirement describes and each atomic condition maps onto the model, so the candidate faithfully formalizes the requirement.",
]
_GROUNDING = [
    ' This reading is anchored in the requirement phrase "{req}".',
    ' The judgement rests on the requirement\'s wording "{req}".',
    ' Here "{req}" in the requirement is the deciding constraint.',
    "",   # sometimes no extra clause
]

_RAT_INCORRECT = [
    "The candidate is not a faithful formalization: `{tok}` is the wrong token here.",
    "Not faithful -- `{tok}` does not match what the requirement asks.",
    "The candidate misformalizes the requirement at `{tok}`.",
]
_RAT_INCORRECT_NOTOK = [
    "The candidate is not faithful: a condition the requirement states is not enforced.",
    "Not faithful -- the candidate drops a constraint the requirement requires.",
]
_RAT_CORRECT = [
    "The candidate faithfully formalizes the requirement; no token contradicts it.",
    "Faithful: the candidate's `{span}` and conditions match the requirement.",
    "The candidate correctly captures the requirement.",
    "No concrete defect; the candidate matches the requirement.",
]
# Highlight/alternative reasons are GROUNDED in this item's quoted token / requirement snippet
# (not a fixed string from a tiny bank) so they vary per item -- guardrail section 6 forbids a
# "new fixed highlight/alternative string". They stay leak-free (only candidate token + a
# requirement snippet ever appear; never the fault_type / mutation / ground-truth query).
_ALT_REASON = [
    'this matches the requirement ("{req}")',
    "this restores the property the requirement states",
    'this version captures "{req}" faithfully',
    "this corrects the candidate to match the requirement",
]
_HL_SUSPECT_REASON = [
    "`{tok}` does not match what the requirement states",
    "re-check `{tok}` against the requirement -- it drives the mismatch",
    "`{tok}` is the span that diverges from the requirement",
]
_HL_SUPPORT_REASON = [
    "`{span}` encodes what the requirement asks",
    "`{span}` shows the candidate matches the requirement's intent",
    "`{span}` is the decisive span confirming faithfulness",
]


def _grounded_reasoning(item: dict[str, Any], tok: str, span: str) -> str:
    """Per-item analysis prose: a hash-picked opening + a grounded core that quotes THIS item's
    actual span, plus an optional requirement-anchored clause. Leak-free by construction."""
    iid, req = item["id"], _req_snippet(item.get("requirement_nl", ""))
    fmt = dict(tok=tok or "", span=span, req=req)
    opening = _pick(_OPENINGS, iid, "open")
    if item.get("label") == "correct":
        core = _pick(_CORRECT_CORE, iid, "core").format(**fmt)
    else:
        ft = item.get("fault_type", "")
        if not tok:   # deletion faults: no wrong token to quote -> span/requirement-grounded bank
            bank = {"negation": _NEG_REMOVED_CORE,
                    "missing_conjunct": _MISSING_CONJUNCT_CORE,
                    "missing_time_bound": _MISSING_TIME_BOUND_CORE}.get(ft, _GENERIC_CORE)
        else:
            bank = _CORE.get(ft, _GENERIC_CORE)
        core = _pick(bank, iid, "core").format(**fmt)
    text = f"{opening} {core}"
    if req:
        clause = _pick(_GROUNDING, iid, "ground")
        if clause:
            text += clause.format(**fmt)
    return text


def _grounded_rationale(item: dict[str, Any], tok: str, span: str) -> str:
    iid, fmt = item["id"], dict(tok=tok or "", span=span, req="")
    if item.get("label") == "correct":
        return _pick(_RAT_CORRECT, iid, "rat").format(**fmt)
    if not tok:
        return _pick(_RAT_INCORRECT_NOTOK, iid, "rat")
    return _pick(_RAT_INCORRECT, iid, "rat").format(**fmt)


def _target_highlights(item: dict[str, Any], tok: str, span: str) -> list[dict]:
    iid, req = item["id"], _req_snippet(item.get("requirement_nl", ""))
    if item.get("label") == "correct":
        reason = _pick(_HL_SUPPORT_REASON, iid, "hl").format(tok=tok or span, span=span, req=req)
        return [{"source": "candidate_tctl", "quote": span, "polarity": "supports_correct",
                 "reason": reason}]
    quote = tok or span
    reason = _pick(_HL_SUSPECT_REASON, iid, "hl").format(tok=quote, span=span, req=req)
    return [{"source": "candidate_tctl", "quote": quote, "polarity": "suspect", "reason": reason}]


def _target_alternatives(item: dict[str, Any]) -> list[dict]:
    if item.get("label") == "correct":
        return []
    gt = (item.get("ground_truth_tctl") or "").strip()
    if not gt:
        return []
    req = _req_snippet(item.get("requirement_nl", ""))
    reason = _pick(_ALT_REASON, item["id"], "alt").format(tok="", span="", req=req)
    return [{"tctl": gt, "reason": reason}]


def _assert_target_clean(item: dict[str, Any], obj: dict, reasoning: str) -> None:
    """HARD leak guard (T2): the target PROSE (reasoning + rationale + every highlight/alternative
    reason) must never contain the injected fault identity. The corrected query may live in the
    ``alternatives[].tctl`` field, but never in the justification of how the defect was found."""
    if item.get("label") != "incorrect":
        return
    prose_parts = [reasoning, obj.get("rationale", "")]
    prose_parts += [h.get("reason", "") for h in obj.get("highlights", [])]
    prose_parts += [a.get("reason", "") for a in obj.get("alternatives", [])]
    prose = _ws(" ".join(prose_parts)).lower()
    iid = item.get("id", "?")
    mut = _ws(item.get("mutation", "")).lower()
    if mut and mut in prose:
        raise SystemExit(f"LEAK GUARD FAILED: mutation text leaked into target prose for {iid}: {mut!r}")
    ft = (item.get("fault_type") or "").strip().lower()
    if ft and ft not in ("none", "") and ft in prose:
        raise SystemExit(f"LEAK GUARD FAILED: fault_type token {ft!r} leaked into target prose for {iid}")
    gt = _ws(item.get("ground_truth_tctl", "")).lower()
    if gt and len(gt) >= 8 and gt in prose:
        raise SystemExit(f"LEAK GUARD FAILED: ground-truth query leaked into target prose for {iid}")


def _self_check(item: dict[str, Any], content: str) -> None:
    """Round-trip every target through the REAL inference parser (T4 gate). Aborts if the target
    does not parse, the parsed verdict disagrees with the label, or an incorrect target lacks an
    alternative / a candidate-side suspect highlight."""
    iid = item.get("id", "?")
    v = parse_verdict(content, item_id=iid)
    if v is None:
        raise SystemExit(f"SELF-CHECK FAILED: target does not parse for {iid}")
    if "_fallback" in (v.raw or {}):
        raise SystemExit(f"SELF-CHECK FAILED: target hit the parse fallback for {iid}")
    if v.verdict != item.get("label"):
        raise SystemExit(f"SELF-CHECK FAILED: parsed verdict {v.verdict!r} != label {item.get('label')!r} for {iid}")
    if item.get("label") == "incorrect":
        if not v.alternatives:
            raise SystemExit(f"SELF-CHECK FAILED: incorrect target has no alternative for {iid}")
        if not any(h.source == "candidate_tctl" and h.polarity in ("suspect", "supports_incorrect")
                   for h in v.highlights):
            raise SystemExit(f"SELF-CHECK FAILED: incorrect target has no candidate-side suspect highlight for {iid}")
    # every candidate_tctl highlight quote must be a VERBATIM substring (else offset resolution
    # fails at inference and the highlight cannot be rendered/localized).
    cand = item.get("candidate_tctl", "")
    for h in v.highlights:
        if h.source == "candidate_tctl" and h.quote and h.quote not in cand:
            raise SystemExit(f"SELF-CHECK FAILED: highlight quote {h.quote!r} not verbatim in candidate for {iid}")


def _norm_nl(s: str) -> str:
    return _WS.sub(" ", (s or "").strip()).lower()


def _norm_tctl(s: str) -> str:
    return _WS.sub(" ", (s or "").strip())


# --------------------------------------------------------------------------- prompt build

def _model_block(model_xml: str) -> str:
    if model_xml and model_xml.strip() and model_xml != XML_PLACEHOLDER:
        return f"```xml\n{model_xml}\n```"
    return XML_PLACEHOLDER


def _task_block_str(item: dict[str, Any], model_xml: str) -> str:
    return (
        f"## Natural-language requirement\n{item['requirement_nl']}\n\n"
        f"## UPPAAL model\n{_model_block(model_xml)}\n\n"
        f"## Candidate TCTL query (to be judged)\n{item['candidate_tctl']}"
    )


def _assistant_content(item: dict[str, Any]) -> str:
    """Build the assistant target in the CURRENT inference schema (T4): verdict, confidence,
    highlights, alternatives, rationale -- input-grounded and leak-free. The JSON is the LAST
    thing emitted; an optional grounded reasoning paragraph precedes it (the model's CoT)."""
    cand = item.get("candidate_tctl", "")
    if not cand.strip():   # Item.from_dict rejects "" but not whitespace-only -> guard explicitly
        raise SystemExit(f"EXPORT ERROR: empty/whitespace candidate_tctl for {item.get('id', '?')}")
    gt = item.get("ground_truth_tctl", "")
    suspect = _suspect_tokens(cand, gt) if item.get("label") == "incorrect" else []
    tok = suspect[0] if suspect else ""
    span = _salient_span(cand)

    reasoning = _grounded_reasoning(item, tok, span)
    obj = {
        "verdict": "correct" if item.get("label") == "correct" else "incorrect",
        "confidence": _confidence(item),
        "highlights": _target_highlights(item, tok, span),
        "alternatives": _target_alternatives(item),
        "rationale": _grounded_rationale(item, tok, span),
    }
    _assert_target_clean(item, obj, reasoning)           # T2: hard leak guard
    js = json.dumps(obj, ensure_ascii=False)
    content = f"{reasoning}\n\n{js}" if REASONING else js
    _self_check(item, content)                           # T4: round-trip through the real parser
    return content


def _build_chatml(item: dict[str, Any], model_xml: str) -> dict[str, Any]:
    user = f"{_task_block_str(item, model_xml)}\n\n{ANALYSIS_STEPS}\n\n{VERDICT_SCHEMA}"
    return {"messages": [
        {"role": "system", "content": SYSTEM_ROLE},
        {"role": "user", "content": user},
        {"role": "assistant", "content": _assistant_content(item)},
    ]}


# --------------------------------------------------------------------------- io

def _load_items(paths: list[pathlib.Path]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for path in paths:
        with path.open(encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    items.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    print(f"[WARN] bad JSON {path}:{lineno}: {exc}", file=sys.stderr)
    return items


def _write_jsonl(records: list[dict[str, Any]], path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _base_id(item: dict[str, Any]) -> str:
    """Group key for the train/val split: the clean item an example derives from. Prefers an
    explicit ``group`` (set by build_finetune_corpus so an original, its German counterpart, and
    all their faults share one group), else the id prefix before ``__<fault>``."""
    return item.get("group") or item["id"].split("__", 1)[0]


# --------------------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", nargs="+", required=True)
    ap.add_argument("--models-dir", default="data/finetuning/models")
    ap.add_argument("--eval-guard", default="data/items/thesis_all.jsonl",
                    help="Held-out eval set; export aborts on any train/eval overlap.")
    ap.add_argument("--exclude-models", nargs="*", default=[],
                    metavar="MODEL", help="Extra model_name guard (defence in depth).")
    ap.add_argument("--balance-ratio", type=float, default=1.5,
                    help="Max incorrect:correct ratio (0 disables balancing).")
    ap.add_argument("--max-xml-bytes", type=int, default=8000,
                    help="Truncate model XML to this many bytes. MEASURED working budget for a 40GB "
                         "A100 at train_qlora --max-seq-len 8192 ON THE ENLARGED 6.5x CORPUS: the fp32 "
                         "loss-logits tensor is [seq x 248k vocab] (~1 MiB/token, allocated again in "
                         "the backward), so the peak is set by the LONGEST example. 12000 bytes "
                         "(longest ~7.99k tok) OOMs the backward by ~1.2 GiB at step ~40 once the "
                         "corpus adds many long DEIS-SMC + German examples (expandable_segments is "
                         "already on). 8000 bytes (longest ~6.4k tok) saves ~3 GiB at the peak and "
                         "fits with margin. firewire eval XML is 23 KB and is read in full at "
                         "inference; this truncation only bounds what the model SEES during training.")
    ap.add_argument("--output", required=True)
    ap.add_argument("--val-split", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-reasoning", action="store_true",
                    help="Train on bare JSON targets (the old behaviour). Default keeps a "
                         "reason-then-verdict target to restore recall.")
    args = ap.parse_args()

    global REASONING
    REASONING = not args.no_reasoning

    base_dir = pathlib.Path(__file__).parent.parent.resolve()
    input_paths = [pathlib.Path(p) for p in args.input]
    output_path = pathlib.Path(args.output)
    val_path = output_path.parent / (output_path.stem + "_val" + output_path.suffix)
    models_dir = base_dir / args.models_dir

    items = _load_items(input_paths)
    total_loaded = len(items)

    # --- model-name guard (defence in depth) ------------------------------------------
    excl = set(args.exclude_models)
    items = [it for it in items if it.get("model_name", "") not in excl]

    # --- HARD LEAKAGE GUARD vs eval set ------------------------------------------------
    eval_nls, eval_tctls = set(), set()
    with open(base_dir / args.eval_guard, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            eval_nls.add(_norm_nl(o.get("requirement_nl", "")))
            for k in ("candidate_tctl", "ground_truth_tctl"):
                if o.get(k):
                    eval_tctls.add(_norm_tctl(o[k]))
    leaked = [it["id"] for it in items
              if _norm_nl(it.get("requirement_nl", "")) in eval_nls
              or _norm_tctl(it.get("ground_truth_tctl", "")) in eval_tctls]
    if leaked:
        raise SystemExit(
            f"LEAKAGE GUARD FAILED: {len(leaked)} training items overlap the eval set "
            f"({args.eval_guard}): {leaked[:5]} ...")

    # --- class balancing (down-sample incorrect, stratified by fault_type, seeded) -----
    rng = random.Random(args.seed)
    correct = [it for it in items if it.get("label") == "correct"]
    incorrect = [it for it in items if it.get("label") == "incorrect"]
    n_drop = 0
    if args.balance_ratio > 0 and incorrect:
        cap = int(round(len(correct) * args.balance_ratio))
        if len(incorrect) > cap:
            by_ft: dict[str, list] = defaultdict(list)
            for it in incorrect:
                by_ft[it.get("fault_type", "?")].append(it)
            for v in by_ft.values():
                rng.shuffle(v)
            # round-robin across fault types so every type stays represented
            kept: list = []
            fts = sorted(by_ft)
            i = 0
            while len(kept) < cap and any(by_ft[ft] for ft in fts):
                ft = fts[i % len(fts)]
                if by_ft[ft]:
                    kept.append(by_ft[ft].pop())
                i += 1
            n_drop = len(incorrect) - len(kept)
            incorrect = kept
    filtered = correct + incorrect

    # --- grouped train/val split (by base item) ---------------------------------------
    groups: dict[str, list] = defaultdict(list)
    for it in filtered:
        groups[_base_id(it)].append(it)
    group_keys = sorted(groups)
    rng.shuffle(group_keys)
    n_val_groups = max(1, round(len(group_keys) * args.val_split)) if group_keys else 0
    val_keys = set(group_keys[:n_val_groups])
    train_items = [it for k in group_keys if k not in val_keys for it in groups[k]]
    val_items = [it for k in group_keys if k in val_keys for it in groups[k]]

    # --- build ChatML (resolve + truncate model XML) -----------------------------------
    def to_chatml(item: dict[str, Any]) -> dict[str, Any]:
        xml = read_model_xml(Item.from_dict(item), models_dir, max_bytes=args.max_xml_bytes)
        return _build_chatml(item, xml or XML_PLACEHOLDER)

    train_records = [to_chatml(it) for it in train_items]
    val_records = [to_chatml(it) for it in val_items]
    _write_jsonl(train_records, output_path)
    _write_jsonl(val_records, val_path)

    # --- stats -------------------------------------------------------------------------
    def lbl(items_):
        return Counter(it.get("label") for it in items_)
    n_xml = sum(1 for it in filtered
                if read_model_xml(Item.from_dict(it), models_dir, args.max_xml_bytes))
    print("=== Fine-tuning ChatML export (judge format) ===")
    print(f"Reasoning targets: {'ON (reason-then-verdict)' if REASONING else 'OFF (bare JSON)'}")
    print(f"Input: {', '.join(map(str, input_paths))}")
    print(f"Loaded: {total_loaded}   after balancing: {len(filtered)} "
          f"(dropped {n_drop} incorrect for balance-ratio {args.balance_ratio})")
    print(f"  labels: {dict(lbl(filtered))}")
    print(f"  fault_types: {dict(Counter(it.get('fault_type') for it in filtered))}")
    print(f"  model XML resolved for {n_xml}/{len(filtered)} items "
          f"(truncated to {args.max_xml_bytes} bytes)")
    print(f"Train: {len(train_records)} ({dict(lbl(train_items))}) -> {output_path}")
    print(f"Val:   {len(val_records)} ({dict(lbl(val_items))}) -> {val_path}")
    # split disjointness check
    tb, vb = {_base_id(i) for i in train_items}, {_base_id(i) for i in val_items}
    assert not (tb & vb), "grouped split leaked a base item across train/val!"
    print(f"Grouped split OK: {len(tb)} train groups ∩ {len(vb)} val groups = ∅")
    print("LEAKAGE GUARD: 0 train/val items overlap the eval set. OK")

    # --- cheap target-quality gates (T1 diversity, T3 confidence spread) ----------------
    contents = [r["messages"][-1]["content"] for r in train_records]
    n = len(contents) or 1
    reasonings = [c.rsplit("\n\n", 1)[0] if "\n\n" in c else "" for c in contents]
    objs = [json.loads(c.rsplit("\n\n", 1)[-1]) for c in contents]
    confs = [o.get("confidence") for o in objs]
    distinct_reason, distinct_conf = len(set(reasonings)), len(set(confs))
    reason_ratio = distinct_reason / n
    # T5 headroom: longest rendered example vs. the training seq budget (so the chosen
    # --max-seq-len never truncates an assistant target). ~3.5 chars/token is a coarse estimate.
    max_chars = max((sum(len(m["content"]) for m in r["messages"]) for r in train_records),
                    default=0)
    print("--- target-quality gates ---")
    print(f"  reasoning diversity: {distinct_reason}/{n} distinct ({reason_ratio:.3f})"
          f"  [T1 gate: >= 0.90]")
    print(f"  confidence spread:   {distinct_conf} distinct value(s), "
          f"range [{min(confs):.2f}, {max(confs):.2f}]  [T3 gate: > 1]")
    print(f"  target verdicts:     {dict(Counter(o.get('verdict') for o in objs))}")
    print(f"  longest example:     {max_chars} chars (~{max_chars / 2.5:.0f} tok @ ~2.5 chars/tok "
          f"for UPPAAL XML); must stay under train_qlora --max-seq-len 8192 (the 40GB-A100 ceiling; "
          f"10240 OOMs)")
    print("  leak guard + parse self-check: PASS for all targets "
          "(export would have aborted otherwise)")
    if REASONING:
        assert reason_ratio >= 0.90, (
            f"T1 GATE FAILED: reasoning diversity {reason_ratio:.3f} < 0.90 "
            "(targets too templated -> memorization risk)")
    assert distinct_conf > 1, "T3 GATE FAILED: confidence collapsed to a single value"


if __name__ == "__main__":
    main()
