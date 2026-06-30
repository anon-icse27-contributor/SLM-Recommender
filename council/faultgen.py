"""Deterministic, TCTL-token-aware fault injection.

Takes correct items and produces realistic incorrect variants whose fault type is known by
construction. The fault *operators* are mutation-testing operators (cf. mutation testing for
temporal logic); they are chosen to cover the space of plausible faithful-translation faults
an LLM can make when turning an NL requirement into UPPAAL TCTL. Exactly one of them --
``path_quantifier_nesting`` -- is an error type the thesis actually observed from GPT; the
others are standard mutation operators, not "errors lifted from the thesis". Every mutation is
minimal (one site, the first applicable, deterministic) and is rejected if it does not actually
change the formula (textual non-equivalence guard -- there is no verifyta at runtime, so logical
non-equivalence is not certified here; that is what the adversarial fault review is for).

The mutated query becomes ``candidate_tctl`` (label ``incorrect``); ``ground_truth_tctl`` keeps
the original correct query so the correction can be graded (RQ-C).

Fault families:
  operator_flip            a logical/relational *operator* is flipped (&& <-> ||, >= <-> <=, == <-> !=)
  bound_change             a numeric *threshold* shifts (x>=7 -> 8) -- ORDERING comparisons and the
                           Pr[<=N] horizon of a *comparison* query only (estimation horizons and
                           ==/!= state values are handled by the two classes below)
  wrong_state_reference    a state/location/value is replaced by a different VALID one from the model
                           (P(i).cs -> P(i).wait ; node1.s==8 -> node1.s==3) -- model-XML grounded
  quantifier_swap          the leading path quantifier swaps modality (A[] <-> E<>)
  path_quantifier_nesting  a path quantifier is nested inside another (illegal in UPPAAL) -- the one
                           thesis-observed GPT error
  negation                 a 'not' is inserted/removed, inverting the property
  scope_quantifier_swap    a scalar quantifier swaps (forall <-> exists)
  leadsto_imply            a leads-to 'P --> Q' is rewritten 'A[] (P imply Q)', dropping the eventuality
  missing_conjunct         a conjunct (&& operand) is dropped, weakening the property
  missing_time_bound       the Pr[<=N] time horizon is dropped (Pr[<=N] -> Pr[])
"""

from __future__ import annotations

import argparse
import itertools
import random
import re
from collections import Counter, defaultdict
from dataclasses import replace

from .data import Item, load_items, read_model_xml, write_items

# Multi-char operators/quantifiers are single tokens; whitespace is preserved for exact rejoin.
# `<>` (the bare "eventually" operator inside Pr[...]/MITL) is atomic so it is never split into
# `<` `>` and mutated into garbage like `>>`.
_TOK = re.compile(
    r"-->|A\[\]|E\[\]|A<>|E<>|<>|<=|>=|==|!=|&&|\|\||[A-Za-z_]\w*|\d+\.\d+|\d+|\s+|.")


def tokenize(s: str) -> list[str]:
    return _TOK.findall(s)


def _join(toks: list[str]) -> str:
    return "".join(toks)


def _norm(s: str) -> str:
    return "".join(s.split())


def _strip_comment(s: str) -> str:
    """Drop inline `// ...` comments (not part of the logic) so they are never wrapped."""
    return re.sub(r"//.*", "", s).strip()


def _messy(formula: str) -> bool:
    """Multi-clause / strategy / multi-query strings that body-wrapping mutations must avoid."""
    if " under " in formula or "sup:" in formula or "inf:" in formula:
        return True
    return sum(1 for t in tokenize(formula) if t in _PATHQ) > 1


def _well_formed(s: str) -> bool:
    """Cheap syntactic sanity net: balanced () and [], no garbled angle/double operators."""
    if s.count("(") != s.count(")") or s.count("[") != s.count("]"):
        return False
    if ">>" in s or "<<" in s:
        return False
    if re.search(r"(==|!=|&&|\|\|)\s*(==|!=|&&|\|\|)", s):
        return False
    return True


def _bracket_inside(toks: list[str]) -> list[bool]:
    """For each token: is it inside a [...] bound/index? '[' and ']' themselves count outside."""
    inside, depth = [], 0
    for t in toks:
        if t == "]":
            depth = max(0, depth - 1)
        inside.append(depth > 0)
        if t == "[":
            depth += 1
    return inside


def _depths(toks: list[str]) -> list[int]:
    """Combined ( and [ nesting depth at each token. A closing bracket reports the OUTER depth,
    so a top-level operator/operand sits at depth 0."""
    out, depth = [], 0
    for t in toks:
        if t in (")", "]"):
            depth = max(0, depth - 1)
        out.append(depth)
        if t in ("(", "["):
            depth += 1
    return out


def _first_nonws(toks: list[str]) -> int:
    for i, t in enumerate(toks):
        if t.strip():
            return i
    return len(toks)


def _prev_nonws(toks: list[str], i: int):
    for j in range(i - 1, -1, -1):
        if toks[j].strip():
            return toks[j]
    return None


def _next_nonws(toks: list[str], i: int):
    for j in range(i + 1, len(toks)):
        if toks[j].strip():
            return toks[j]
    return None


# --------------------------------------------------------------------- model XML grounding
# wrong_state_reference is grounded in the actual model: it swaps a location/state for a
# DIFFERENT valid one declared in the same template, so the result is a real-but-wrong state
# reference (the most frequent real LLM error) rather than a random string.

def _xml_locations(model_xml: str) -> tuple[dict[str, set], set]:
    """Per-template location names + the union of all location names, parsed from the model XML."""
    by_template: dict[str, set] = {}
    all_locs: set = set()
    for tm in re.finditer(r"<template>(.*?)</template>", model_xml or "", re.S):
        block = tm.group(1)
        nm = re.search(r"<name[^>]*>([^<]+)</name>", block)   # first <name> is the template name
        tname = nm.group(1).strip() if nm else "?"
        locs: set = set()
        for lm in re.finditer(r"<location\b[^>]*>(.*?)</location>", block, re.S):
            ln = re.search(r"<name[^>]*>([^<]+)</name>", lm.group(1))
            if ln:
                locs.add(ln.group(1).strip())
        by_template[tname] = locs
        all_locs |= locs
    return by_template, all_locs


def _xml_var_values(model_xml: str) -> dict[str, set]:
    """Integer values each variable is assigned in the model (e.g. firewire `s := 0..8`)."""
    vals: dict[str, set] = defaultdict(set)
    for m in re.finditer(r"([A-Za-z_]\w*)\s*:?=\s*(\d+)\b", model_xml or ""):
        vals[m.group(1)].add(int(m.group(2)))
    return vals


def _sibling_location(loc: str, by_template: dict[str, set]):
    """A deterministic DIFFERENT location from whichever template declares ``loc``."""
    for _tname, locs in sorted(by_template.items()):
        if loc in locs and len(locs) >= 2:
            cands = sorted(l for l in locs if l != loc)
            return cands[len(cands) // 2]
    return None


def _diff_value(old: int, valueset: set | None) -> int:
    """A deterministic DIFFERENT in-range value (from the model's value set when known)."""
    if valueset:
        cands = sorted(v for v in valueset if v != old)
        if cands:
            return cands[len(cands) // 2]
    return old + 1 if old == 0 else old - 1


# --------------------------------------------------------------------- mutators
# Each mutator takes the TCTL string (+ optional model XML) and returns (mutated, description)
# or None if the fault does not apply.

_FLIP = {"&&": "||", "||": "&&", "and": "or", "or": "and",
         ">=": "<=", "<=": ">=", ">": "<", "<": ">", "==": "!=", "!=": "=="}
_CMP = {"<=", ">=", "<", ">", "==", "!="}
_ORDER = {"<=", ">=", "<", ">"}            # ordering comparisons -> genuine numeric thresholds
_QSWAP = {"A[]": "E<>", "E<>": "A[]", "A<>": "E[]", "E[]": "A<>"}
_PATHQ = {"A[]", "E<>", "A<>", "E[]"}
_NEST = {"A[]": "E<>", "E<>": "A[]", "A<>": "E<>", "E[]": "A[]"}
_SCOPE = {"forall": "exists", "exists": "forall"}


def m_operator_flip(tctl: str, model_xml: str = ""):
    # Only flip a logical/relational operator at bracket depth 0. Operators inside [...]
    # (Pr/SMC time bounds, array indices, type ranges) are not logical-operator territory --
    # leave those to bound_change. If there is no depth-0 operator, the fault does not apply.
    toks = tokenize(tctl)
    inside = _bracket_inside(toks)
    idx = next((i for i, t in enumerate(toks) if t in _FLIP and not inside[i]), None)
    if idx is None:
        return None
    old = toks[idx]
    toks[idx] = _FLIP[old]
    return _join(toks), f"operator_flip: {old} -> {toks[idx]}"


def m_bound_change(tctl: str, model_xml: str = ""):
    # A genuine numeric THRESHOLD shifts. Targets only: (a) a number adjacent to an ORDERING
    # comparison (x>=7, gc>=1500, len>0), or (b) a Pr[<=N]/[<=N] horizon when the query carries
    # a top-level ordering comparison (a comparison query like Pr[..] >= Pr[..]). Equality (==/!=)
    # values are state references (-> wrong_state_reference); a bare Pr estimation horizon is a
    # missing/altered time bound (-> missing_time_bound). So bound_change stays a "magnitude" fault.
    toks = tokenize(tctl)
    depth = _depths(toks)
    inside = _bracket_inside(toks)
    top_order = any(t in _ORDER and depth[i] == 0 for i, t in enumerate(toks))
    nums = [i for i, t in enumerate(toks) if re.fullmatch(r"\d+(\.\d+)?", t)]

    def adj_order(i: int) -> bool:
        return _prev_nonws(toks, i) in _ORDER or _next_nonws(toks, i) in _ORDER

    # A target number must be ADJACENT to an ordering comparison (so a real threshold, never a bare
    # array index or type-range bound). Outside [...]: always (x>10, gc>=1500). Inside [...]: only for
    # a COMPARISON query (top-level ordering op), i.e. a Pr/SMC horizon like Pr[<=1500](..)>=Pr[..]; a
    # bare Pr estimation horizon (Pr[<=181](<> phi)) is left to missing_time_bound (a contestable
    # off-by-one on an estimation query is not a bound_change).
    target = next((i for i in nums
                   if adj_order(i) and (not inside[i] or top_order)), None)
    if target is not None:
        old = toks[target]
        new = str(float(old) + 1) if "." in old else str(int(old) + 1)
        toks[target] = new
        return _join(toks), f"bound_change: {old} -> {new}"
    # No bound number: change strictness of the first ordering comparison OUTSIDE brackets (a hard
    # guard like x<=85 -> x<85). Inside a Pr horizon a strictness flip is measure-zero, so skip it.
    strict = {"<=": "<", ">=": ">", "<": "<=", ">": ">="}
    for i, t in enumerate(toks):
        if t in strict and not inside[i]:
            toks[i] = strict[t]
            return _join(toks), f"bound_change: {t} -> {strict[t]}"
    return None


def m_wrong_state_reference(tctl: str, model_xml: str = ""):
    # Replace a state reference by a DIFFERENT valid one from the model. First a location
    # predicate (X.cs -> X.wait), else the value of an ==/!= comparison (node1.s == 8 -> == 3,
    # i != 0 -> i != 1). Model-XML grounded so the swap target is real; falls back to a different
    # value when the model does not pin the value set.
    by_template, all_locs = _xml_locations(model_xml)
    var_values = _xml_var_values(model_xml)
    toks = tokenize(tctl)

    # (1) location predicate: a `.` whose member is a declared location name.
    for i, t in enumerate(toks):
        if t == ".":
            j = next((k for k in range(i + 1, len(toks)) if toks[k].strip()), None)
            if j is not None and toks[j] in all_locs:
                sib = _sibling_location(toks[j], by_template)
                if sib:
                    old = toks[j]
                    toks[j] = sib
                    return _join(toks), f"wrong_state_reference: location {old} -> {sib}"

    # (2) the integer value of an ==/!= comparison (a state encoding or an index reference).
    for i, t in enumerate(toks):
        if re.fullmatch(r"\d+", t) and _prev_nonws(toks, i) in ("==", "!="):
            # the compared variable: the member right before the operator (skip the operator + ws)
            op_idx = next(k for k in range(i - 1, -1, -1) if toks[k].strip())
            var = next((toks[k] for k in range(op_idx - 1, -1, -1) if toks[k].strip()), None)
            old = int(t)
            new = _diff_value(old, var_values.get(var))
            if new == old:
                continue
            toks[i] = str(new)
            return _join(toks), f"wrong_state_reference: {var} == {old} -> {new}"
    return None


def m_quantifier_swap(tctl: str, model_xml: str = ""):
    # Skip multi-query / strategy heads (sup:/inf: or >1 path quantifier): swapping the first
    # quantifier there glues a degenerate head, not a clean single-site fault. Single ' under '
    # queries are intentionally kept (they are plausible incorrect mutations).
    if "sup:" in tctl or "inf:" in tctl or sum(1 for t in tokenize(tctl) if t in _PATHQ) > 1:
        return None
    toks = tokenize(tctl)
    idx = next((i for i, t in enumerate(toks) if t in _QSWAP), None)
    if idx is None:
        return None
    old = toks[idx]
    toks[idx] = _QSWAP[old]
    return _join(toks), f"quantifier_swap: {old} -> {toks[idx]}"


def m_path_quantifier_nesting(tctl: str, model_xml: str = ""):
    if _messy(tctl):                      # don't wrap multi-clause / strategy / multi-query text
        return None
    toks = tokenize(tctl)
    i = _first_nonws(toks)
    if i >= len(toks) or toks[i] not in _PATHQ:
        return None
    q = toks[i]
    body = _join(toks[i + 1:]).strip()
    if not body:
        return None
    q2 = _NEST[q]
    return f"{q} ({q2} {body})", f"path_quantifier_nesting: {q2} nested inside {q} (illegal)"


def m_negation(tctl: str, model_xml: str = ""):
    toks = tokenize(tctl)
    for i, t in enumerate(toks):
        if t == "not":
            del toks[i]
            if i < len(toks) and not toks[i].strip():
                del toks[i]
            return _join(toks).strip(), "negation: removed 'not'"
    i = _first_nonws(toks)
    if i < len(toks) and toks[i] in _PATHQ and not _messy(tctl):
        q = toks[i]
        body = _join(toks[i + 1:]).strip()
        if body:
            return f"{q} not ({body})", "negation: inserted 'not'"
    return None


def m_scope_quantifier_swap(tctl: str, model_xml: str = ""):
    toks = tokenize(tctl)
    idx = next((i for i, t in enumerate(toks) if t in _SCOPE), None)
    if idx is None:
        return None
    old = toks[idx]
    toks[idx] = _SCOPE[old]
    return _join(toks), f"scope_quantifier_swap: {old} -> {toks[idx]}"


def m_leadsto_imply(tctl: str, model_xml: str = ""):
    # The canonical NL->TCTL trap for "whenever X then eventually Y": a leads-to `P --> Q`
    # (== A[](P imply A<> Q)) is rewritten as `A[] (P imply Q)`, dropping the *eventuality* --
    # asserting Q holds in the same state, a strictly different (wrong) property.
    toks = tokenize(tctl)
    depth = _depths(toks)
    idx = next((i for i, t in enumerate(toks) if t == "-->" and depth[i] == 0), None)
    if idx is None:
        return None
    lhs = _join(toks[:idx]).strip()
    rhs = _join(toks[idx + 1:]).strip()
    if not lhs or not rhs:
        return None
    return f"A[] ({lhs} imply {rhs})", "leadsto_imply: 'P --> Q' rewritten as 'A[] (P imply Q)'"


def m_missing_conjunct(tctl: str, model_xml: str = ""):
    # Drop one conjunct -- incompleteness is the dominant semantic NL->TL failure. Removes the
    # shallowest `&&` and its right operand up to the next same-or-lower-level boundary.
    toks = tokenize(tctl)
    depth = _depths(toks)
    amps = [i for i, t in enumerate(toks) if t == "&&"]
    if not amps:
        return None
    mind = min(depth[i] for i in amps)
    i_amp = next(i for i in amps if depth[i] == mind)
    # Stop at the next same-or-lower-level boundary, INCLUDING the next '&&', so exactly ONE conjunct
    # is dropped (not the whole tail of a flat a && b && c). A balanced inner '(...)' is part of the
    # operand, so only a ')' that closes BELOW mind ends it.
    boundary = {"||", "imply", "-->", ")", "&&"}
    end = len(toks)
    for j in range(i_amp + 1, len(toks)):
        if depth[j] <= mind and toks[j] in boundary:
            end = j
            break
    new_toks = toks[:i_amp] + toks[end:]
    out = re.sub(r"\s+", " ", _join(new_toks)).replace("( ", "(").replace(" )", ")").strip()
    if not out:
        return None
    return out, "missing_conjunct: dropped a conjunct (&& operand)"


def m_missing_time_bound(tctl: str, model_xml: str = ""):
    # Drop the SMC time horizon: Pr[<=N] -> Pr[] (the requirement's "within N time units" is lost).
    new = re.sub(r"Pr\s*\[[^\]]*\]", "Pr[]", tctl, count=1)
    if new == tctl:
        return None
    return new, "missing_time_bound: dropped the Pr[..] time horizon"


MUTATORS = {
    "operator_flip": m_operator_flip,
    "bound_change": m_bound_change,
    "wrong_state_reference": m_wrong_state_reference,
    "quantifier_swap": m_quantifier_swap,
    "path_quantifier_nesting": m_path_quantifier_nesting,
    "negation": m_negation,
    "scope_quantifier_swap": m_scope_quantifier_swap,
    "leadsto_imply": m_leadsto_imply,
    "missing_conjunct": m_missing_conjunct,
    "missing_time_bound": m_missing_time_bound,
}
INJECTABLE = tuple(MUTATORS)


def inject_fault(tctl: str, fault_type: str, model_xml: str = ""):
    """Return (mutated_tctl, description) or None if the fault does not apply.

    Guards: (1) textual non-equivalence -- rejects mutations that leave the formula unchanged
    after whitespace normalization (it does NOT verify logical non-equivalence; there is no
    verifyta at runtime -- that is what the adversarial fault review is for); (2) syntactic
    sanity -- rejects mutations that produce unbalanced brackets or garbled operators
    (path_quantifier_nesting stays balanced and intentionally illegal, so it passes).
    """
    clean = _strip_comment(tctl)
    res = MUTATORS[fault_type](clean, model_xml)
    if res is None:
        return None
    mutated, desc = res
    if _norm(mutated) == _norm(clean):       # textual non-equivalence guard
        return None
    if not _well_formed(mutated):            # syntactic sanity net
        return None
    return mutated, desc


def faults_for_item(item: Item, models_dir: str | None = None) -> list[Item]:
    model_xml = read_model_xml(item, models_dir) if models_dir else ""
    out = []
    for ft in INJECTABLE:
        res = inject_fault(item.candidate_tctl, ft, model_xml)
        if res is None:
            continue
        mutated, desc = res
        out.append(replace(
            item,
            id=f"{item.id}__{ft}",
            candidate_tctl=mutated,
            label="incorrect",
            fault_type=ft,
            source="faultgen",
            mutation=desc,
        ))
    return out


# --------------------------------------------------------------------- compound (multi-) faults
# Real LLM mistranslations rarely come one token at a time. A *compound* fault applies several
# DISTINCT single-site mutations in sequence, yielding a genuinely harder incorrect query with
# multiple independent errors (so detecting "incorrect" may still be easy, but RECONSTRUCTING the
# correct query -- RQ-C -- requires catching them all). Used for the harder ``complex`` benchmark
# to address the single-token-fault threat to validity; the thesis/control sets stay single-fault.

def compound_fault(tctl: str, fault_types: tuple[str, ...], model_xml: str = ""):
    """Apply ``fault_types`` in order, each on the previous result. Returns (mutated, [descs]) or
    None if any step does not apply, the cumulative result equals the original, or it is malformed."""
    base = _strip_comment(tctl)
    cur = base
    descs: list[str] = []
    for ft in fault_types:
        res = inject_fault(cur, ft, model_xml)
        if res is None:
            return None
        cur, d = res
        descs.append(d)
    if _norm(cur) == _norm(base) or not _well_formed(cur):
        return None
    return cur, descs


def multi_faults_for_item(item: Item, models_dir: str | None = None, *, min_k: int = 2,
                          max_k: int = 3, max_per_item: int = 5, seed: int = 0) -> list[Item]:
    """Compound-fault variants of one clean item: distinct combinations of min_k..max_k single
    faults, applied sequentially. Deduped by resulting formula, seeded-sampled to max_per_item."""
    model_xml = read_model_xml(item, models_dir) if models_dir else ""
    base = _strip_comment(item.candidate_tctl)
    applicable = []
    single_results: set[str] = set()      # formulas reachable by ONE mutation -> not "multi"
    for ft in INJECTABLE:
        r = inject_fault(base, ft, model_xml)
        if r is not None:
            applicable.append(ft)
            single_results.add(_norm(r[0]))
    seen: set[str] = set()
    uniq: list[tuple[tuple[str, ...], str, list[str]]] = []
    for k in range(min_k, max_k + 1):
        for combo in itertools.combinations(applicable, k):
            res = compound_fault(item.candidate_tctl, combo, model_xml)
            if res is None:
                continue
            mutated, descs = res
            key = _norm(mutated)
            # keep only genuinely compound results: not a duplicate and NOT reachable by a single fault
            if key in seen or key in single_results:
                continue
            seen.add(key)
            uniq.append((combo, mutated, descs))
    random.Random(f"{seed}-{item.id}").shuffle(uniq)
    out = []
    for combo, mutated, descs in uniq[:max_per_item]:
        out.append(replace(
            item,
            id=f"{item.id}__multi_{'+'.join(combo)}",
            candidate_tctl=mutated,
            label="incorrect",
            fault_type="multi_fault",
            source="faultgen_multi",
            mutation=f"{len(combo)} compound faults: " + " ; ".join(descs),
        ))
    out.sort(key=lambda it: it.id)
    return out


def generate_faults(items: list[Item], models_dir: str | None = None, *, multi: bool = False,
                    min_k: int = 2, max_k: int = 3, max_per_item: int = 5,
                    seed: int = 0) -> tuple[list[Item], dict]:
    faults, stats = [], Counter()
    for item in items:
        fs = (multi_faults_for_item(item, models_dir, min_k=min_k, max_k=max_k,
                                    max_per_item=max_per_item, seed=seed)
              if multi else faults_for_item(item, models_dir))
        faults.extend(fs)
        for f in fs:
            stats[f.fault_type] += 1
            if multi:
                stats[f"k={f.mutation.split(' ',1)[0]}"] += 1
        if not fs:
            stats["items_without_faults"] += 1
    faults.sort(key=lambda it: it.id)
    stats["total_faults"] = len(faults)
    stats["clean_items"] = len(items)
    return faults, dict(stats)


def make_balanced(clean: list[Item], faults: list[Item], seed: int = 0) -> list[Item]:
    """clean (correct) + a seeded sample of faults of equal size -> ~50/50 set."""
    sample = list(faults)
    random.Random(seed).shuffle(sample)
    out = list(clean) + sample[:len(clean)]
    out.sort(key=lambda it: it.id)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Inject realistic TCTL faults into clean items.")
    ap.add_argument("--items", default="data/items/thesis.jsonl")
    ap.add_argument("--models-dir", default="data/models",
                    help="Model XML dir (grounds wrong_state_reference). '' disables XML grounding.")
    ap.add_argument("--faults-out", default="data/faults/thesis_faults.jsonl")
    ap.add_argument("--all-out", default="data/items/thesis_all.jsonl",
                    help="clean + all faults (the full run set)")
    ap.add_argument("--balanced-out", default="data/items/thesis_balanced.jsonl",
                    help="clean + equal-sized fault sample (~50/50)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--multi-fault", action="store_true",
                    help="compound faults: combine 2..N distinct single-site mutations per item "
                         "(harder, more realistic incorrect queries). Default = single-fault.")
    ap.add_argument("--min-faults", type=int, default=2, help="multi-fault: min mutations per item")
    ap.add_argument("--max-faults", type=int, default=3, help="multi-fault: max mutations per item")
    ap.add_argument("--max-per-item", type=int, default=5,
                    help="multi-fault: max compound variants kept per clean item")
    args = ap.parse_args(argv)

    models_dir = args.models_dir or None
    clean = load_items(args.items)
    faults, stats = generate_faults(clean, models_dir, multi=args.multi_fault,
                                    min_k=args.min_faults, max_k=args.max_faults,
                                    max_per_item=args.max_per_item, seed=args.seed)
    write_items(faults, args.faults_out)
    write_items(sorted(clean + faults, key=lambda it: it.id), args.all_out)
    write_items(make_balanced(clean, faults, args.seed), args.balanced_out)

    print(f"clean={len(clean)} faults={len(faults)} "
          f"-> {args.faults_out}, {args.all_out}, {args.balanced_out}")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
