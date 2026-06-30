#!/usr/bin/env python3
"""Extract (NL requirement -> UPPAAL-TCTL) pairs from the collected ``finetune-data/``
case studies into the project's clean-item JSONL contract.

Two pair sources are parsed:
  1. ``.q`` query files: a ``/* natural language */`` block immediately followed by the
     query line(s) (e.g. local_examples).
  2. UPPAAL ``.xml`` models with embedded ``<query><formula>..</formula><comment>..</comment>``
     blocks (e.g. monitaal, gedcb).

Hard scientific guarantees enforced here (RQ-A integrity / user requirement):
  * LEAKAGE GUARD: every extracted pair is dropped if its (normalised) requirement text OR
    its (normalised) TCTL string also occurs in the thesis EVALUATION set
    (``data/items/thesis_all.jsonl``). File-name guard additionally skips any source whose
    name references an eval case study (fischer / firewire / train-gate).  ==> train ∩ test = ∅.
  * Each kept pair is a *correct* example (label="correct", ground_truth == candidate); the
    negative (incorrect) class is produced separately by ``council.faultgen`` on this output.
  * The associated model XML (with its ``<queries>`` block stripped, so the answer is not
    echoed back) is copied to ``data/finetuning/models/`` for the ChatML exporter.

Output: ``data/finetuning/pairs_clean.jsonl`` (+ model XMLs). Deterministic; no network.

Usage:
    python3 scripts/extract_finetune_pairs.py \
        --src finetune-data \
        --eval-guard data/items/thesis_all.jsonl \
        --out data/finetuning/pairs_clean.jsonl \
        --models-out data/finetuning/models
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from council.data import Item, write_items  # noqa: E402

# --------------------------------------------------------------------------- helpers

_WS = re.compile(r"\s+")
# eval case studies that must never enter the training set (defence in depth; the files are
# already deleted from finetune-data, but we re-check the path just in case).
_EVAL_NAME = re.compile(r"fischer|firewire|train[\-_ ]?gate|traingate", re.IGNORECASE)
# UPPAAL "queries" section — stripped from the model context so the formula is not echoed.
_QUERIES_BLOCK = re.compile(r"<queries>.*?</queries>", re.DOTALL | re.IGNORECASE)
# boilerplate auto-generated header comments that are not requirements.
_BOILERPLATE = re.compile(
    r"^(this file was generated|generated from|//|\s*$)", re.IGNORECASE)
_PATH_Q = re.compile(r"A\[\]|E<>|A<>|E\[\]")


def norm_tctl(s: str) -> str:
    """Whitespace-collapsed TCTL (case-sensitive)."""
    return _WS.sub(" ", s.strip())


def norm_nl(s: str) -> str:
    """Whitespace-collapsed, lower-cased NL for leakage comparison."""
    return _WS.sub(" ", s.strip()).lower()


def classify(tctl: str) -> str:
    """symbolic vs statistical-model-checking (SMC) query."""
    if re.search(r"\bPr\s*\[|\bE\s*\[|\bsimulate\b|\[\s*<=.*;|\bestimate\b", tctl):
        return "smc"
    return "symbolic"


def looks_like_tctl(tctl: str) -> bool:
    """Cheap validity gate: a real UPPAAL query mentions a temporal/path operator or
    leads-to / deadlock / SMC bracket, and has balanced parentheses."""
    if not tctl or len(tctl) < 4:
        return False
    if tctl.count("(") != tctl.count(")"):
        return False
    has_op = bool(re.search(r"A\[\]|E<>|A<>|E\[\]|-->|\bdeadlock\b|Pr\s*\[|\bE\s*\[|"
                            r"simulate|<>|\[\]", tctl))
    return has_op


def clean_comment(raw: str) -> str:
    """Join a possibly multi-line comment into one NL line; drop boilerplate."""
    lines = [ln.strip() for ln in raw.splitlines()]
    lines = [ln for ln in lines if ln and not _BOILERPLATE.match(ln)]
    text = " ".join(lines)
    text = _WS.sub(" ", text).strip()
    return text


def strip_queries(model_xml: str) -> str:
    """Remove the <queries> block so the model context never echoes the formula."""
    return _QUERIES_BLOCK.sub("", model_xml)


# --------------------------------------------------------------------------- parsers

def parse_q_file(path: pathlib.Path) -> list[tuple[str, str]]:
    """Parse a ``.q`` file into (comment, query) pairs.

    Format: a ``/* ... */`` block, then one or more query lines until a blank line or the
    next comment block. Empty comment blocks are skipped.
    """
    text = path.read_text(encoding="utf-8", errors="replace")
    pairs: list[tuple[str, str]] = []
    # iterate over /* ... */ blocks and capture what follows each, up to the next block.
    blocks = list(re.finditer(r"/\*(.*?)\*/", text, re.DOTALL))
    for i, m in enumerate(blocks):
        comment = clean_comment(m.group(1))
        if not comment:
            continue
        start = m.end()
        end = blocks[i + 1].start() if i + 1 < len(blocks) else len(text)
        following = text[start:end]
        # the query = consecutive non-empty, non // lines until a blank line
        q_lines: list[str] = []
        for ln in following.splitlines():
            s = ln.strip()
            if not s:
                if q_lines:
                    break
                continue
            if s.startswith("//"):
                continue
            q_lines.append(s)
        query = norm_tctl(" ".join(q_lines))
        if query:
            pairs.append((comment, query))
    return pairs


def parse_xml_queries(path: pathlib.Path) -> list[tuple[str, str]]:
    """Parse <query><formula/><comment/></query> blocks from a UPPAAL .xml model."""
    pairs: list[tuple[str, str]] = []
    try:
        root = ET.fromstring(path.read_text(encoding="utf-8", errors="replace"))
    except ET.ParseError:
        return pairs
    for q in root.iter("query"):
        formula_el = q.find("formula")
        comment_el = q.find("comment")
        if formula_el is None or comment_el is None:
            continue
        formula = norm_tctl(formula_el.text or "")
        comment = clean_comment(comment_el.text or "")
        if formula and comment:
            pairs.append((comment, formula))
    return pairs


def find_sibling_model(q_path: pathlib.Path) -> pathlib.Path | None:
    """Best matching .xml model for a .q query file in the same directory."""
    stem = q_path.stem
    d = q_path.parent
    exact = d / f"{stem}.xml"
    if exact.is_file():
        return exact
    xmls = sorted(d.glob("*.xml"))
    # prefix match either direction
    for x in xmls:
        if stem.startswith(x.stem) or x.stem.startswith(stem):
            return x
    # share the leading token (before '-' or '.')
    head = re.split(r"[-.]", stem)[0]
    for x in xmls:
        if re.split(r"[-.]", x.stem)[0] == head:
            return x
    return None


# --------------------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default="finetune-data")
    ap.add_argument("--eval-guard", default="data/items/thesis_all.jsonl")
    ap.add_argument("--out", default="data/finetuning/pairs_clean.jsonl")
    ap.add_argument("--models-out", default="data/finetuning/models")
    args = ap.parse_args()

    src = pathlib.Path(args.src)
    models_out = pathlib.Path(args.models_out)
    models_out.mkdir(parents=True, exist_ok=True)

    # ---- leakage reference: every NL / TCTL string in the EVAL set --------------------
    eval_nls: set[str] = set()
    eval_tctls: set[str] = set()
    with open(args.eval_guard, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            eval_nls.add(norm_nl(o.get("requirement_nl", "")))
            for k in ("candidate_tctl", "ground_truth_tctl"):
                if o.get(k):
                    eval_tctls.add(norm_tctl(o[k]))

    items: list[Item] = []
    seen: set[tuple[str, str]] = set()           # (norm_nl, norm_tctl) dedup
    model_cache: dict[pathlib.Path, str | None] = {}
    stats: Counter[str] = Counter()

    def model_name_for(p: pathlib.Path) -> str:
        repo = p.relative_to(src).parts[0]
        stem = re.sub(r"__+", "_", p.stem)
        return f"ftd_{repo}_{stem}".replace(" ", "_")

    def save_model(p: pathlib.Path) -> str:
        """Copy a (queries-stripped) model XML to models_out; return its model_path name."""
        if p in model_cache:
            return model_cache[p] or ""
        try:
            raw = strip_queries(p.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            model_cache[p] = None
            return ""
        name = model_name_for(p) + ".xml"
        (models_out / name).write_text(raw, encoding="utf-8")
        model_cache[p] = name
        return name

    def add_pairs(pairs, model_file: pathlib.Path | None, source_file: pathlib.Path, tag: str):
        repo = source_file.relative_to(src).parts[0]
        model_path = save_model(model_file) if model_file else ""
        mname = model_name_for(model_file) if model_file else model_name_for(source_file)
        for comment, tctl in pairs:
            nnl, ntctl = norm_nl(comment), norm_tctl(tctl)
            # ---- LEAKAGE GUARD (NL or TCTL string shared with eval set) --------------
            if nnl in eval_nls:
                stats["leak_drop_nl"] += 1
                continue
            if ntctl in eval_tctls:
                stats["leak_drop_tctl"] += 1
                continue
            if not looks_like_tctl(tctl):
                stats["drop_not_tctl"] += 1
                continue
            key = (nnl, ntctl)
            if key in seen:
                stats["dedup_drop"] += 1
                continue
            seen.add(key)
            idx = stats["kept"]
            qclass = classify(tctl)
            items.append(Item(
                id=f"ftd_{repo}_{idx:04d}",
                model_name=mname,
                model_path=model_path or f"{mname}.xml",
                requirement_nl=comment,
                candidate_tctl=tctl,
                ground_truth_tctl=tctl,
                label="correct",
                fault_type="none",
                source=f"finetune-data:{repo}",
                query_class=qclass,
                split="main",
                extra={"src_file": str(source_file.relative_to(src)), "pair_kind": tag},
            ))
            stats["kept"] += 1
            stats[f"kept_{qclass}"] += 1

    # ---- walk sources ------------------------------------------------------------------
    for p in sorted(src.rglob("*")):
        if not p.is_file():
            continue
        if _EVAL_NAME.search(str(p)):          # defence in depth
            stats["skip_eval_file"] += 1
            continue
        if p.suffix == ".q":
            add_pairs(parse_q_file(p), find_sibling_model(p), p, "q_comment")
        elif p.suffix == ".xml":
            xpairs = parse_xml_queries(p)
            if xpairs:                          # only XMLs that actually carry queries
                add_pairs(xpairs, p, p, "xml_embedded")

    write_items(items, args.out)

    # ---- report ------------------------------------------------------------------------
    by_repo = Counter(it.source for it in items)
    by_class = Counter(it.query_class for it in items)
    print("=== finetune-data pair extraction ===")
    print(f"kept pairs:        {len(items)}  -> {args.out}")
    print(f"  by source repo:  {dict(by_repo)}")
    print(f"  by query_class:  {dict(by_class)}")
    print(f"  models copied:   {sum(1 for v in model_cache.values() if v)} -> {args.models_out}")
    print("drops / guards:")
    for k in ("leak_drop_nl", "leak_drop_tctl", "drop_not_tctl", "dedup_drop",
              "skip_eval_file"):
        print(f"  {k}: {stats.get(k, 0)}")
    # hard assert: no overlap survived
    surviving_overlap = sum(
        1 for it in items
        if norm_nl(it.requirement_nl) in eval_nls or norm_tctl(it.candidate_tctl) in eval_tctls
    )
    if surviving_overlap:
        print(f"ERROR: {surviving_overlap} pairs overlap the eval set!", file=sys.stderr)
        return 1
    print("LEAKAGE GUARD: 0 surviving pairs overlap the eval set. OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
