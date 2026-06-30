"""Data contract: Item, Verdict, FaultType + JSONL load/validate + model-XML resolver.

This is the heart of the experiment. Every strategy consumes an ``Item`` and produces a
``Verdict``; every result is reproducible from the JSONL item set. New ground-truth data =
more JSONL lines with the same contract, no code change.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path


class FaultType(str, Enum):
    """Known fault types for injected ``incorrect`` items (see faultgen.py)."""

    NONE = "none"
    OPERATOR_FLIP = "operator_flip"
    BOUND_CHANGE = "bound_change"
    QUANTIFIER_SWAP = "quantifier_swap"
    PATH_QUANTIFIER_NESTING = "path_quantifier_nesting"
    NEGATION = "negation"
    SCOPE_QUANTIFIER_SWAP = "scope_quantifier_swap"
    WRONG_STATE_REFERENCE = "wrong_state_reference"
    LEADSTO_IMPLY = "leadsto_imply"
    MISSING_CONJUNCT = "missing_conjunct"
    MISSING_TIME_BOUND = "missing_time_bound"


FAULT_TYPES: tuple[str, ...] = tuple(ft.value for ft in FaultType)
LABELS: tuple[str, ...] = ("correct", "incorrect")

# Fields that have a dedicated slot on Item; everything else lands in ``extra``.
_CANONICAL = {
    "id", "model_name", "model_path", "requirement_nl", "candidate_tctl",
    "ground_truth_tctl", "label", "fault_type", "source", "query_class",
    "nl_quality", "split", "mutation",
}
_REQUIRED = (
    "id", "model_name", "model_path", "requirement_nl",
    "candidate_tctl", "ground_truth_tctl", "label",
)


@dataclass
class Item:
    """One translation to be judged.

    ``candidate_tctl`` is what the council judges. ``ground_truth_tctl`` is the reference
    for grading corrections (RQ-C) and MUST NEVER be shown to the council.
    """

    id: str
    model_name: str
    model_path: str
    requirement_nl: str
    candidate_tctl: str
    ground_truth_tctl: str
    label: str
    fault_type: str = "none"
    source: str = "unknown"
    # provenance / optional
    query_class: str = ""
    nl_quality: int | None = None
    split: str = "main"          # "main" | "control" (contamination-control held-out)
    mutation: str = ""           # faultgen: human-readable description of the change
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict) -> "Item":
        d = dict(d)
        # Accept `model_xml_path` as an alias for the data contract's `model_path` field.
        if "model_path" not in d and "model_xml_path" in d:
            d["model_path"] = d.pop("model_xml_path")

        missing = [k for k in _REQUIRED if k not in d or d[k] in (None, "")]
        if missing:
            raise ValueError(f"missing required field(s): {missing}")
        if d["label"] not in LABELS:
            raise ValueError(f"invalid label {d['label']!r} (expected one of {LABELS})")

        extra = {k: v for k, v in d.items() if k not in _CANONICAL}
        return cls(
            id=d["id"],
            model_name=d["model_name"],
            model_path=d["model_path"],
            requirement_nl=d["requirement_nl"],
            candidate_tctl=d["candidate_tctl"],
            ground_truth_tctl=d["ground_truth_tctl"],
            label=d["label"],
            fault_type=d.get("fault_type", "none"),
            source=d.get("source", "unknown"),
            query_class=d.get("query_class", ""),
            nl_quality=d.get("nl_quality"),
            split=d.get("split", "main"),
            mutation=d.get("mutation", ""),
            extra=extra,
        )

    def to_dict(self) -> dict:
        out = {
            "id": self.id,
            "model_name": self.model_name,
            "model_path": self.model_path,
            "requirement_nl": self.requirement_nl,
            "candidate_tctl": self.candidate_tctl,
            "ground_truth_tctl": self.ground_truth_tctl,
            "label": self.label,
            "fault_type": self.fault_type,
            "source": self.source,
            "query_class": self.query_class,
            "split": self.split,
        }
        if self.nl_quality is not None:
            out["nl_quality"] = self.nl_quality
        if self.mutation:
            out["mutation"] = self.mutation
        out.update(self.extra)
        return out


HIGHLIGHT_SOURCES: tuple[str, ...] = ("candidate_tctl", "requirement_nl", "model_xml")
HIGHLIGHT_POLARITIES: tuple[str, ...] = ("supports_correct", "supports_incorrect", "suspect")


@dataclass
class Highlight:
    """One decisive span the council points at: *which* text it judged on and *why*.

    The SLM quotes the span verbatim (it does not count character indices -- they are
    unreliable from a token model); ``start``/``end`` are resolved by us against the source
    text (see :func:`resolve_highlight_offsets`), and stay ``-1`` when the quote is not found.
    """

    source: str       # one of HIGHLIGHT_SOURCES
    quote: str        # verbatim substring the model cited
    polarity: str     # one of HIGHLIGHT_POLARITIES
    reason: str       # short justification
    start: int = -1   # char offset into the source text (resolved by us)
    end: int = -1

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "quote": self.quote,
            "polarity": self.polarity,
            "reason": self.reason,
            "start": self.start,
            "end": self.end,
        }


@dataclass
class Alternative:
    """One proposed corrected TCTL query plus why (DeepL-rewrite style)."""

    tctl: str
    reason: str = ""

    def to_dict(self) -> dict:
        return {"tctl": self.tctl, "reason": self.reason}


@dataclass
class Verdict:
    """The mandatory output schema every strategy must produce.

    The council ALWAYS recommends: when ``verdict == "incorrect"`` ``alternatives`` holds 3
    corrected queries (best first) and ``correction`` mirrors ``alternatives[0]``; when
    ``verdict == "correct"`` ``alternatives`` holds 1 *alternative valid reading* of the same
    requirement (NL is rarely perfectly formalizable) and ``correction`` stays ``None`` (there is
    nothing to fix). ``highlights`` is the evidence the verdict rests on.
    """

    verdict: str                 # "correct" | "incorrect"
    confidence: float            # 0..1
    correction: str | None       # proposed fix, only when verdict == "incorrect"
    rationale: str
    raw: dict = field(default_factory=dict)
    highlights: list[Highlight] = field(default_factory=list)
    alternatives: list[Alternative] = field(default_factory=list)

    def __post_init__(self) -> None:
        # Mirror the legacy single ``correction`` from the recommender list ONLY for an incorrect
        # verdict; for a correct verdict the alternatives are alternative readings, not fixes.
        if self.verdict == "incorrect" and self.alternatives and self.correction is None:
            self.correction = self.alternatives[0].tctl

    @property
    def is_incorrect(self) -> bool:
        return self.verdict == "incorrect"

    def to_dict(self) -> dict:
        return {
            "verdict": self.verdict,
            "confidence": self.confidence,
            "correction": self.correction,
            "rationale": self.rationale,
            "highlights": [h.to_dict() for h in self.highlights],
            "alternatives": [a.to_dict() for a in self.alternatives],
            "raw": self.raw,
        }


def resolve_highlight_offsets(verdict: "Verdict", item: "Item", model_xml: str = "") -> "Verdict":
    """Fill each highlight's ``start``/``end`` by locating its verbatim quote in the source
    text (first occurrence). Unfound quotes keep ``-1/-1``. Mutates and returns ``verdict``."""
    sources = {
        "candidate_tctl": item.candidate_tctl,
        "requirement_nl": item.requirement_nl,
        "model_xml": model_xml or "",
    }
    for h in verdict.highlights:
        text = sources.get(h.source, "")
        idx = text.find(h.quote) if h.quote else -1
        if idx >= 0:
            h.start, h.end = idx, idx + len(h.quote)
        else:
            h.start, h.end = -1, -1
    return verdict


# --------------------------------------------------------------------------- IO

def load_items(path: str | Path) -> list[Item]:
    """Load and validate a JSONL item file. Blank lines and ``#`` comments are skipped.

    Raises ValueError with the file:line on the first malformed entry, so a broken data
    file fails loudly at load time (not 4 hours into a run).
    """
    path = Path(path)
    items: list[Item] = []
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {e}") from e
            try:
                items.append(Item.from_dict(obj))
            except (KeyError, ValueError) as e:
                raise ValueError(f"{path}:{lineno}: {e}") from e
    return items


def write_items(items: list[Item], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it.to_dict(), ensure_ascii=False) + "\n")


# ------------------------------------------------------------------ model XML

def flatten_model_path(model_path: str) -> str:
    """Dataset stores models flattened: ``a/b/c.xml`` -> ``a__b__c.xml``."""
    return model_path.replace("/", "__").replace("\\", "__")


def resolve_model_xml(item: Item, models_dir: str | Path) -> Path | None:
    md = Path(models_dir)
    candidates = [
        md / flatten_model_path(item.model_path),
        md / item.model_path,
        Path(item.model_path),               # model_path may already be a repo-relative path
        md / f"{item.model_name}.xml",
    ]
    for c in candidates:
        if c.is_file():
            return c
    return None


def read_model_xml(item: Item, models_dir: str | Path, max_bytes: int | None = None) -> str:
    """Read the model XML for an item. Returns "" if not found.

    ``max_bytes`` is a safety net only — the committed eval sets only reference in-budget
    models, so this should rarely trigger; when it does we truncate with a clear marker.
    """
    p = resolve_model_xml(item, models_dir)
    if p is None:
        return ""
    data = p.read_text(encoding="utf-8", errors="replace")
    if max_bytes is not None and len(data.encode("utf-8")) > max_bytes:
        data = data[:max_bytes] + "\n<!-- ... model XML truncated ... -->\n"
    return data
