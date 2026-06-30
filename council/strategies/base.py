"""Strategy protocol, shared config, and robust Verdict parsing.

Every strategy turns LLM output into the mandatory ``Verdict`` schema. Parse failures get one
retry, then a conservative fallback (``incorrect`` / confidence 0.0) plus a log entry -- a
single bad response must never crash a multi-hour run.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Protocol

from ..data import (
    HIGHLIGHT_POLARITIES,
    HIGHLIGHT_SOURCES,
    Alternative,
    Highlight,
    Item,
    Verdict,
    read_model_xml,
)
from ..llm import ChatFn, Message, extract_json

log = logging.getLogger("council.strategy")

_VERDICTS = {"correct", "incorrect"}


@dataclass
class StrategyConfig:
    model: str
    temperature: float = 0.1
    seed: int = 0
    models_dir: str = "data/models"
    max_model_xml_bytes: int = 100_000
    n_agents: int = 3            # round_robin / game_market
    retries: int = 1
    debias_prompt: bool = False  # single_open ablation: drop fault-type hints from the prompt
    extra: dict = field(default_factory=dict)


class Strategy(Protocol):
    name: str

    def judge(self, item: Item) -> Verdict: ...


def _clamp01(x, default: float = 0.5) -> float:
    try:
        f = float(x)
    except (TypeError, ValueError):
        return default
    return max(0.0, min(1.0, f))


def _parse_verdict_token(value: str) -> str | None:
    """Tolerant: extract the verdict from values like 'Correct.', 'INCORRECT (bound wrong)'.
    Checks 'incorrect' first because it contains the substring 'correct'."""
    v = value.strip().lower()
    if "incorrect" in v:
        return "incorrect"
    if "correct" in v:
        return "correct"
    return None


def _parse_confidence(obj: dict) -> tuple[float, bool]:
    """Return (confidence, defaulted). ``defaulted`` is True when no usable numeric
    confidence/stake was reported -- so calibration can exclude fabricated 0.5s."""
    raw = obj.get("confidence", obj.get("stake", None))
    try:
        return max(0.0, min(1.0, float(raw))), False
    except (TypeError, ValueError):
        return 0.5, True


def _parse_alternatives(obj: dict, limit: int = 3) -> list[Alternative]:
    """Recommender list: up to ``limit`` corrected queries, best first, each with a reason.
    Tolerates list-of-strings and the ``query``/``correction`` aliases for the TCTL field."""
    raw = obj.get("alternatives")
    if not isinstance(raw, list):
        return []
    out: list[Alternative] = []
    for entry in raw:
        if isinstance(entry, dict):
            tctl = str(entry.get("tctl") or entry.get("query")
                       or entry.get("correction") or "").strip()
            reason = str(entry.get("reason", ""))[:500]
        elif isinstance(entry, str):
            tctl, reason = entry.strip(), ""
        else:
            continue
        if tctl:
            out.append(Alternative(tctl, reason))
        if len(out) >= limit:
            break
    return out


def _parse_highlights(obj: dict, limit: int = 12) -> list[Highlight]:
    """Evidence spans the model cited verbatim. Unknown source/polarity fall back to the
    conservative defaults (``candidate_tctl`` / ``suspect``); empty quotes are dropped.
    Offsets stay -1 here -- they are resolved later against the item text (run.py)."""
    raw = obj.get("highlights")
    if not isinstance(raw, list):
        return []
    out: list[Highlight] = []
    for entry in raw:
        if isinstance(entry, dict):
            quote = str(entry.get("quote") or entry.get("text") or "").strip()
            source = entry.get("source")
            polarity = entry.get("polarity")
            reason = str(entry.get("reason", ""))[:500]
        elif isinstance(entry, str):
            quote, source, polarity, reason = entry.strip(), None, None, ""
        else:
            continue
        if not quote:
            continue
        if source not in HIGHLIGHT_SOURCES:
            source = "candidate_tctl"
        if polarity not in HIGHLIGHT_POLARITIES:
            polarity = "suspect"
        out.append(Highlight(source=source, quote=quote, polarity=polarity, reason=reason))
        if len(out) >= limit:
            break
    return out


def parse_verdict(text: str, *, item_id: str = "") -> Verdict | None:
    """Parse an LLM response into a Verdict, or None if it cannot be parsed.

    Accepts ``confidence`` or ``stake`` for the confidence field and tolerates cosmetic
    verdict variants. ``alternatives`` (recommender list) and ``highlights`` (evidence spans)
    are parsed when present; ``correction`` is kept in sync with the best alternative (falling
    back to a legacy single ``correction`` field), and only for ``incorrect`` verdicts. When
    the confidence was missing/non-numeric, ``raw["_confidence_defaulted"]`` is set so eval can
    keep the fabricated 0.5 out of the calibration numbers.
    """
    obj = extract_json(text)
    tag = f" [item={item_id}]" if item_id else ""
    if not isinstance(obj, dict):
        log.warning("parse_verdict%s: no JSON object found in output", tag)
        return None
    if "verdict" not in obj:
        log.warning("parse_verdict%s: JSON found but missing 'verdict' key; keys=%s",
                    tag, list(obj.keys()))
        return None
    verdict = _parse_verdict_token(str(obj.get("verdict", "")))
    if verdict is None:
        log.warning("parse_verdict%s: unrecognised verdict value %r", tag, obj.get("verdict"))
        return None
    conf, defaulted = _parse_confidence(obj)

    # Always parse a recommendation: 3 corrected queries for "incorrect", 1 alternative valid
    # reading for "correct" (NL is rarely perfectly formalizable -> show one other faithful form).
    alternatives = _parse_alternatives(obj, limit=3 if verdict == "incorrect" else 1)
    # Coerce a legacy ``correction`` to ``str | None`` like every other field (a model may emit
    # a list/dict now that the schema invites multiple fixes); a non-string must never reach the
    # mergers/eval and crash a run.
    legacy_correction = obj.get("correction")
    if isinstance(legacy_correction, list):
        legacy_correction = next((x for x in legacy_correction if isinstance(x, str) and x.strip()),
                                 None)
    if not isinstance(legacy_correction, str):
        legacy_correction = None
    else:
        legacy_correction = legacy_correction.strip() or None
    if verdict == "incorrect":
        correction = alternatives[0].tctl if alternatives else legacy_correction
    else:
        correction = None   # a correct verdict's alternatives are readings, not a fix

    highlights = _parse_highlights(obj)
    rationale = str(obj.get("rationale", ""))[:1000]
    raw = dict(obj)
    raw.setdefault("_text", text)
    if defaulted:
        raw["_confidence_defaulted"] = True
    return Verdict(
        verdict=verdict,
        confidence=conf,
        correction=correction,
        rationale=rationale,
        raw=raw,
        highlights=highlights,
        alternatives=alternatives,
    )


def _ws_norm(s: str) -> str:
    return " ".join((s or "").split())


def merge_highlights(verdicts, limit: int = 8) -> list[Highlight]:
    """Union of evidence spans across agents, deduped by (source, normalized quote, polarity).
    Input order is preserved (callers pass confidence-/stake-sorted winners first)."""
    out: list[Highlight] = []
    seen: set = set()
    for v in verdicts:
        for h in v.highlights:
            # Case-sensitive: TCTL/UPPAAL identifiers are (constant CS vs location cs), and the
            # surviving quote must still resolve verbatim against the source text.
            key = (h.source, _ws_norm(h.quote), h.polarity)
            if key in seen:
                continue
            seen.add(key)
            out.append(h)
            if len(out) >= limit:
                return out
    return out


def merge_alternatives(verdicts, limit: int = 3) -> list[Alternative]:
    """Collect up to ``limit`` distinct corrected queries across agents (best first). Agents
    that only carry a legacy ``correction`` contribute it as a single alternative. Deduped by
    whitespace-insensitive TCTL."""
    out: list[Alternative] = []
    seen: set = set()
    for v in verdicts:
        alts = list(v.alternatives)
        if not alts and v.correction:
            alts = [Alternative(v.correction.strip(), _ws_norm(v.rationale)[:200])]
        for a in alts:
            key = "".join(a.tctl.split())
            if not key or key in seen:
                continue
            seen.add(key)
            out.append(a)
            if len(out) >= limit:
                return out
    return out


class BaseStrategy:
    """Shared plumbing. Subclasses implement ``judge`` and set ``name``."""

    name: str = "base"

    def __init__(self, cfg: StrategyConfig, chat_fn: ChatFn):
        self.cfg = cfg
        self.chat = chat_fn

    # -- helpers ----------------------------------------------------------
    def read_xml(self, item: Item) -> str:
        return read_model_xml(item, self.cfg.models_dir, self.cfg.max_model_xml_bytes)

    def complete(self, messages: list[Message], seed: int) -> str:
        return self.chat(messages, temperature=self.cfg.temperature, seed=seed)

    def fallback(self, reason: str, raw: dict | None = None) -> Verdict:
        r = dict(raw or {})
        r["_fallback"] = reason
        log.warning("verdict fallback (%s) in strategy %s", reason, self.name)
        return Verdict("incorrect", 0.0, None, f"fallback:{reason}", raw=r)

    def judge_call(self, messages: list[Message], seed: int, *,
                   item_id: str = "") -> Verdict:
        """One verdict-producing call with retry-on-unparseable then conservative fallback."""
        text = ""
        for attempt in range(self.cfg.retries + 1):
            text = self.complete(messages, seed + 1000 * attempt)
            v = parse_verdict(text, item_id=item_id)
            if v is not None:
                return v
            preview = text[:600].replace("\n", " ") if text else "<empty>"
            log.warning("unparseable verdict (attempt %d) in %s%s | output: %s%s",
                        attempt + 1, self.name,
                        f" [item={item_id}]" if item_id else "",
                        preview, " …" if len(text) > 600 else "")
        return self.fallback("parse_failure", {"_text": text})
