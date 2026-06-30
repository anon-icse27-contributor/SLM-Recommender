"""Runner: one YAML config -> iterate items -> results/<name>_<ts>.json.

The config is copied verbatim into the result file together with the git commit (or "no-git")
and the seed, so every run is reproducible. A single failing item never kills the run -- it
gets a conservative error verdict and the loop continues.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

from .data import Item, Verdict, load_items, read_model_xml, resolve_highlight_offsets
from .eval import _degeneracy, compute_metrics, records_from_results
from .llm import make_chat
from .strategies import StrategyConfig, make_strategy

log = logging.getLogger("council.run")


def load_config(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def build_strategy_config(cfg: dict) -> StrategyConfig:
    return StrategyConfig(
        model=cfg["model"],
        temperature=cfg.get("temperature", 0.1),
        seed=cfg.get("seed", 0),
        models_dir=cfg.get("models_dir", "data/models"),
        max_model_xml_bytes=cfg.get("max_model_xml_bytes", 100_000),
        n_agents=cfg.get("n_agents", 3),
        retries=cfg.get("retries", 1),
        debias_prompt=cfg.get("debias_prompt", False),
        extra=cfg.get("extra", {}),       # strategy-specific knobs (e.g. cascade escalate_*)
    )


def load_items_multi(paths: list[str]) -> list[Item]:
    """Load and concatenate several item files, dedup by id (first wins), sorted by id.
    Duplicates are warned about (not silently dropped) so data errors stay visible."""
    seen: dict[str, str] = {}
    items, dropped = [], 0
    for p in paths:
        for it in load_items(p):
            if it.id in seen:
                dropped += 1
                log.warning("duplicate id %s in %s (kept first from %s)", it.id, p, seen[it.id])
                continue
            seen[it.id] = str(p)
            items.append(it)
    if dropped:
        log.info("dropped %d duplicate-id item(s)", dropped)
    items.sort(key=lambda it: it.id)
    return items


def get_commit() -> str:
    """Commit recorded in every result for reproducibility. Prefers the GIT_COMMIT
    env var -- the Docker runner is a slim image with no git binary and no mounted .git, so the
    host injects it (see docker-compose.yml). Falls back to a live ``git`` call, then 'no-git'.
    A '-dirty' suffix marks an uncommitted working tree."""
    env = os.environ.get("GIT_COMMIT", "").strip()
    if env:
        return env
    try:
        head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"], stderr=subprocess.DEVNULL, text=True).strip()
        return head + ("-dirty" if dirty else "")
    except Exception:
        return "no-git"


def estimate_overflows(cfg: dict, items: list[Item]) -> list[str]:
    """Pre-run sanity check ('fail loudly at load'): ids of items whose prompt
    (model XML + requirement + candidate + ~scaffold) likely exceeds num_ctx and would be
    silently truncated by Ollama. ~4 chars/token heuristic with 10% headroom for the generated
    verdict. With num_ctx sized to the corpus this should be empty -- it just makes a future
    silent truncation visible before a multi-hour run."""
    num_ctx = cfg.get("num_ctx")
    if not num_ctx:
        return []
    budget = int(num_ctx * 4 * 0.9)
    models_dir = cfg.get("models_dir", "data/models")
    max_bytes = cfg.get("max_model_xml_bytes", 100_000)
    scaffold = 3600  # system role + analysis steps + JSON schema, in characters
    over = []
    for it in items:
        approx = (scaffold + len(read_model_xml(it, models_dir, max_bytes))
                  + len(it.requirement_nl) + len(it.candidate_tctl))
        if approx > budget:
            over.append(it.id)
    return over


def run_experiment(cfg: dict, items: list[Item], chat_fn, *, commit: str = "no-git",
                   timestamp: str = "", cli: dict | None = None, log_every: int = 25) -> dict:
    scfg = build_strategy_config(cfg)
    strategy = make_strategy(cfg.get("strategy", "single"), scfg, chat_fn)
    models_dir = cfg.get("models_dir", "data/models")
    max_bytes = cfg.get("max_model_xml_bytes", 100_000)

    results = []
    for i, item in enumerate(items):
        t0 = time.monotonic()
        try:
            v = strategy.judge(item)
        except Exception as e:                       # noqa: BLE001 - never crash a long run
            log.exception("error judging %s", item.id)
            v = Verdict("incorrect", 0.0, None, f"error:{type(e).__name__}",
                        raw={"_error": repr(e)})
        elapsed_s = round(time.monotonic() - t0, 3)  # wall-clock cost per item, logged so the
        #                                              s/item Pareto rebuilds from the artifact
        # Resolve highlight quote -> char offsets against the source text. The XML is only read
        # when a highlight actually points at the model (the common case targets tctl/nl).
        if v.highlights:
            needs_xml = any(h.source == "model_xml" for h in v.highlights)
            xml = read_model_xml(item, models_dir, max_bytes) if needs_xml else ""
            resolve_highlight_offsets(v, item, xml)
        results.append({
            "id": item.id,
            "label": item.label,
            "fault_type": item.fault_type,
            "model_name": item.model_name,
            "split": item.split,
            "requirement_nl": item.requirement_nl,
            "candidate_tctl": item.candidate_tctl,
            "ground_truth_tctl": item.ground_truth_tctl,
            "verdict": v.to_dict(),
            "elapsed_s": elapsed_s,
        })
        hit = (v.verdict == item.label)
        marker = "✓" if hit else "✗"
        short_id = item.id[-28:] if len(item.id) > 28 else item.id
        log.info("[%3d/%d] %-28s  %s→%s  conf=%.2f  %s",
                 i + 1, len(items), short_id,
                 item.label[0].upper(), v.verdict[0].upper(),
                 v.confidence, marker)
        if (i + 1) % log_every == 0 and log_every > 1:
            log.info("--- %d/%d done ---", i + 1, len(items))

    fingerprint = hashlib.sha256(
        "\n".join(it.id for it in items).encode("utf-8")).hexdigest()[:12]
    return {
        "name": cfg.get("name", cfg.get("strategy", "run")),
        "strategy": cfg.get("strategy", "single"),
        "model": cfg.get("model"),
        "seed": cfg.get("seed", 0),
        "temperature": cfg.get("temperature", 0.1),
        "commit": commit,
        "timestamp": timestamp,
        "cli": cli or {},                       # CLI overrides (e.g. --limit) for reproducibility
        "items_fingerprint": fingerprint,       # hash of the exact judged item-id set
        "config": cfg,
        "n_items": len(items),
        "results": results,
    }


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        datefmt="%H:%M:%S")
    ap = argparse.ArgumentParser(description="Run one council configuration over an item set.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--limit", type=int, default=None, help="judge only the first N items (smoke)")
    ap.add_argument("--eval", action="store_true", help="also write metrics next to the result")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    item_paths = cfg["items"] if isinstance(cfg["items"], list) else [cfg["items"]]
    items = load_items_multi(item_paths)
    if args.limit:
        items = items[:args.limit]

    over = estimate_overflows(cfg, items)
    if over:
        log.warning("context budget: %d/%d item(s) may exceed num_ctx=%s and be silently "
                    "truncated by Ollama (raise num_ctx or lower max_model_xml_bytes); e.g. %s",
                    len(over), len(items), cfg.get("num_ctx"), over[:5])

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    client = make_chat(cfg)
    log.info("running '%s' (%s, model=%s) over %d items",
             cfg.get("name"), cfg.get("strategy"), cfg.get("model"), len(items))

    result = run_experiment(cfg, items, client.chat, commit=get_commit(), timestamp=ts,
                            cli={"limit": args.limit, "out_dir": args.out_dir})

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{result['name']}_{ts}.json"
    suffix = 2
    while out_path.exists():                 # never clobber a same-second run
        out_path = out_dir / f"{result['name']}_{ts}-{suffix}.json"
        suffix += 1
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("wrote %s", out_path)

    # Degeneracy guard: warn loudly if the model recited one memorized output
    # instead of judging -- the finetuned-collapse signature. Cheap; runs regardless of --eval.
    recs = records_from_results(result)
    deg = _degeneracy(recs)
    if deg["is_degenerate"]:
        log.warning(
            "DEGENERATE OUTPUT: verdict '%s' covers %.0f%% of items; %d distinct rationale(s); "
            "%d distinct confidence value(s). The model may be reciting a memorized template "
            "instead of judging.",
            deg["top_verdict"], deg["top_verdict_share"] * 100,
            deg["distinct_rationales"], deg["distinct_confidence"])

    if args.eval:
        metrics = compute_metrics(recs)
        out_path.with_name(out_path.stem + ".metrics.json").write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
        o, rob = metrics["overall"], metrics["robustness"]
        log.info("metrics: acc=%s recall_incorrect=%s f1=%s (fallback_rate=%s)",
                 o["accuracy"], o["recall_incorrect"], o["f1_incorrect"], rob["fallback_rate"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
