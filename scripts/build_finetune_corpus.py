#!/usr/bin/env python3
"""Build the augmented fine-tuning corpus: clean base (finetune-data pairs)
x {original EN, frozen German counterpart} -> fault injection -> corpus_all.

Cross-lingual augmentation: the thesis eval is GERMAN but the finetune corpus was English-only,
so the finetuned judge faced a train(EN)/test(DE) language gap. We add a faithful German
counterpart of every requirement (model + TCTL unchanged, so a meaning-preserving translation
keeps the label). Paraphrases are FROZEN in data/finetuning/nl_paraphrases.jsonl (generated once)
so the pipeline stays deterministic/reproducible.

Grouping: an original, its German counterpart, and all faults derived from both carry the SAME
``group`` (the original clean id). export_finetuning_dataset.py splits train/val by ``group``, so
a query and its translation/faults never straddle the split (no within-item leakage).

In : data/finetuning/pairs_clean.jsonl, data/finetuning/nl_paraphrases.jsonl
Out: data/finetuning/corpus_clean.jsonl (correct base, EN+DE), data/finetuning/corpus_all.jsonl
"""
from __future__ import annotations

import json
import pathlib
import sys
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from council.data import Item, write_items  # noqa: E402
from council.faultgen import generate_faults  # noqa: E402
MODELS_DIR = ROOT / "data/finetuning/models"


def _load_jsonl(path: pathlib.Path) -> list[dict]:
    return [json.loads(l) for l in path.open(encoding="utf-8")
            if l.strip() and not l.startswith("#")]


def main() -> int:
    base = _load_jsonl(ROOT / "data/finetuning/pairs_clean.jsonl")
    para = {p["id"]: p for p in _load_jsonl(ROOT / "data/finetuning/nl_paraphrases.jsonl")}

    clean: list[Item] = []
    n_de = 0
    for o in base:
        gid = o["id"]
        o = dict(o); o["group"] = gid                       # group key for the split
        clean.append(Item.from_dict(o))
        p = para.get(gid)
        if p and p.get("requirement_nl_de", "").strip():
            de = dict(o)
            de["id"] = f"{gid}~de"
            de["requirement_nl"] = p["requirement_nl_de"].strip()
            de["source"] = f"{o.get('source', 'unknown')}:para_de"
            de["group"] = gid
            clean.append(Item.from_dict(de))
            n_de += 1

    faults, stats = generate_faults(clean, models_dir=str(MODELS_DIR))
    all_items = sorted(clean + faults, key=lambda it: it.id)

    write_items(clean, ROOT / "data/finetuning/corpus_clean.jsonl")
    write_items(all_items, ROOT / "data/finetuning/corpus_all.jsonl")

    lbl = Counter(it.label for it in all_items)
    print("=== augmented fine-tuning corpus ===")
    print(f"clean base: {len(base)} EN  +  {n_de} DE counterparts  =  {len(clean)} correct")
    print(f"faults: {len(faults)}   (avg {len(faults) / max(1, len(clean)):.2f}/clean)")
    print(f"corpus_all: {len(all_items)}  labels={dict(lbl)}")
    print("fault types:", {k: v for k, v in sorted(stats.items())
                           if k not in ("total_faults", "clean_items", "items_without_faults")})
    print(f"items_without_faults: {stats.get('items_without_faults', 0)}")
    print("-> data/finetuning/corpus_clean.jsonl, data/finetuning/corpus_all.jsonl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
