#!/usr/bin/env python3
"""Merge the trained LoRA adapter into the base model and save a standalone fp16 model.

Needed because Ollama 0.24's qwen3.5 engine does not yet implement runtime LoRA adapters
("loras are not yet implemented"). So instead of FROM base + ADAPTER, we merge -> convert the
merged model to a single GGUF -> ollama create. The merged HF model lands in OUT/merged.

Usage:  python3 finetuning/merge_and_export.py        (skips if OUT/merged exists; --force to redo)
"""

from __future__ import annotations

import argparse
import os
import pathlib
import sys

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
HERE = pathlib.Path(__file__).parent.resolve()
ROOT = HERE.parent


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", default=os.environ.get("FT_BASE", "Qwen/Qwen3.5-9B"))
    ap.add_argument("--adapter", default=str(HERE / "outputs/adapter"))
    ap.add_argument("--out", default=str(HERE / "outputs/merged"))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out = pathlib.Path(args.out)
    if out.exists() and any(out.iterdir()) and not args.force:
        print(f"[merge] {out} already exists -> SKIP (--force to redo)")
        return 0

    # compat shim (transformers 5.x dropped this top-level name peft imports)
    import transformers
    if not hasattr(transformers, "BloomPreTrainedModel"):
        try:
            from transformers.models.bloom.modeling_bloom import BloomPreTrainedModel as _B
        except Exception:
            _B = type("BloomPreTrainedModel", (), {})
        transformers.BloomPreTrainedModel = _B

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel

    print(f"[merge] loading base {args.base} in bf16 ...")
    base = AutoModelForCausalLM.from_pretrained(
        args.base, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
    print(f"[merge] applying adapter {args.adapter} ...")
    model = PeftModel.from_pretrained(base, args.adapter)
    print("[merge] merge_and_unload ...")
    model = model.merge_and_unload()
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out), safe_serialization=True)
    AutoTokenizer.from_pretrained(args.base, trust_remote_code=True).save_pretrained(str(out))
    print(f"[merge] saved merged fp16 model -> {out}")
    print("[merge] next: convert to GGUF + ollama create (build_ollama_model.sh handles this).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
