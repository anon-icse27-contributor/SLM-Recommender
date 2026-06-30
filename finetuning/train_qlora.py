#!/usr/bin/env python3
"""QLoRA fine-tune of the judge SLM on the ChatML dataset built from finetune-data/.

Separate fine-tuning artifact (kept out of the council package: no training code there). Produces
a LoRA adapter that is layered on the existing Ollama base (`FROM qwen3.5:9b` + `ADAPTER ...`),
so the base's chat renderer/parser stay intact and only the judge behaviour is adapted.

Uses plain `transformers.Trainer` + `peft` (no trl) for robustness on bleeding-edge transformers
5.x (needed for the qwen3_5 arch). A small in-process compat shim re-exposes a couple of names
transformers 5.x dropped from its top level so peft imports cleanly — no site-packages edits.

Result-saving (never retrain from scratch):
  * checkpoints every --save-steps in OUT/checkpoints (resume with --resume)
  * final LoRA adapter + tokenizer in OUT/adapter; if present, training is SKIPPED (--force to redo)

Usage:
  python3 finetuning/train_qlora.py            # train (skips if adapter present)
  python3 finetuning/train_qlora.py --resume   # continue from last checkpoint
  python3 finetuning/train_qlora.py --force     # retrain from scratch

Base: Qwen/Qwen3.5-9B (model_type qwen3_5, image-text-to-text). We fine-tune the TEXT/causal path
only. Needs a transformers build supporting qwen3_5 + GPU + ~18 GB free disk for the base.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

# Reduce CUDA fragmentation for the large full-vocab logits upcast in the loss.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

HERE = pathlib.Path(__file__).parent.resolve()
ROOT = HERE.parent
DEFAULT_OUT = HERE / "outputs"


def log(msg: str) -> None:
    print(f"[train_qlora] {msg}", flush=True)


def _compat_shim() -> None:
    """Re-expose names transformers 5.x removed from its top level, so peft imports cleanly.
    These names are only used by peft for prefix-tuning bookkeeping we do not use."""
    import transformers
    for name, modpath in [
        ("BloomPreTrainedModel", "transformers.models.bloom.modeling_bloom"),
    ]:
        if not hasattr(transformers, name):
            obj = None
            try:
                mod = __import__(modpath, fromlist=[name])
                obj = getattr(mod, name, None)
            except Exception:
                obj = None
            if obj is None:
                obj = type(name, (), {})  # harmless placeholder
            setattr(transformers, name, obj)


def load_chatml(path: pathlib.Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", default=os.environ.get("FT_BASE", "Qwen/Qwen3.5-9B"))
    ap.add_argument("--train", default=str(ROOT / "data/finetuning/train.jsonl"))
    ap.add_argument("--val", default=str(ROOT / "data/finetuning/train_val.jsonl"))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    # 2 epochs is the measured optimum: a 2-vs-3 ablation on this dataset gave recall_incorrect
    # 0.4474 (2ep) vs 0.25 (3ep) -- the 3rd epoch overfits the 239 examples (train loss 0.05->0.02)
    # and generalization to the disjoint eval set drops. The dataset, not the epoch count, is the
    # limit (fix-plan C4/S5).
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    # T5 (raise training context) -- MEASURED CEILING on a 40GB A100. The fp32 loss-logits tensor is
    # [seq_len x 248k vocab] (~7 GiB at 7k tok), so peak memory scales with the LONGEST example:
    #   * seq 10240 / 12288 OOM outright (forward+loss);
    #   * seq 8192 with 14000-byte XML (longest ~8.0k tok) OOMs the BACKWARD pass by ~0.4 GiB once the
    #     richer highlight/alternative targets add ~200 tok per example.
    # So the dataset is exported at --max-xml-bytes 12000 (longest example ~7.0k tok), which fits seq
    # 8192 with margin and truncates no assistant target. Pushing context further needs >40GB VRAM, a
    # fused/chunked CE loss, or inference-side XML pruning (5b). Per the fix plan, context shift is
    # secondary -- the collapse was target design (E1/E2), total even on the small-XML models.
    ap.add_argument("--max-seq-len", type=int, default=8192)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--save-steps", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--merge", action="store_true",
                    help="also save a merged fp16 model to OUT/merged (large; for full GGUF export)")
    args = ap.parse_args()

    out = pathlib.Path(args.out)
    adapter_dir = out / "adapter"
    ckpt_dir = out / "checkpoints"
    out.mkdir(parents=True, exist_ok=True)

    if adapter_dir.exists() and any(adapter_dir.iterdir()) and not args.force and not args.resume:
        log(f"adapter already present at {adapter_dir} -> SKIP (--force to retrain, --resume to continue).")
        return 0

    _compat_shim()
    try:
        import torch
        from datasets import Dataset
        from transformers import (AutoTokenizer, BitsAndBytesConfig, Trainer,
                                  TrainingArguments, DataCollatorForLanguageModeling)
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    except Exception as e:  # noqa: BLE001
        log(f"ERROR importing the fine-tuning stack: {e}")
        log("Install it first:  bash finetuning/setup_env.sh")
        return 2

    import transformers as _tf
    torch.manual_seed(args.seed)
    log(f"transformers={_tf.__version__}  base={args.base}  cuda={torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        log("WARNING: CUDA not available — QLoRA on 9B will be impractically slow.")

    tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # --- tokenize ChatML via the chat template; full-sequence causal LM loss -------------
    def tokenize_rows(rows: list[dict]) -> "Dataset":
        ids = []
        for r in rows:
            text = tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False)
            enc = tok(text, truncation=True, max_length=args.max_seq_len)
            ids.append(enc["input_ids"])
        return Dataset.from_dict({"input_ids": ids,
                                  "attention_mask": [[1] * len(x) for x in ids]})

    train_ds = tokenize_rows(load_chatml(pathlib.Path(args.train)))
    val_ds = tokenize_rows(load_chatml(pathlib.Path(args.val)))
    log(f"train={len(train_ds)}  val={len(val_ds)}")

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_use_double_quant=True)

    # TEXT-ONLY: prefer the causal head; fall back to the multimodal head (LoRA still targets
    # the text projection layers by name).
    model = None
    load_kw = dict(quantization_config=bnb, device_map="auto",
                   dtype=torch.bfloat16, trust_remote_code=True)
    for cls_name in ("AutoModelForCausalLM", "AutoModelForImageTextToText"):
        cls = getattr(_tf, cls_name, None)
        if cls is None:
            continue
        try:
            model = cls.from_pretrained(args.base, **load_kw)
            log(f"loaded base via {cls_name}")
            break
        except Exception as e:  # noqa: BLE001
            log(f"{cls_name}.from_pretrained failed: {str(e)[:160]}")
    if model is None:
        log("ERROR: could not load the base with any AutoModel class (qwen3_5 unsupported?).")
        return 2

    model.config.use_cache = False
    # Gradient checkpointing MUST be wired explicitly for PEFT+4-bit, else activations for the
    # 9B model balloon (~20 GB) and the large-vocab loss OOMs. use_reentrant=False + input grads.
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False})
    lora = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05, bias="none",
                      task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.print_trainable_parameters()

    targs = TrainingArguments(
        output_dir=str(ckpt_dir), num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch, gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr, lr_scheduler_type="cosine", warmup_ratio=0.03,
        logging_steps=5, save_steps=args.save_steps, save_total_limit=3,
        # In-loop eval is OFF: the Trainer eval-loop gathers full logits over the 248k vocab and
        # OOMs (that was the deterministic step-25 = eval_steps crash). Validate after training.
        eval_strategy="no", per_device_eval_batch_size=1, prediction_loss_only=True, bf16=True,
        optim="paged_adamw_8bit", seed=args.seed, report_to="none",
        gradient_checkpointing=False,  # enabled directly on the model above (avoids double-enable no-op)
    )
    collator = DataCollatorForLanguageModeling(tokenizer=tok, mlm=False)
    trainer = Trainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=collator)

    log("starting training ...")
    trainer.train(resume_from_checkpoint=args.resume)

    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    tok.save_pretrained(str(adapter_dir))
    log(f"saved LoRA adapter + tokenizer -> {adapter_dir}")

    if args.merge:
        merged = out / "merged"
        log(f"merging adapter into fp16 -> {merged} ...")
        model.merge_and_unload().save_pretrained(str(merged), safe_serialization=True)
        tok.save_pretrained(str(merged))

    log("DONE. Next: bash finetuning/build_ollama_model.sh")
    return 0


if __name__ == "__main__":
    sys.exit(main())
