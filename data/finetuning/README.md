# Fine-tuning dataset (DATA CARD)

Trains the SLM behind the **`finetuned`** configuration — a single-agent judge that reads
`NL requirement + (truncated) model XML + candidate TCTL` and emits the Verdict JSON. The councils
and `single` use the base model unchanged. Rebuild deterministically with `make finetune-dataset`.
Generated files are git-ignored except `nl_paraphrases.jsonl` (frozen German counterparts).

## Sources (`finetune-data/`, disjoint from the eval)

| Folder | Source | License |
|---|---|---|
| `monitaal/` | [DEIS-Tools/MoniTAal](https://github.com/DEIS-Tools/MoniTAal) | GPL-3.0 (see `finetune-data/monitaal/COPYING`) |
| `gedcb/` | [aashaypalliwar/gedcb-uppaal-models](https://github.com/aashaypalliwar/gedcb-uppaal-models) | MIT (see `finetune-data/gedcb/LICENSE`) |
| `local_examples/` | authored for this artifact | own work |

## Pipeline (`make finetune-dataset`)

1. `scripts/extract_finetune_pairs.py` → `pairs_clean.jsonl` (NL→TCTL pairs + model XMLs,
   leakage-filtered against `data/items/thesis_all.jsonl`).
2. `scripts/build_finetune_corpus.py` → adds a frozen German counterpart of each requirement (model
   + TCTL unchanged → label preserved), then injects deterministic faults → `corpus_all.jsonl`.
3. `scripts/export_finetuning_dataset.py` → `train.jsonl` + `train_val.jsonl`, ChatML using the exact
   inference prompts, balanced (incorrect ≤ 1.5× correct) and group-split.

**No train/test leakage.** The export hard-aborts if any training requirement (NL) or TCTL string
overlaps `data/items/thesis_all.jsonl`; the split is by `group`, so an item, its German counterpart,
and their faults never straddle train/val. Targets are input-grounded (reasoning then JSON), built
deterministically with no LLM teacher; a hard guard aborts on any leak of the fault type, mutation, or
ground-truth query into the target prose.

## Train and wire in

1. `python3 finetuning/train_qlora.py --epochs 2 --force` — QLoRA (`--max-seq-len 8192`).
2. `bash finetuning/build_ollama_model.sh` — merge adapter at the GGUF level → Q4_K_M.
3. `bash finetuning/serve_finetuned.sh` — llama-server on :8000.
4. `make run-finetuned-thesis && make metrics-thesis` — full eval.
