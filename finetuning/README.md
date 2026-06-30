# `finetuning/` — QLoRA fine-tune of the judge SLM

Separate artifact (deliberately kept out of the `council/` package — no fine-tuning code lives there). It trains
a **LoRA adapter** on the ChatML dataset in `data/finetuning/` and layers it on the existing
Ollama base so the council can use it as the `finetuned` strategy.

## STATUS (2026-06-05)

- **Recall fix prepared (retrain pending).** The first fine-tune collapsed recall (it missed 22
  of 76 faults) because it was trained on bare-JSON targets and stopped reasoning. The dataset is
  now regenerated with **reason-then-verdict targets** (default in the exporter), which restores
  the checking behaviour. Same data basis and balance, max length 1875 tokens so the `max_seq_len`
  2048 training profile is unchanged. To apply it, retrain after the current run with
  `python3 finetuning/train_qlora.py --force` then `make finetune-ollama` (uses GPU, so not now).
- **First training: DONE.** QLoRA adapter trained on the 239/28 ChatML set, 3 epochs, loss
  0.28→0.02. Saved at `outputs/adapter/` (reusable; `train_qlora.py` skips unless `--force`).
- **Merged model: DONE.** Adapter merged into the base and quantized to **Q4_K_M** (same quant
  as the base → fair single-vs-finetuned comparison): `outputs/gguf/slm-council-ft-q4_k_m.gguf`
  (5.8 GB). Runs in **llama.cpp**.
- **Serving: SOLVED via llama.cpp `llama-server` (not Ollama).** This Ollama build can't serve
  the qwen3.5 arch at all: (1) its qwen3.5 engine has no runtime LoRA ("loras are not yet
  implemented"), and (2) its llama.cpp engine lacks qwen3.5/qwen35 support (Ollama PR #14134
  unmerged) so it rejects llama.cpp-converted GGUFs (`layer N missing attn_qkv/attn_gate`).
  vLLM supports Qwen3.5 but its LoRA path for this arch is buggy and it's a heavy install.
  **So the merged Q4_K_M GGUF is served by `llama-server` (CUDA, OpenAI-compatible):**
  ```bash
  bash finetuning/serve_finetuned.sh        # serves :8000, OpenAI /v1
  ```
  The council's `finetuned_thesis.yaml` uses `backend: openai` + `base_url: …/v1` and talks to
  it; `run_all_thesis.sh` checks the endpoint and runs `finetuned` when it's up (else skips).
  Verified end-to-end: correct items → "correct", faults → "incorrect". Same Q4_K_M quant as the
  Ollama base → fair single-vs-finetuned comparison. (If Ollama later adds qwen3.5 GGUF support,
  `make finetune-ollama` + reverting the config's backend to Ollama is an alternative.)

## Approach (text-only, GGUF-level merge)

`qwen3.5` is `model_type: qwen3_5` (image-text-to-text, hybrid attention). We fine-tune the
TEXT/causal path only (loaded via `AutoModelForCausalLM`, no vision tower). On a host with only
~15 GB RAM (< the 18 GB needed to merge an fp16 9B in Python), we merge at the **GGUF level** with
llama.cpp's `export-lora`, then quantize to Q4_K_M — see `build_ollama_model.sh`.

## Run it

```bash
bash finetuning/setup_env.sh                 # install peft/trl/bnb/datasets + upgrade transformers
python3 finetuning/train_qlora.py            # QLoRA -> outputs/adapter  (skips if already trained)
bash finetuning/build_ollama_model.sh        # adapter -> GGUF -> ollama create slm-council-ft
make run-finetuned-thesis                    # evaluate the real fine-tuned judge
```

Or in one go: `make finetune-train && make finetune-ollama`.

## Results are saved (no retrain from scratch)

- `outputs/checkpoints/` — periodic checkpoints; `python3 finetuning/train_qlora.py --resume`.
- `outputs/adapter/` — final LoRA adapter + tokenizer. If present, `train_qlora.py` **skips**
  (re-train only with `--force`).
- `outputs/gguf/slm-council-ft-lora.gguf` — the Ollama-loadable adapter.
- The Ollama model `slm-council-ft` persists in `~/.ollama` once created.

`outputs/` is git-ignored (large, regenerable). Back up `outputs/adapter/` to keep the trained
weights without retraining.

## Requirements / notes

- GPU (A100-40GB is plenty for QLoRA 4-bit on 9B). ~18 GB free disk for the base download.
- **Environment chain (diagnosed 2026-06-05 — the gating issue):** `qwen3_5` exists only in
  `transformers >= 5.x`, which requires **`torch >= 2.7`** (`torch.float8_e8m0fnu`), `Pillow >=
  9.1`, and `peft`/`trl` from **git** (PyPI releases don't import under transformers 5 yet).
  A pinned **torch 2.5.1 + CUDA 12.4** build will not satisfy this: torch 2.7 ships cu126/cu128
  wheels and upgrading on a mismatched CUDA/driver stack risks breaking the GPU. Run on a host
  with `torch >= 2.7` matching its
  driver, or upgrade torch here first (reversible; user-site; does not affect Ollama, which uses
  its own bundled runtime):
  `pip install --user -U torch --index-url https://download.pytorch.org/whl/cu126`
  then `bash finetuning/setup_env.sh`. `train_qlora.py` includes an in-process compat shim, so
  no site-packages edits are needed.
- **Fallback** if Ollama rejects the LoRA adapter for `qwen3_5`: train with `--merge` to get a
  full fp16 model in `outputs/merged`, convert it with `llama.cpp/convert_hf_to_gguf.py`, and
  `ollama create` from that GGUF (you must then replicate the base `TEMPLATE`/`RENDERER` — see
  `ollama show --modelfile qwen3.5:9b`).
- Dataset provenance, leakage guarantees and class balance: see `../data/finetuning/README.md`.
  `train ∩ thesis-eval = ∅` is enforced when the dataset is built (`make finetune-dataset`).
