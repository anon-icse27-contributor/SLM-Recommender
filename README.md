# Recommending Corrections for Formal Property Specifications with Small Language Models

A main LLM translates a natural-language requirement into a UPPAAL **TCTL** query. Checking whether
that query *faithfully formalizes* the requirement is a job a model checker cannot do (it only tests a
*given* query) and today falls to a human expert. This artifact asks whether a **council of small LMs**
can replace that expert: given the requirement, the UPPAAL model, and the candidate query, it judges
**correct / incorrect** (purely textually — `verifyta` is never run) and proposes a correction. The
reference (gold) query is never shown to the judges; it is used only to score corrections.

## Configurations
All share one base model (`qwen3.5:9b`) at a fixed low temperature (0.1, `think=false`); they differ
only in *how* the judges collaborate.

| Config | Idea |
|---|---|
| `single` | one agent, one prompt, one verdict (baseline) |
| `single_hq` | the same model at Q8_0 (quantization control) |
| `round_robin` | 3 role agents deliberate sequentially, ≤2 rounds; majority of the final round |
| `game_debate` | one agent argues "correct", one "incorrect", a judge decides (competitive) |
| `game_market` | N agents each vote **and** stake a confidence; stake-weighted vote (collaborative) |
| `cascade` | `single`, escalating to `round_robin` only on low-confidence items (hybrid) |
| `finetuned` | `single` with a task-specific QLoRA adapter (served via `llama-server`) |

## Data — our expert-labeled benchmark (from the thesis)

The benchmark is grounded on **`data/items/thesis.jsonl`** — **30 expert-labelled correct** queries
(FireWire 19, Train-Gate 6, Fischer 5) from the antecedent Master's thesis: each is a requirement, the
candidate TCTL query a main LLM produced, and a **human expert's faithfulness label**. These expert
labels are the gold/correct class and the evaluation oracle. The *incorrect* class is built by seeded,
deterministic fault injection (`council/faultgen.py`) over the expert-validated correct queries, so
every fault has a known ground truth. The main eval set is therefore **158 items** (30 expert-labelled
correct + 128 fault-injected incorrect) in `data/items/thesis_all.jsonl`. Requirements are German,
prompts English (a cross-lingual condition). Adding data = more JSONL lines, same contract, no code.

## Reproduce

Needs **Ollama** (base model) + **Python 3.11+**. The eval sets and `results/` are committed.

```bash
# setup (Docker is simplest)
docker compose up -d ollama                          # GPU: add  -f docker-compose.gpu.yml
docker compose exec ollama ollama pull qwen3.5:9b
# or host Python:  pip install -e .  &&  ollama pull qwen3.5:9b  &&  export OLLAMA_HOST=http://localhost:11434

# offline sanity check (no Ollama, deterministic FakeChat)
pip install -e '.[dev]' && make test

# main benchmark (n=158)
make build-thesis-eval     # (optional) regenerate the set deterministically (seeded)
./run_all_thesis.sh        # all configs   ->  results/*_thesis_*.json
make metrics-thesis        # aggregate     ->  results/metrics_thesis.json

# out-of-corpus complex set (n=60, compound faults)
make build-complex-eval && ./run_all_complex.sh
python3 diagrams/plot_results.py   # (optional) figures, needs matplotlib
```

Each run = one YAML config (copied into its result file) + seed + commit hash → fully reproducible.
The `finetuned` config needs the QLoRA adapter (not shipped): `make finetune-dataset && make
finetune-train`, then `bash finetuning/serve_finetuned.sh` (see `finetuning/README.md`).
`run_all_thesis.sh` skips `finetuned` if that endpoint is down.

## Results

**Main benchmark — classification (n = 158).** From `results/metrics_thesis.json`. Lead metric is
**recall on `incorrect`** (missing a fault is the safety-critical error); the set is imbalanced, so
read balanced accuracy, specificity and MCC before raw accuracy.

| Config | Acc | Bal. Acc | Recall (inc) | Spec | F1 (inc) | MCC | Brier |
|---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| `single`      | 0.92 | **0.90** | 0.94 | **0.87** | 0.95 | 0.77 | 0.06 |
| `single_hq`   | 0.91 | 0.79 | 0.98 | 0.60 | 0.95 | 0.69 | 0.09 |
| `round_robin` | **0.94** | 0.86 | **0.99** | 0.73 | **0.97** | **0.81** | 0.06 |
| `game_debate` | 0.89 | 0.73 | 0.98 | 0.47 | 0.93 | 0.59 | 0.10 |
| `game_market` | **0.94** | 0.86 | **0.99** | 0.73 | **0.97** | **0.81** | **0.04** |
| `cascade`     | **0.94** | 0.88 | 0.98 | 0.77 | 0.97 | 0.81 | 0.06 |
| `finetuned`   | 0.66 | 0.57 | 0.71 | 0.43 | 0.77 | 0.12 | 0.28 |

**Correction quality (n = 158).** *Top-1* = first suggestion equals the reference; *Best-of-K* = best
of ≤3 (oracle bound); *Localization* = a "suspicious" highlight hits the mutated token.

| Config | Exact Top-1 | Best-of-K | Fault localization |
|---|:--:|:--:|:--:|
| `single`      | 0.51 | 0.54 | 0.97 |
| `single_hq`   | 0.41 | 0.48 | 1.00 |
| `round_robin` | 0.52 | 0.57 | 0.99 |
| `game_debate` | **0.57** | 0.59 | 0.98 |
| `game_market` | 0.50 | **0.67** | 1.00 |
| `cascade`     | 0.52 | 0.56 | 0.97 |
| `finetuned`   | 0.57 | 0.57 | 0.79 |

**Out-of-corpus complex set (n = 60, compound multi-edit faults).**

| Config | Acc | Bal. Acc | Recall (inc) | Spec | MCC | Brier |
|---|:--:|:--:|:--:|:--:|:--:|:--:|
| `single`      | 0.95 | 0.89 | 0.98 | 0.80 | 0.81 | 0.05 |
| `single_hq`   | 0.97 | 0.90 | 1.00 | 0.80 | **0.88** | 0.03 |
| `round_robin` | 0.97 | 0.90 | 1.00 | 0.80 | **0.88** | 0.03 |
| `game_debate` | 0.93 | 0.80 | 1.00 | 0.60 | 0.75 | 0.06 |
| `game_market` | 0.95 | 0.85 | 1.00 | 0.70 | 0.81 | 0.06 |
| `cascade`     | 0.97 | 0.90 | 1.00 | 0.80 | **0.88** | 0.03 |
| `finetuned`   | 0.70 | 0.66 | 0.72 | 0.60 | 0.25 | 0.25 |


