# Convenience targets (host Python). On Windows without `make`, see README for the
# equivalent `python -m ...` / `docker compose` commands.
PY ?= python

.PHONY: build-thesis-eval build-control-eval build-complex-eval test metrics clean clean-data run-single-thesis run-round-robin-thesis run-game-debate-thesis run-game-market-thesis run-finetuned-thesis smoke-single smoke-round-robin smoke-game-debate smoke-game-market runall-thesis metrics-thesis finetune-dataset finetune-train finetune-ollama

# Reproducibly rebuild the THESIS eval benchmark from the clean items (data/items/thesis.jsonl)
# via fault injection (model-XML grounded). This is the set every reported number runs on.
build-thesis-eval:
	$(PY) -m council.faultgen --items data/items/thesis.jsonl --models-dir data/models \
		--faults-out data/faults/thesis_faults.jsonl \
		--all-out data/items/thesis_all.jsonl \
		--balanced-out data/items/thesis_balanced.jsonl --seed 0

# Fine-tuning dataset (judge-format ChatML), built from the licensed finetune-data/ sources only.
# Pipeline:
#   1. extract leakage-filtered NL->TCTL pairs from finetune-data/ (pairs_clean)
#   2. add frozen German counterparts of every requirement + faultgen negatives -> corpus_all
#   3. export balanced, group-split ChatML (truncated model XML). train ∩ thesis-eval = ∅,
#      HARD-guarded against data/items/thesis_all.jsonl.
finetune-dataset:
	$(PY) scripts/extract_finetune_pairs.py
	$(PY) scripts/build_finetune_corpus.py
	$(PY) scripts/export_finetuning_dataset.py --input data/finetuning/corpus_all.jsonl \
		--models-dir data/finetuning/models --eval-guard data/items/thesis_all.jsonl \
		--max-xml-bytes 8000 --balance-ratio 1.5 \
		--output data/finetuning/train.jsonl --val-split 0.1 --seed 42

# QLoRA fine-tune (separate artifact in finetuning/). Trains a LoRA adapter on the ChatML set
# and registers it with Ollama as `slm-council-ft` for the `finetuned` strategy.
# Prereq once: bash finetuning/setup_env.sh
finetune-train:
	$(PY) finetuning/train_qlora.py

finetune-ollama:
	bash finetuning/build_ollama_model.sh

test:
	pytest

metrics:
	$(PY) -m council.eval results/*.json --out results/metrics.json --export-review results/review.csv

# Single strategy on the thesis items
run-single-thesis:
	python3 -m council.run --config configs/single_thesis.yaml --eval

run-round-robin-thesis:
	python3 -m council.run --config configs/round_robin_thesis.yaml --eval

run-game-debate-thesis:
	python3 -m council.run --config configs/game_debate_thesis.yaml --eval

run-game-market-thesis:
	python3 -m council.run --config configs/game_market_thesis.yaml --eval

run-finetuned-thesis:
	python3 -m council.run --config configs/finetuned_thesis.yaml --eval

# Smoke test: only 5 items
smoke-single:
	python3 -m council.run --config configs/single_thesis.yaml --limit 5

smoke-round-robin:
	python3 -m council.run --config configs/round_robin_thesis.yaml --limit 5

smoke-game-debate:
	python3 -m council.run --config configs/game_debate_thesis.yaml --limit 5

smoke-game-market:
	python3 -m council.run --config configs/game_market_thesis.yaml --limit 5

# All thesis configurations in ONE command (auto-starts the finetuned server, runs every
# strategy in turn, aggregates the metrics):
runall-thesis:
	./run_all_thesis.sh

# Metrics for the thesis results
# Exclude *.metrics.json sidecars (no top-level "results" key) so they cannot pollute the
# aggregate with n=0 junk entries.
metrics-thesis:
	python3 -m council.eval $$(ls results/*_thesis_*.json | grep -v '\.metrics\.json$$') --out results/metrics_thesis.json --export-review results/review_thesis.csv

clean:
	rm -rf results/*

# Removes only the GENERATED eval artifacts (fault sets + assembled *_all / *_balanced item sets).
# Rebuild them with the build-*-eval targets (deterministic, seeded). The clean source items
# (data/items/thesis.jsonl) and the model XMLs (data/models/) are inputs and are kept.
clean-data:
	rm -rf data/faults/*.jsonl data/items/*_all.jsonl data/items/*_balanced.jsonl

# Contamination-control eval set: two brand-new domains (drone swarm + automotive braking), models
# verifyta-verified. Build clean items -> fault-inject -> control_all.jsonl. Used to test whether the
# thesis case studies (fischer/train-gate/firewire) are memorised: a large performance drop here vs.
# thesis_all.jsonl suggests contamination.
build-control-eval:
	$(PY) scripts/build_control_items.py
	$(PY) -m council.faultgen --items data/items/control.jsonl --models-dir data/models \
		--faults-out data/faults/control_faults.jsonl \
		--all-out data/items/control_all.jsonl --seed 0

# Complex eval set: harder out-of-corpus queries with COMPOUND faults (2-3 minimal edits combined
# into one query) to probe robustness beyond single-token errors. Build clean items -> compound
# fault-inject -> complex_all.jsonl. Model-XML grounded; correct queries are verifyta-verified.
build-complex-eval:
	$(PY) scripts/build_complex_items.py
	$(PY) -m council.faultgen --items data/items/complex.jsonl --models-dir data/models \
		--multi-fault --min-faults 2 --max-faults 3 --max-per-item 5 \
		--faults-out data/faults/complex_faults.jsonl \
		--all-out data/items/complex_all.jsonl \
		--balanced-out data/items/complex_balanced.jsonl --seed 0
