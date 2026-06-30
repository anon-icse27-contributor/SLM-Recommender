#!/bin/bash
# ONE command to evaluate ALL five strategies over the thesis set
# (data/items/thesis_all.jsonl, 27 correct + 76 fault-injected = 103 items):
#
#     ./run_all_thesis.sh            # (or: nohup ./run_all_thesis.sh & for a long run)
#
# Order (the RQ-B comparison):
#   single (baseline SLM, Q4) | single_hq (baseline SLM, Q8 = less quantized) |
#   finetuned (QLoRA SLM) | round_robin (RR) | game_debate (GT1) | game_market (GT2)
#
# Backends are dynamic per config:
#   * single / single_hq / the 3 councils -> Ollama base model (qwen3.5:9b / :9b-q8_0)
#   * finetuned                           -> QLoRA model served by llama.cpp llama-server (auto-started below)
# A strategy whose model server is unreachable is SKIPPED (not fatal), so the rest still run.
# Finally aggregates results/metrics_thesis.json (RQ-A/B/C) + review_thesis.csv.

set -uo pipefail                      # NOT -e: one strategy's failure must not abort the suite
cd "$(dirname "$0")"
mkdir -p logs results

CONFIGS="single_thesis single_hq_thesis finetuned_thesis round_robin_thesis game_debate_thesis game_market_thesis cascade_thesis"
TIMESTAMP=$(date +%Y%m%dT%H%M%S)
MAIN_LOG="logs/run_all_thesis_${TIMESTAMP}.log"
say(){ echo "[$(date)] $*" | tee -a "$MAIN_LOG"; }

say "Starting thesis experiment ($TIMESTAMP)"
say "Strategies: single | single_hq | finetuned | round_robin | game_debate | game_market"

# ---------------------------------------------------------------- preflight: Ollama base
if ollama list >/dev/null 2>&1; then
    say "Ollama reachable (base model for single + councils)."
else
    say "WARNING: Ollama not reachable — its strategies will be skipped. Start 'ollama serve' first."
fi

# ---------------------------------------------------------------- preflight: fine-tuned server
# Auto-start llama-server for any backend:openai config whose endpoint is down; remember whether
# WE started it so we can stop it again on exit (leave a pre-existing server untouched).
FT_SERVER_PID=""
FT_CFG=$(grep -lE '^backend:[[:space:]]*openai' configs/*_thesis.yaml 2>/dev/null | head -1 || true)
if [ -n "$FT_CFG" ]; then
    FT_URL=$(grep -E '^base_url:' "$FT_CFG" | head -1 | awk '{print $2}')
    if curl -sf "${FT_URL%/}/models" >/dev/null 2>&1; then
        say "Fine-tuned server already running at $FT_URL."
    else
        say "Starting fine-tuned server (finetuning/serve_finetuned.sh) ..."
        nohup bash finetuning/serve_finetuned.sh > "logs/llama_server_${TIMESTAMP}.log" 2>&1 &
        FT_SERVER_PID=$!
        for _ in $(seq 1 60); do
            sleep 5
            curl -sf "${FT_URL%/}/models" >/dev/null 2>&1 && break
        done
        if curl -sf "${FT_URL%/}/models" >/dev/null 2>&1; then
            say "Fine-tuned server up (pid $FT_SERVER_PID, log logs/llama_server_${TIMESTAMP}.log)."
        else
            say "WARNING: fine-tuned server did not come up — 'finetuned' will be skipped (see log)."
        fi
    fi
fi
cleanup(){ if [ -n "$FT_SERVER_PID" ]; then kill "$FT_SERVER_PID" 2>/dev/null && say "stopped fine-tuned server (pid $FT_SERVER_PID)"; fi; }
trap cleanup EXIT

# ---------------------------------------------------------------- run each strategy
for cfg in $CONFIGS; do
    say "=== Running $cfg ==="
    model=$(grep -E '^model:' "configs/${cfg}.yaml" | head -1 | awk '{print $2}')
    backend=$(grep -E '^backend:' "configs/${cfg}.yaml" | head -1 | awk '{print $2}')
    if [ "${backend:-ollama}" = "openai" ]; then
        base_url=$(grep -E '^base_url:' "configs/${cfg}.yaml" | head -1 | awk '{print $2}')
        if ! curl -sf "${base_url%/}/models" >/dev/null 2>&1; then
            say "!!! SKIP $cfg: OpenAI endpoint '$base_url' not reachable !!!"; continue
        fi
    elif ! ollama list 2>/dev/null | awk 'NR>1{print $1}' | grep -qE "^${model}(:|\$)"; then
        say "!!! SKIP $cfg: Ollama model '$model' not found !!!"; continue
    fi
    if python3 -m council.run --config "configs/${cfg}.yaml" --eval 2>&1 | tee "logs/${cfg}_${TIMESTAMP}.log"; then
        say "=== Finished $cfg ==="
    else
        say "!!! $cfg FAILED (continuing with the rest) !!!"
    fi
done

# ---------------------------------------------------------------- aggregate
say "Computing aggregated metrics ..."
# Exclude *.metrics.json sidecars (no top-level "results" key) so they cannot pollute the aggregate.
python3 -m council.eval $(ls results/*_thesis_*.json | grep -v '\.metrics\.json$') \
    --out results/metrics_thesis.json \
    --export-review results/review_thesis.csv 2>&1 | tee -a "$MAIN_LOG"
say "Done. -> results/metrics_thesis.json , results/review_thesis.csv"
