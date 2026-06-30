#!/usr/bin/env bash
# Serve the fine-tuned judge (merged Q4_K_M GGUF) via llama.cpp llama-server, OpenAI-compatible.
# This Ollama build cannot serve the qwen3.5 arch, so the council's `finetuned_thesis` config
# (backend: openai, base_url http://localhost:8000/v1) talks to this server instead.
#
#   bash finetuning/serve_finetuned.sh        # foreground; Ctrl-C to stop
#
# Same Q4_K_M quantization as the Ollama base -> fair single-vs-finetuned comparison.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GGUF="${FT_GGUF:-$HERE/outputs/gguf/slm-council-ft-q4_k_m.gguf}"
PORT="${PORT:-8000}"
SERVER="$HERE/llama.cpp/build-cuda/bin/llama-server"
[ -x "$SERVER" ] || SERVER="$HERE/llama.cpp/build/bin/llama-server"   # CPU fallback
[ -x "$SERVER" ] || { echo "ERROR: llama-server not built. Run build_ollama_model.sh / build llama.cpp."; exit 1; }
[ -f "$GGUF" ]   || { echo "ERROR: GGUF not found: $GGUF"; exit 1; }

echo "[serve] $SERVER  -m $GGUF  :$PORT  (alias slm-council-ft)"
# --reasoning off : with reasoning ON the fine-tuned judge generates a long <think> block that
#   exhausts the num_predict (4096) output budget on the long FireWire prompts BEFORE emitting the
#   closing </think> + JSON, so llama-server returns empty `content` -> unparseable -> fallback
#   (observed: all FireWire items fell back). Off = the model emits its (short, trained) verdict
#   directly, which fits the budget. This also restores the project-wide `think: false` invariant.
# --cache-ram 0 : disable the host-RAM prompt cache, which otherwise grew to ~8 GiB and got the
#   server OOM-killed on this 15 GiB VM (see outputs/server.log).
exec "$SERVER" -m "$GGUF" --host 127.0.0.1 --port "$PORT" \
  -ngl 99 -c 40960 --alias slm-council-ft --jinja \
  --reasoning off \
  --cache-ram 0
