#!/usr/bin/env bash
# Turn the trained LoRA adapter into a standalone fine-tuned model `slm-council-ft`.
#
# We MERGE the adapter into the base and ship a single Q4_K_M GGUF (same quant as the base, for a
# fair single-vs-finetuned comparison). Two Ollama-0.24 limitations forced this route:
#   * Ollama's qwen3.5 engine does NOT implement runtime LoRA  ("loras are not yet implemented"),
#     so FROM base + ADAPTER does not work.
#   * Merging in Python needs ~18 GB RAM (more than a ~15 GB host has) -> we merge at the GGUF level
#     with llama.cpp's export-lora instead.
#
# KNOWN ISSUE: Ollama 0.24's hybrid "qwen3next" engine rejects the llama.cpp-converted GGUF
# ("layer 32 missing attn_qkv/attn_gate projections") — a llama.cpp<->Ollama layout gap for this
# brand-new arch. The merged GGUF is valid and runs in llama.cpp (llama-cli/llama-server). To use
# it in Ollama, update Ollama to a build whose qwen3.5 loader matches llama.cpp. The `ollama
# create` step below is attempted regardless; if it errors, the GGUF artifact is still produced.
#
#   bash finetuning/build_ollama_model.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/outputs"; GG="$OUT/gguf"; LCPP="$HERE/llama.cpp"
TAG="${1:-slm-council-ft}"; BASE="${FT_BASE:-Qwen/Qwen3.5-9B}"
mkdir -p "$GG"
[ -d "$HERE/outputs/adapter" ] || { echo "ERROR: train first (no adapter)."; exit 1; }

# --- llama.cpp + tools -------------------------------------------------------------------
[ -d "$LCPP" ] || git clone --depth 1 https://github.com/ggml-org/llama.cpp "$LCPP"
python3 -m pip install --user -q gguf protobuf sentencepiece 2>/dev/null || true
if [ ! -x "$LCPP/build/bin/llama-export-lora" ]; then
  cmake -B "$LCPP/build" -S "$LCPP" -DGGML_CUDA=OFF -DLLAMA_CURL=OFF
  cmake --build "$LCPP/build" --target llama-export-lora llama-quantize -j"$(nproc)"
fi

# --- adapter -> GGUF (needs base config locally; snapshot_download uses the HF cache) -----
SNAP=$(python3 -c "from huggingface_hub import snapshot_download as s; print(s('$BASE', allow_patterns=['*.json','*.safetensors','tokenizer*','vocab*','merges*','*.txt']))")
[ -f "$GG/$TAG-lora.gguf" ] || \
  python3 "$LCPP/convert_lora_to_gguf.py" "$OUT/adapter" --base "$SNAP" --outtype f16 --outfile "$GG/$TAG-lora.gguf"

# --- base -> f16 GGUF, merge adapter, quantize to Q4_K_M ----------------------------------
[ -f "$GG/base-f16.gguf" ] || python3 "$LCPP/convert_hf_to_gguf.py" "$SNAP" --outtype f16 --outfile "$GG/base-f16.gguf"
"$LCPP/build/bin/llama-export-lora" -m "$GG/base-f16.gguf" --lora "$GG/$TAG-lora.gguf" -o "$GG/merged-f16.gguf"
"$LCPP/build/bin/llama-quantize" "$GG/merged-f16.gguf" "$GG/$TAG-q4_k_m.gguf" Q4_K_M
rm -f "$GG/base-f16.gguf" "$GG/merged-f16.gguf"   # free ~36 GB of f16 intermediates

# --- Modelfile: merged GGUF + the base's chat directives (renderer/parser) ----------------
{ echo "FROM ./gguf/$TAG-q4_k_m.gguf"
  ollama show --modelfile "$BASE":9b 2>/dev/null | grep -E "^(TEMPLATE|RENDERER|PARSER)" || true
  echo "PARAMETER temperature 0.1"; } > "$OUT/Modelfile"

echo "[build] ollama create $TAG ..."
( cd "$OUT" && ollama create "$TAG" -f Modelfile ) || \
  echo "[build] NOTE: ollama create/run failed (see KNOWN ISSUE above). The merged GGUF is at $GG/$TAG-q4_k_m.gguf and runs in llama.cpp."
echo "[build] done."
