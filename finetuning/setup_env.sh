#!/usr/bin/env bash
# Install the QLoRA fine-tuning stack into the host user site-packages.
#
# NOTE: Qwen3.5 (model_type qwen3_5) needs transformers>=5, which needs torch>=2.7. If your
# torch is older this script WARNS and stops before the heavy installs — upgrading torch is an
# explicit decision (match the wheel to your CUDA/driver!). See finetuning/README.md.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "[setup_env] checking torch ..."
python3 - <<'PY' || exit 1
import sys
try:
    import torch
except Exception as e:
    print("  torch not importable:", e); sys.exit(1)
v = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
print(f"  torch {torch.__version__}  cuda={torch.cuda.is_available()}")
if v < (2, 7):
    print(f"  ERROR: transformers 5.x (for qwen3_5) needs torch>=2.7, found {torch.__version__}.")
    print("  Upgrade torch to a build matching your CUDA/driver, e.g.:")
    print("    pip install --user -U torch --index-url https://download.pytorch.org/whl/cu126")
    print("  then re-run this script.  (Reversible: pip install --user torch==2.5.1 ... cu124)")
    sys.exit(1)
PY

echo "[setup_env] installing deps (user site) ..."
python3 -m pip install --user -U -r "$HERE/requirements.txt"
# peft + trl: PyPI releases don't import under transformers 5.x yet -> install from git.
python3 -m pip install --user -U "git+https://github.com/huggingface/peft" \
                                 "git+https://github.com/huggingface/trl"

echo "[setup_env] verifying ..."
python3 - <<'PY'
import importlib
import transformers
# compat shim: re-expose names transformers 5.x dropped from top level (peft prefix-tuning use)
if not hasattr(transformers, "BloomPreTrainedModel"):
    try:
        from transformers.models.bloom.modeling_bloom import BloomPreTrainedModel as _B
    except Exception:
        _B = type("BloomPreTrainedModel", (), {})
    transformers.BloomPreTrainedModel = _B
for m in ["torch","transformers","peft","datasets","accelerate","bitsandbytes","huggingface_hub","PIL"]:
    try:
        mod = importlib.import_module(m)
        print(f"  {m:16s} {getattr(mod,'__version__','?')}")
    except Exception as e:
        print(f"  {m:16s} IMPORT FAILED: {str(e)[:80]}")
from transformers.models.auto import configuration_auto as ca
print("  qwen3_5 supported:", any('qwen3_5' in k for k in ca.CONFIG_MAPPING_NAMES))
PY
echo "[setup_env] done. Next: python3 finetuning/train_qlora.py"
