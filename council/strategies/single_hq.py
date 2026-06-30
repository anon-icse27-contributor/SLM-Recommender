"""Non-fine-tuned baseline at HIGHER precision (less quantization).

Behaviourally identical to ``single`` -- one SLM, one judge prompt, one verdict. The only
difference is the config's ``model`` tag, which points at a less-quantized base (e.g.
``qwen3.5:9b-q8_0`` instead of the default Q4_K_M). A distinct strategy name keeps its metrics
separate from ``single`` so the quantization effect can be read off directly (single vs
single_hq vs finetuned)."""

from __future__ import annotations

from .single import SingleStrategy


class SingleHQStrategy(SingleStrategy):
    name = "single_hq"
