"""Compatibility shim for older remote-code imports.

This module re-exports the custom config and model classes used by this HF wrapper.
"""

from .configuration_pruned_qwen2_moe import PrunedQwen2MoeConfig
from .modeling_pruned_qwen2_moe import PrunedQwen2MoeForCausalLM


__all__ = ["PrunedQwen2MoeConfig", "PrunedQwen2MoeForCausalLM"]