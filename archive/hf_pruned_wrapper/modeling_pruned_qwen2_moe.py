from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Union

import torch
import torch.nn.functional as F

from transformers import AutoConfig
from transformers.models.qwen2_moe.modeling_qwen2_moe import (
    Qwen2MoeForCausalLM,
    Qwen2MoeSparseMoeBlock,
)

from .configuration_pruned_qwen2_moe import PrunedQwen2MoeConfig


PrunedMap = Mapping[Union[int, str], List[int]]


def _normalize_pruned_map(
    pruned_experts_by_layer: Optional[PrunedMap],
) -> Dict[Union[int, str], List[int]]:
    if pruned_experts_by_layer is None:
        return {}

    out: Dict[Union[int, str], List[int]] = {}
    for key, value in pruned_experts_by_layer.items():
        if isinstance(key, str) and key != "*":
            try:
                normalized_key: Union[int, str] = int(key)
            except ValueError:
                normalized_key = key
        else:
            normalized_key = key

        out[normalized_key] = sorted({int(expert_id) for expert_id in value})
    return out


class PrunedQwen2MoeSparseMoeBlock(Qwen2MoeSparseMoeBlock):
    def __init__(self, config, layer_idx: int, pruned_experts_by_layer: Dict[Union[int, str], List[int]]):
        super().__init__(config)
        self.layer_idx = int(layer_idx)
        self._pruned_experts_by_layer = pruned_experts_by_layer

    def _get_pruned_ids(self) -> List[int]:
        layer_list = self._pruned_experts_by_layer.get(self.layer_idx)
        if layer_list is not None:
            return layer_list
        return self._pruned_experts_by_layer.get("*", [])

    def _resolve_top_k(self) -> int:
        # In some transformers versions gate is nn.Linear and top-k lives on block/config.
        if hasattr(self, "top_k"):
            return int(getattr(self, "top_k"))
        if hasattr(self.gate, "top_k"):
            return int(getattr(self.gate, "top_k"))
        if hasattr(self, "num_experts_per_tok"):
            return int(getattr(self, "num_experts_per_tok"))
        return 2

    def _resolve_norm_topk_prob(self) -> bool:
        if hasattr(self, "norm_topk_prob"):
            return bool(getattr(self, "norm_topk_prob"))
        if hasattr(self.gate, "norm_topk_prob"):
            return bool(getattr(self.gate, "norm_topk_prob"))
        return False

    def forward(self, hidden_states: torch.Tensor):
        """Forward pass with expert pruning support.
        
        Returns:
            tuple: (final_hidden_states, router_logits) for compatibility with Qwen2MoeDecoderLayer
        """
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        hidden_states_reshaped = hidden_states.view(-1, hidden_dim)
        top_k = self._resolve_top_k()
        norm_topk_prob = self._resolve_norm_topk_prob()

        # Compute router logits: (batch * sequence_length, n_experts)
        router_logits = self.gate(hidden_states_reshaped)

        # Apply masking for pruned experts BEFORE softmax and topk
        pruned_ids = self._get_pruned_ids()
        if pruned_ids:
            num_experts = router_logits.shape[-1]
            valid = [expert_id for expert_id in pruned_ids if 0 <= expert_id < num_experts]
            if len(valid) != len(pruned_ids):
                invalid = sorted(set(pruned_ids) - set(valid))
                raise ValueError(
                    f"Invalid expert ids for layer {self.layer_idx}: {invalid}. "
                    f"Allowed range is [0, {num_experts - 1}]"
                )

            active_experts = num_experts - len(valid)
            if active_experts < top_k:
                raise ValueError(
                    "Too many experts were masked for router top-k: "
                    f"active={active_experts}, top_k={top_k}, layer={self.layer_idx}"
                )
            
            # Mask logits for pruned experts to ensure they won't be selected
            router_logits[:, valid] = -1e9

        # Routing: softmax -> topk -> normalization
        routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float)
        routing_weights, selected_experts = torch.topk(routing_weights, top_k, dim=-1)
        if norm_topk_prob:
            routing_weights /= routing_weights.sum(dim=-1, keepdim=True)
        # Cast back to input dtype
        routing_weights = routing_weights.to(hidden_states_reshaped.dtype)

        # Initialize output tensor for expert computations
        final_hidden_states = torch.zeros(
            (batch_size * sequence_length, hidden_dim),
            dtype=hidden_states_reshaped.dtype,
            device=hidden_states_reshaped.device,
        )

        # Create expert mask to identify which tokens go to which experts
        expert_mask = torch.nn.functional.one_hot(selected_experts, num_classes=self.num_experts).permute(2, 1, 0)

        # Process each expert that has at least one active token
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx_tensor in expert_hit:
            expert_idx = expert_idx_tensor.item()  # Convert tensor to scalar
            expert_layer = self.experts[expert_idx]
            idx, top_x = torch.where(expert_mask[expert_idx].squeeze(0))

            # Get hidden states for this expert
            current_state = hidden_states_reshaped[None, top_x].reshape(-1, hidden_dim)
            # Compute expert output and apply routing weights
            current_hidden_states = expert_layer(current_state) * routing_weights[top_x, idx, None]

            # Accumulate to final output
            final_hidden_states.index_add_(0, top_x, current_hidden_states.to(hidden_states_reshaped.dtype))

        # Add shared expert output
        shared_expert_output = self.shared_expert(hidden_states_reshaped)
        shared_expert_output = F.sigmoid(self.shared_expert_gate(hidden_states_reshaped)) * shared_expert_output
        final_hidden_states = final_hidden_states + shared_expert_output

        # Reshape back to original shape
        final_hidden_states = final_hidden_states.reshape(batch_size, sequence_length, hidden_dim)
        
        # Return both hidden states and router logits (for load balancing loss computation)
        return final_hidden_states, router_logits


class PrunedQwen2MoeForCausalLM(Qwen2MoeForCausalLM):
    config_class = PrunedQwen2MoeConfig

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str,
        *model_args,
        pruned_experts_by_layer: Optional[PrunedMap] = None,
        **kwargs,
    ):
        cfg = PrunedQwen2MoeConfig.from_pretrained(
            pretrained_model_name_or_path,
            trust_remote_code=True,
        )
        base_id = getattr(cfg, "base_model_name_or_path", "Qwen/Qwen1.5-MoE-A2.7B")

        model_kwargs = dict(kwargs)
        model_kwargs.pop("trust_remote_code", None)
        model_kwargs.pop("config", None)

        base_cfg = AutoConfig.from_pretrained(base_id, trust_remote_code=False)
        model = cls(base_cfg)

        base_model = Qwen2MoeForCausalLM.from_pretrained(
            base_id,
            *model_args,
            **model_kwargs,
        )
        state_dict = base_model.state_dict()
        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)

        pruned_map = _normalize_pruned_map(pruned_experts_by_layer)
        for layer_idx, layer in enumerate(model.model.layers):
            mlp = getattr(layer, "mlp", None)
            if mlp is None:
                continue
            if isinstance(mlp, Qwen2MoeSparseMoeBlock):
                new_mlp = PrunedQwen2MoeSparseMoeBlock(
                    base_cfg,
                    layer_idx=layer_idx,
                    pruned_experts_by_layer=pruned_map,
                )
                new_mlp.load_state_dict(mlp.state_dict(), strict=True)
                layer.mlp = new_mlp

        object.__setattr__(model, "_pruned_experts_by_layer", pruned_map)
        model.config.pruned_experts_by_layer = {
            str(key): value for key, value in pruned_map.items() if key != "*"
        }
        if "*" in pruned_map:
            model.config.pruned_experts_global = pruned_map["*"]

        object.__setattr__(
            model,
            "_load_warnings",
            {
            "missing_keys": missing_keys,
            "unexpected_keys": unexpected_keys,
            },
        )
        return model
