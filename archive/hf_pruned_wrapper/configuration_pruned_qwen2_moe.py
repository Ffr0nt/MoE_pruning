from transformers.models.qwen2_moe.configuration_qwen2_moe import Qwen2MoeConfig


class PrunedQwen2MoeConfig(Qwen2MoeConfig):
    model_type = "pruned_qwen2_moe"

    def __init__(self, base_model_name_or_path="Qwen/Qwen1.5-MoE-A2.7B", **kwargs):
        super().__init__(**kwargs)
        self.base_model_name_or_path = base_model_name_or_path
