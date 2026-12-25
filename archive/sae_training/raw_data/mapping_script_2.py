import torch
from transformers import AutoModelForCausalLM
from sparsify import Sae
import numpy as np
import os
from tqdm import tqdm

save_path = "/home/jovyan/zakharov/exp_1_analytics/gate_logits/all_gate_logits.npy"
os.makedirs(os.path.dirname(save_path), exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

# 1. Load model
model_id = "Qwen/Qwen1.5-MoE-A2.7B"
model = AutoModelForCausalLM.from_pretrained(model_id).to(DEVICE)

# 2. Load SAE
sae_repo_id = "ffront/moe_intrepebility_1"
hook_layer = 15
sae = Sae.load_from_hub(sae_repo_id, hookpoint=f"layers.{hook_layer}").to(DEVICE)

# 3. Determine number of SAE features (latents)
num_latents = sae.W_dec.shape[0]  # or use sae.cfg.num_latents if available

# 4. Get MoE block
moe_block = model.model.layers[hook_layer].mlp

# 5. Collect results
all_gate_logits = []

for idx in tqdm(range(num_latents), desc="Processing SAE latents"):
    sae_output = sae.decode(
        torch.tensor([[1.]], device=DEVICE),         # activation = 1
        torch.tensor([[idx]], device=DEVICE)         # latent index
    )
    gate_logits = moe_block.gate(sae_output)         # [1, num_experts]
    all_gate_logits.append(gate_logits.detach().cpu().numpy())

# Convert to numpy array of shape [num_latents, num_experts]
all_gate_logits = np.vstack(all_gate_logits)

# Save
np.save(save_path, all_gate_logits)

print(f"✅ Saved gate logits for {num_latents} SAE features to {save_path}")
