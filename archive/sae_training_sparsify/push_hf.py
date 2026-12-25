# from sae_lens.training.upload_saes_to_huggingface import upload_saes_to_huggingface

# saes_dict = { f"layers.{n}": f"./checkpoints_2/layers.{n}" for n in range(12,24)}

# upload_saes_to_huggingface(
#     saes_dict=saes_dict,
#     hf_repo_id="ffront/moe_sae_2",
# )

from huggingface_hub import HfApi

repo_id = "ffront/moe_sae_2"
local_dir = "/home/jovyan/f.zakharov/sae_trainig_2/checkpoints/Qwen1.5_SlimPajama_6B"

api = HfApi()
api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
api.upload_folder(
    repo_id=repo_id,
    repo_type="model",
    folder_path=local_dir,
    commit_message="upload SAE checkpoints directory",
)