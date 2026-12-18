"""Write two PEFT LoRA adapters (r=32, all 7 projections, 34 layers) for the spike.
zero:  B = 0, so the adapter is an exact no-op (must reproduce the base model).
noise: small random A and B (negative control: probabilities must move)."""

import json
import os
import sys
import torch
from safetensors.torch import save_file

H, I, KV, L, R = 4096, 14336, 8 * 128, 34, 32
shapes = {
    "self_attn.q_proj": (H, H),
    "self_attn.k_proj": (H, KV),
    "self_attn.v_proj": (H, KV),
    "self_attn.o_proj": (H, H),
    "mlp.gate_proj": (H, I),
    "mlp.up_proj": (H, I),
    "mlp.down_proj": (I, H),
}
g = torch.Generator().manual_seed(20261218)
for name in ("zero", "noise"):
    t = {}
    for layer in range(L):
        for mod, (fin, fout) in shapes.items():
            k = f"base_model.model.model.layers.{layer}.{mod}"
            t[f"{k}.lora_A.weight"] = (torch.randn(R, fin, generator=g) / fin**0.5).to(
                torch.bfloat16
            )
            b = torch.zeros(fout, R) if name == "zero" else torch.randn(fout, R, generator=g) * 0.02
            t[f"{k}.lora_B.weight"] = b.to(torch.bfloat16)
    d = os.path.join(sys.argv[1], name)
    os.makedirs(d, exist_ok=True)
    save_file(t, os.path.join(d, "adapter_model.safetensors"))
    json.dump(
        {
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "r": R,
            "lora_alpha": R,
            "lora_dropout": 0.0,
            "bias": "none",
            "base_model_name_or_path": "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4",
            "target_modules": [
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        },
        open(os.path.join(d, "adapter_config.json"), "w"),
        indent=1,
    )
    print(name, len(t), "tensors")
