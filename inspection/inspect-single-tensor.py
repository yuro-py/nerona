import torch
from safetensors import safe_open
from pathlib import Path

model_dir = Path("/path/to/your/Qwen3-0.6B/snapshot")

file = next(model_dir.glob("*.safetensors"))

with safe_open(str(file), framework="pt", device="cpu") as f:
    key = next(iter(f.keys()))
    weight = f.get_tensor(key)

print(key, weight.shape, weight.dtype)

gpu_weight = weight.to(device="cuda", dtype=torch.float16)

print(gpu_weight.device)
print(torch.cuda.memory_allocated() / 1024**2, "MiB")
