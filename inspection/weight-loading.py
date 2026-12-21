from pathlib import Path

import torch
from safetensors import safe_open


HUB = Path.home() / ".cache" / "huggingface" / "hub"


def find_cached_models():
    models = []

    for model_dir in sorted(HUB.glob("models--*")):
        snapshots_dir = model_dir / "snapshots"
        if not snapshots_dir.is_dir():
            continue

        snapshots = []
        for snapshot_dir in sorted(snapshots_dir.iterdir()):
            if not snapshot_dir.is_dir():
                continue

            weight_files = sorted(snapshot_dir.glob("*.safetensors"))
            if weight_files:
                snapshots.append((snapshot_dir, weight_files))

        if snapshots:
            name = model_dir.name.removeprefix("models--").replace("--", "/")
            # If multiple revisions are cached, choose the most recently modified.
            snapshot, weight_files = max(
                snapshots, key=lambda item: item[0].stat().st_mtime
            )
            models.append((name, snapshot, weight_files))

    return models


def main():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; this script loads weights onto the GPU.")

    models = find_cached_models()
    if not models:
        raise SystemExit(f"No cached safetensors model weights found under {HUB}")

    print("Available cached models with safetensors weights:")
    for index, (name, _, files) in enumerate(models, start=1):
        print(f"  {index}. {name} ({len(files)} weight file(s))")

    while True:
        choice = input(f"\nChoose a model (1–{len(models)}): ").strip()
        try:
            selected = int(choice)
            if 1 <= selected <= len(models):
                break
        except ValueError:
            pass
        print("Enter one of the listed numbers.")

    model_name, model_dir, weight_files = models[selected - 1]
    print(f"\nLoading {model_name} from {model_dir}")
    print(f"CUDA device: {torch.cuda.get_device_name()}")

    weights = {}
    for file in weight_files:
        print(f"Loading {file.name}...")
        with safe_open(str(file), framework="pt", device="cpu") as tensors:
            for key in tensors.keys():
                weights[key] = tensors.get_tensor(key).to(
                    device="cuda",
                    dtype=torch.float16,
                )

    print("Loaded tensors:", len(weights))
    print("GPU memory:", torch.cuda.memory_allocated() / 1024**3, "GB")


if __name__ == "__main__":
    main()
