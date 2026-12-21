# inspect_weights.py
from pathlib import Path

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
            snapshot, weight_files = max(
                snapshots,
                key=lambda item: item[0].stat().st_mtime,
            )
            models.append((name, snapshot, weight_files))

    return models


def main():
    models = find_cached_models()
    if not models:
        raise SystemExit(f"No cached safetensors model weights found under {HUB}")

    print("Cached models with safetensors weights:")
    for index, (name, _, _) in enumerate(models, start=1):
        print(f"  {index}. {name}")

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
    print(f"\nInspecting {model_name}")
    print(f"Snapshot: {model_dir}")

    for file in weight_files:
        print(f"\n{file.name}")
        with safe_open(str(file), framework="pt", device="cpu") as tensors:
            for key in tensors.keys():
                tensor = tensors.get_tensor(key)
                print(f"{key:65} {str(tuple(tensor.shape)):25} {tensor.dtype}")


if __name__ == "__main__":
    main()
