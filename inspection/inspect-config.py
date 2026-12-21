# inspect_config.py
from pathlib import Path
import json


HUB = Path.home() / ".cache" / "huggingface" / "hub"


def find_cached_configs():
    models = []

    for model_dir in sorted(HUB.glob("models--*")):
        snapshots_dir = model_dir / "snapshots"
        if not snapshots_dir.is_dir():
            continue

        snapshots = sorted(
            path for path in snapshots_dir.iterdir()
            if path.is_dir() and (path / "config.json").is_file()
        )
        if snapshots:
            name = model_dir.name.removeprefix("models--").replace("--", "/")
            snapshot = max(snapshots, key=lambda path: path.stat().st_mtime)
            models.append((name, snapshot / "config.json"))

    return models


def main():
    models = find_cached_configs()
    if not models:
        raise SystemExit(f"No cached config.json files found under {HUB}")

    print("Cached models with config.json:")
    for index, (name, _) in enumerate(models, start=1):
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

    model_name, config_path = models[selected - 1]
    print(f"\nConfiguration for {model_name} ({config_path}):\n")

    with config_path.open(encoding="utf-8") as config_file:
        config = json.load(config_file)

    print(json.dumps(config, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
