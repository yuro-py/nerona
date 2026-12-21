from pathlib import Path

import gigatoken as gt
import torch


HUB = Path.home() / ".cache" / "huggingface" / "hub"


def find_cached_tokenizers():
    models = []

    for model_dir in sorted(HUB.glob("models--*")):
        snapshots_dir = model_dir / "snapshots"
        if not snapshots_dir.is_dir():
            continue

        tokenizers = sorted(
            path for path in snapshots_dir.glob("*/tokenizer.json")
            if path.is_file()
        )
        if tokenizers:
            model_name = model_dir.name.removeprefix("models--").replace("--", "/")
            # Use the most recently modified cached snapshot if there are several.
            tokenizer_path = max(tokenizers, key=lambda path: path.stat().st_mtime)
            models.append((model_name, tokenizer_path))

    return models


def main():
    models = find_cached_tokenizers()
    if not models:
        raise SystemExit(f"No cached tokenizer.json files found under {HUB}")

    print("Available cached models:")
    for index, (name, path) in enumerate(models, start=1):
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

    model_name, tokenizer_path = models[selected - 1]
    print(f"\nUsing {model_name}")
    print(f"Tokenizer: {tokenizer_path}")

    tokenizer = gt.Tokenizer(str(tokenizer_path))
    print("Vocabulary size:", tokenizer.vocab_size)

    text = input("\nText to tokenize: ")
    token_ids = tokenizer.encode(text)

    print("Token IDs:", token_ids)
    print("Token count:", len(token_ids))
    print("Decoded:", tokenizer.decode(token_ids).decode("utf-8"))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    input_ids = torch.tensor(token_ids.astype("int64"), dtype=torch.long, device=device)

    print("PyTorch input:", input_ids)
    print("Shape:", input_ids.shape)
    print("Device:", input_ids.device)


if __name__ == "__main__":
    main()
