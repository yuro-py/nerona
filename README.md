![Banner](./nerona-imu.jpg)

# nerona

Nerona is a small, local inference engine and OpenAI-compatible HTTP server for
running three text-only language models on PyTorch, with optional native
**PagedAttention** and **RadixAttention** caches. It loads local Hugging Face
snapshots directly with `safetensors`, uses Gigatoken for tokenization, and does
not depend on Transformers, vLLM, SGLang, TensorRT-LLM, or custom CUDA kernels.

## Supported models

| Model | Architecture | Notes |
|---|---|---|
| `Qwen/Qwen3.5-0.8B` | Qwen3.5 hybrid: 3:1 Gated DeltaNet (linear attention + short convolution) and gated full attention | Text path only; vision tower and MTP head are excluded. Thinking control is supported. |
| `LiquidAI/LFM2.5-350M` | LFM2 hybrid: short depthwise convolution blocks and grouped-query full attention | Thinking control is not supported. |
| `huihui-ai/Huihui-MoE-0.8B-2E` | Qwen3MoE: 28 full-attention layers with sparse top-1/top-2 expert MLPs | Thinking control is supported. |

## Installation

```bash
git clone https://github.com/yuro-py/nerona.git
cd nerona

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

Nerona requires PyTorch with a compatible CUDA installation for GPU inference. Install the appropriate PyTorch build for your system if the default dependency installation does not match your CUDA setup.

## Download models

Download the model checkpoints using Hugging Face CLI:

```bash
hf download Qwen/Qwen3.5-0.8B
hf download LiquidAI/LFM2.5-350M
hf download huihui-ai/Huihui-MoE-0.8B-2E
```

Nerona discovers checkpoints from the local Hugging Face cache automatically. You only need to download the models you intend to use.

## Usage

### 1. Interactive local inference

```bash
python main.py
```

Select a model, configure optional PagedAttention and RadixAttention, and start generating locally.

### 2. OpenAI-compatible API server

```bash
python -m server --host 127.0.0.1 --port 8000
```

Run with optional cache features:

```bash
python -m server \
  --model Qwen/Qwen3.5-0.8B \
  --enable-paged-attention \
  --enable-radix-attention
```

The server exposes OpenAI-compatible Chat Completions and Completions endpoints.

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3.5-0.8B",
    "messages": [
      {"role": "user", "content": "Hello! Introduce yourself."}
    ],
    "max_tokens": 128
  }'
```
