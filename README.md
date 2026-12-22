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

Each model is implemented manually in `models/` with a shared generation
contract:

- `nerona_step(input_ids, state=None)` processes the full prompt on the first
  call and only the new token during cached decoding.
- `nerona_extend(input_ids, state=...)` consumes a multi-token suffix for
  RadixAttention suffix prefill.
- `_new_state()` creates one sequence's KV/recurrent/convolution state.
- `nerona_memory_spec()` declares KV and hybrid state sizes for memory checks.

Checkpoints and `tokenizer.json` must already exist in the local Hugging Face
cache (`HF_HUB_CACHE` / `HF_HOME`, default `~/.cache/huggingface/hub`).
Nerona does not download weights.

## Quick start

```bash
# Interactive local CLI (model selection, cache configuration, then chat prompt)
.venv/bin/python main.py

# OpenAI-compatible server (serves all three discovered models lazily)
.venv/bin/python -m server --host 127.0.0.1 --port 8000

# Server with both cache features enabled
.venv/bin/python -m server \
  --model Qwen/Qwen3.5-0.8B \
  --device cuda --dtype float16 \
  --enable-paged-attention --block-size 16 \
  --enable-radix-attention --radix-cache-capacity 4096 \
  --gpu-memory-utilization 80 --min-new-tokens 32
```

The server exposes:

- `GET /health` — liveness and currently loaded model.
- `GET /v1/models` — discovered model IDs.
- `POST /v1/chat/completions` — chat completions, streaming or non-streaming.
- `POST /v1/completions` — raw prompt completions, streaming or non-streaming.
- `GET /diagnostics` — active cache configuration/mode, cache/runtime counters,
  paged-block and radix statistics, and CUDA memory counters. This endpoint is
  additive and does not change OpenAI response schemas.

Example:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen/Qwen3.5-0.8B",
    "messages": [{"role": "user", "content": "Explain prefix caching briefly."}],
    "max_tokens": 64
  }'
```

## Cache architecture

Both cache features are optional and default to **disabled**. The four
orthogonal combinations are supported and validated at startup:

| Mode (`--enable-paged-attention`, `--enable-radix-attention`) | KV storage | Cross-request prefix reuse |
|---|---|---|
| off / off (`contiguous+no-radix`) | Contiguous per-sequence full-KV tensor | None |
| on / off (`paged+no-radix`) | Fixed-size paged physical blocks | None |
| off / on (`contiguous+radix`) | Contiguous KV snapshots | Token-ID radix prefix cache |
| on / on (`paged+radix`) | Paged blocks with refcounted sharing and copy-on-write | Token-ID radix prefix cache |

With both features disabled, Nerona preserves its baseline contiguous KV and
generation behavior. All cache implementation code lives under `engine/cache/`;
model files only perform minimal integration through shared attention helpers
and their state/extend contracts. Compatibility re-exports remain in
`attention/interface.py`, `attention/paged.py`, and `attention/radix.py`.

### PagedAttention

- `PagedBlockManager` owns a pool of fixed-size physical blocks. Each block
  stores per-layer `[num_kv_heads, block_size, head_dim]` K/V slots for
  full-attention layers.
- Each sequence has a logical block table mapping token positions to physical
  block IDs. Appends allocate blocks on demand, reuse freed blocks, and write
  only the new token slice; decoding does not copy or rebuild the full KV
  history.
- Partial final blocks are supported. Block refcounts allow immutable radix
  snapshots and live sequences to share physical blocks. Appending to a shared
  block triggers a block-level copy-on-write before mutation.
- Attention is computed directly from the block table in pure PyTorch with
  causal masking and grouped-query/MQA expansion. Block value outputs are
  accumulated in float32 and cast back once to reduce fp16 rounding drift.
- Per-sequence KV resources are released on completion, errors, cancellation,
  streaming disconnect, CLI interruption, and runtime/server shutdown. Closing
  a runtime asserts that the paged pool has no active blocks or leaked
  references.

Block size is configurable with `--block-size` in the server and conditional
prompting in the interactive CLI. The default is `16`.

### RadixAttention

- `RadixPrefixCache` is a compressed radix tree keyed **only by integer token
  IDs**, never by raw prompt strings. It supports longest-prefix lookup,
  branching, path splitting, token-capacity tracking, lookup leases, insertion,
  invalidation/clear, and LRU eviction.
- Capacity (`--radix-cache-capacity`, default `4096` cached tokens) is measured
  in cached prefix tokens. LRU policy is the only supported eviction policy.
- A cached entry holds an immutable model-state snapshot: the KV backend
  snapshot plus cloned per-sequence hybrid state (LFM2 convolution tails and
  Qwen3.5 recurrent/convolution state) and the prompt-end logits. Snapshots are
  reference-counted; eviction or clear detaches an entry and defers releasing
  the underlying state until all active lookup leases are returned.
- Lookup returns the longest cached prefix. A **full prefix hit** restores the
  state and reuses cached prompt-end logits without forwarding any prompt
  tokens. A **suffix hit** restores the state, forwards only the uncached
  suffix through `nerona_extend`, and then decodes. A miss forwards the full
  prompt. Unless it was a full hit, the prompt state is inserted after
  prefill.
- In the combined paged + radix mode, radix state snapshots retain references
  to shared physical paged blocks. Eviction never releases blocks referenced by
  an active sequence, and appends to a shared block copy it on write.

The radix cache is per loaded model/runtime. It is cleared on model unload and
server shutdown; loading or switching models creates a fresh cache runtime.

## Configuration and lifecycle

### Interactive CLI

After model selection, `main.py` asks in order:

1. Enable PagedAttention? (`y/N`)
2. If enabled, PagedAttention block size (positive integer, default `16`)
3. Enable RadixAttention? (`y/N`)
4. If enabled, RadixAttention cache capacity in tokens (positive integer,
   default `4096`)

Invalid answers are rejected and re-prompted. The selected configuration is
printed immediately and again before generation. The CLI attaches a
`CacheRuntime` to the loaded model, streams the response, closes the stream in
cleanup, and closes the runtime in a `finally` block.

### Server flags and environment

Cache flags:

| Flag | Default | Meaning |
|---|---:|---|
| `--enable-paged-attention` | off | Store full-attention KV in paged blocks |
| `--enable-radix-attention` | off | Enable token-ID prefix reuse |
| `--block-size` | `16` | Tokens per physical paged block; must be `> 0` |
| `--radix-cache-capacity` | `4096` | Maximum cached prefix tokens; must be `> 0` |

Invalid values fail fast with a clear CLI error. Cache flags apply to the
shared model manager, so every lazily loaded model gets its own runtime with
that configuration. Model loading is lazy and single-resident; switching
models unloads the old model, closes and validates its runtime, then loads the
new one.

Existing server options remain available: `--host` (`NERONA_HOST`), `--port`
(`NERONA_PORT`), `--model` (`NERONA_MODEL`), `--device` (`NERONA_DEVICE`),
`--dtype` (`NERONA_DTYPE`), `--gpu-memory-utilization` (`NERONA_GPU_MEMORY_UTILIZATION`),
`--min-new-tokens` (`NERONA_MIN_NEW_TOKENS`), and `--log-level`
(`NERONA_LOG_LEVEL`). `min_new_tokens` suppresses EOS/stop tokens until that
many completion tokens have been generated and must not exceed the request's
maximum completion tokens.

### Diagnostics

Before a model is loaded, `GET /diagnostics` reports the configured mode and
`null` runtime:

```json
{
  "cache_config": {
    "enable_paged_attention": false,
    "enable_radix_attention": false,
    "block_size": 16,
    "radix_cache_capacity": 4096,
    "radix_eviction_policy": "lru"
  },
  "cache_mode": "contiguous+no-radix",
  "loaded_model": null,
  "runtime": null
}
```

After a model is loaded, `runtime` contains the active `config`/`mode`,
`attached_model`, backend statistics, and the `generation` counters, and
`gpu_memory` appears when CUDA is available. `runtime.generation` reports
sequence/prompt counts, Radix hits/misses/full hits/suffix hits, reused prefix
tokens, prefill tokens computed/calls, and decode steps. `paged` reports
allocated/active/free/peak blocks, reused/freed blocks, append writes, tokens
written, and COW copies; `freed_blocks` counts release transitions including
blocks later reused, so it can exceed `allocated_blocks`. `radix` reports
policy, capacity, cached tokens/entries, nodes, active leases,
lookups/hits/misses, insertions/rejections/evictions, and
invalidations/clears.

## Limitations

- **Text only; local snapshots only.** No multimodal/audio models, no weight
  downloads, no quantization, and no custom fused CUDA kernels. Results favor
  correctness and inspection over kernel-level performance parity.
- **PagedAttention covers full-attention KV only.** Hybrid recurrent and
  convolution states stay as dense per-sequence tensors. Radix snapshots clone
  those auxiliary tensors; paged block savings therefore apply only to the
  full-attention KV portion.
- **Single-resident, serialized server.** Requests share a model lock and are
  not continuously batched or scheduled concurrently. The cache is not shared
  across processes and is not persisted across restarts or model unloads.
- **LRU only and active leases cannot be evicted.** If the radix cache is full
  and every existing entry is actively leased, a new snapshot insertion is
  rejected without disrupting generation (`inserts_rejected` increments).
  Capacity is token-based, not a fixed physical-block pool; a `max_blocks`
  limit exists in the library but is not exposed as a server flag.
- **Pure-PyTorch paged attention overhead.** Block-wise attention loops,
  masking, and float32 value accumulation add overhead on small prompts and
  short outputs compared with contiguous KV. Expect workload-dependent latency
  regressions; RadixAttention only pays off when requests share token prefixes
  within the configured capacity.
- **Snapshot cost.** Radix insertion captures a state snapshot per new prompt
  plus cloned hybrid state; overlapping prefix entries can share paths in the
  radix tree but each entry has its own state snapshot.

## Tests

```bash
# Full test suite
.venv/bin/pytest -q

# Compilation and lint checks
.venv/bin/python -m compileall -q engine models server attention main.py benchmarks tests
.venv/bin/ruff check engine/cache benchmarks tests/test_cache_units.py \
  tests/test_cache_integration.py tests/test_cache_cli.py \
  engine/generation.py main.py server/app.py server/openai_api.py

# Real-GPU cache parity/reuse/cleanup verification (loads all three checkpoints)
TRITON_DEFAULT_FP_FUSION=1 .venv/bin/python benchmarks/verify_gpu_cache.py \
  --output artifacts/cache_gpu_verification.json
```

The test suite covers cache configuration validation, block allocation/reuse/
COW, paged attention parity across GQA/MQA/partial blocks, radix branching/
longest-prefix/lease/eviction/invalidation, all four mode combinations against
baseline logits/tokens, proof that prefix reuse avoids prompt recomputation,
streaming/disconnect/error cleanup, lifecycle across unload/reload, server
flags and diagnostics, and interactive CLI conditional prompts.

`benchmarks/verify_gpu_cache.py` runs on CUDA fp16 and checks, for every model
and all four cache modes: runtime-free vs cache logits/token parity, exact
forwarded-token counts proving full and suffix radix reuse, paged allocation/
reuse/COW telemetry, and leak-free close. Logits tolerances accept small fp16
differences from paged float32 value accumulation while requiring argmax/token
parity. Its JSON output includes the GPU, PyTorch version, tolerances, and all
per-mode results.

## AIPerf cache benchmarks

The benchmark matrix compares all models, both workloads, and all four modes
with identical model, prompt set, output length, request count, warmup, and
concurrency:

```bash
# Regenerate deterministic datasets (stored under benchmarks/datasets/)
.venv/bin/python benchmarks/generate_datasets.py

# Run the full matrix (3 models x 2 workloads x 4 modes = 24 cells)
TRITON_DEFAULT_FP_FUSION=1 .venv/bin/python benchmarks/run_aiperf_cache_matrix.py

# Run a subset while developing
.venv/bin/python benchmarks/run_aiperf_cache_matrix.py \
  --models lfm25 --workloads repeated_prefix --modes off_off,paged_radix \
  --request-count 10 --warmup-request-count 2 \
  --artifact-root artifacts/aiperf_cache

# Resume skipping cells already present in summary_rows.json
.venv/bin/python benchmarks/run_aiperf_cache_matrix.py --resume
```

Configuration lives in `benchmarks/configs/cache_modes.json`: the three model
IDs, the two workload files/endpoints, the four modes, cache settings
(`block_size=16`, `radix_cache_capacity=4096`, LRU), and benchmark settings
(`concurrency=1`, `request_count=10`, `warmup_request_count=2`,
`output_tokens=32`, `min_new_tokens=32`, `device=cuda`, `dtype=float16`,
`gpu_memory_utilization=80`).

Workloads:

- `repeated_prefix` (`benchmarks/datasets/repeated_prefix.jsonl`, raw
  `/v1/completions`): a long shared passage followed by distinct short cases.
  The base passage seeds the cached prefix; new cases are suffix-prefix reuse;
  repeated cases are full-prefix hits. Prompts are chosen so the shared text
  tokenizes as a prefix consistently for all three tokenizers.
- `unrelated_prompts` (`benchmarks/datasets/unrelated_prompts.jsonl`, chat):
  twelve distinct passages with no shared prefix, measuring miss/no-reuse
  behavior and cache overhead.

Each cell launches a fresh server with the selected mode flags, waits for
`/health`, captures `/diagnostics`, runs AIPerf over streaming
`/v1/chat/completions` or `/v1/completions` with `--use-server-token-count`,
captures `/diagnostics` again, and terminates the server. AIPerf timing metrics
come from the profiled requests (excluding warmup), while `/diagnostics` cache
and memory counters include all requests processed by that cell's server,
including warmup requests. Aggregated outputs are written under the artifact
root:

- `summary_rows.json` — incremental rows used by `--resume`
- `summary.json` / `summary.csv` — one row per model/workload/mode
- `summary.md` — human-readable table with deltas vs `off_off` baseline
- `<model>/<workload>/<mode>/` — AIPerf artifacts, server log, and before/after
  diagnostics JSON

Tracked fields include TTFT avg/p50/p90/p99, ITL avg/p50/p90/p99,
end-to-end request latency avg/p50/p90/p99, output token throughput, request
throughput, error rate, prompt/completion token usage, Radix hit rate and
reused prefix tokens, paged peak/allocated/reused/freed blocks and COW copies,
and peak CUDA allocated/reserved memory. Comparing modes against `off_off`
reports TTFT, latency, and throughput deltas honestly so cache overhead and
regressions on unrelated prompts remain visible.

## Local verification and benchmark results

Measured on an NVIDIA GeForce RTX 2050 (4 GiB) with PyTorch 2.16.0+cu132,
CUDA float16, `block_size=16`, `radix_cache_capacity=4096`, concurrency 1,
10 measured requests, 2 warmup requests, 32 completion tokens, and
`min_new_tokens=32`.

### Real-GPU parity, reuse, and cleanup

`artifacts/cache_gpu_verification.json` records a passing run for all 12
model/mode pairs. Greedy output token IDs matched the runtime-free baseline
exactly for every model and mode. Maximum logit differences (atol 0.125,
rtol 0.005) were:

| Model | off_off | paged_only | radix_only | paged_radix |
|---|---:|---:|---:|---:|
| Qwen3.5-0.8B | 0.00000 | 0.02734 | 0.00000 | 0.02734 |
| LFM2.5-350M | 0.00000 | 0.03906 | 0.00000 | 0.03906 |
| Huihui-MoE-0.8B-2E | 0.00000 | 0.06250 | 0.00000 | 0.06250 |

The only logit differences come from paged attention's float32 block-value
accumulation in fp16; argmax matched in all cases. Forward-token counting
proved that a full Radix hit forwarded only the 11 decode tokens (no prompt
tokens), while a 11-token suffix hit forwarded 22 tokens (11 suffix + 11
decode) instead of the full prompt plus decode. Paged modes allocated and
reused blocks, exercised COW copies in combined mode, and closed with
`active_blocks=0`, every allocated block free, radix cache cleared, and zero
active leases.

### AIPerf matrix

All 24 cells completed with error rate 0.0 and 10 profiled requests each.
Repeated-prefix radix modes recorded 91.7% radix hit rate and reused 1521
tokens on Qwen3.5/Huihui-MoE and 1598 on LFM2.5 (tokenizer-dependent prompt
lengths). `unrelated_prompts` recorded 0 hits and 0 reused tokens as expected.
`artifacts/aiperf_cache/summary.md` and `summary.json` contain the complete
metrics; selected results from this single local run (timings from profiled
requests, cache counters include warmup) are:

| Model | Workload | Mode | TTFT ms (Δ%) | ITL ms | Out tok/s | Latency ms (Δ%) | Radix hit % | Reused tok | Paged peak/alloc/reused/freed/COW | Peak GPU MiB alloc/res |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| qwen3-5-0-8b | repeated_prefix | off_off | 416.76 (+0.00) | 23.25 | 28.09 | 1137.41 (+0.00) | - | - | - | 1489.0/1548.0 |
| qwen3-5-0-8b | repeated_prefix | paged_only | 496.04 (+19.02) | 30.76 | 22.04 | 1449.73 (+27.46) | - | - | 12/12/129/141/0 | 1489.6/1548.0 |
| qwen3-5-0-8b | repeated_prefix | radix_only | 32.18 (-92.28) | 23.97 | 41.19 | 775.13 (-31.85) | 91.7 | 1521 | - | 1629.3/1694.0 |
| qwen3-5-0-8b | repeated_prefix | paged_radix | 31.89 (-92.35) | 30.94 | 32.23 | 991.09 (-12.86) | 91.7 | 1521 | 23/23/31/34/16 | 1619.5/1682.0 |
| lfm2-5-350m | repeated_prefix | off_off | 22.51 (+0.00) | 9.62 | 99.28 | 320.63 (+0.00) | - | - | - | 692.7/746.0 |
| lfm2-5-350m | repeated_prefix | paged_only | 26.94 (+19.66) | 17.76 | 55.23 | 577.41 (+80.09) | - | - | 12/12/131/143/0 | 693.3/750.0 |
| lfm2-5-350m | repeated_prefix | radix_only | 8.08 (-64.10) | 9.71 | 102.94 | 309.17 (-3.57) | 91.7 | 1598 | - | 702.8/760.0 |
| lfm2-5-350m | repeated_prefix | paged_radix | 13.94 (-38.08) | 15.95 | 62.72 | 508.41 (+58.56) | 91.7 | 1598 | 24/24/33/36/18 | 692.5/748.0 |
| huihui-moe-0-8b-2e | repeated_prefix | off_off | 53.09 (+0.00) | 30.86 | 31.63 | 1009.77 (+0.00) | - | - | - | 1670.3/1688.0 |
| huihui-moe-0-8b-2e | repeated_prefix | paged_only | 96.77 (+82.28) | 66.19 | 14.88 | 2148.67 (+112.79) | - | - | 12/12/129/141/0 | 1673.7/1682.0 |
| huihui-moe-0-8b-2e | repeated_prefix | radix_only | 21.87 (-58.81) | 28.47 | 35.32 | 904.54 (-10.42) | 91.7 | 1521 | - | 1782.3/1804.0 |
| huihui-moe-0-8b-2e | repeated_prefix | paged_radix | 42.84 (-19.30) | 64.04 | 15.76 | 2028.08 (+100.85) | 91.7 | 1521 | 23/23/31/34/16 | 1692.6/1704.0 |
| qwen3-5-0-8b | unrelated_prompts | off_off | 190.43 (+0.00) | 23.45 | 34.82 | 917.24 (+0.00) | - | - | - | 1483.3/1548.0 |
| qwen3-5-0-8b | unrelated_prompts | paged_only | 200.69 (+5.39) | 31.02 | 27.48 | 1162.45 (+26.73) | - | - | 7/7/69/76/0 | 1483.6/1550.0 |
| qwen3-5-0-8b | unrelated_prompts | radix_only | 191.59 (+0.61) | 24.99 | 33.05 | 966.36 (+5.36) | 0.0 | 0 | - | 1720.9/1784.0 |
| qwen3-5-0-8b | unrelated_prompts | paged_radix | 193.65 (+1.69) | 28.18 | 29.93 | 1067.12 (+16.34) | 0.0 | 0 | 56/56/29/32/9 | 1721.2/1784.0 |
| lfm2-5-350m | unrelated_prompts | off_off | 16.58 (+0.00) | 10.17 | 95.94 | 331.83 (+0.00) | - | - | - | 688.9/744.0 |
| lfm2-5-350m | unrelated_prompts | paged_only | 28.02 (+68.95) | 12.78 | 75.13 | 424.26 (+27.85) | - | - | 7/7/69/76/0 | 689.1/744.0 |
| lfm2-5-350m | unrelated_prompts | radix_only | 16.23 (-2.13) | 10.41 | 93.83 | 339.05 (+2.18) | 0.0 | 0 | - | 698.6/754.0 |
| lfm2-5-350m | unrelated_prompts | paged_radix | 18.18 (+9.64) | 12.36 | 79.34 | 401.50 (+20.99) | 0.0 | 0 | 56/56/32/35/12 | 699.5/756.0 |
| huihui-moe-0-8b-2e | unrelated_prompts | off_off | 40.90 (+0.00) | 28.08 | 35.05 | 911.23 (+0.00) | - | - | - | 1661.5/1674.0 |
| huihui-moe-0-8b-2e | unrelated_prompts | paged_only | 76.33 (+86.62) | 48.30 | 20.31 | 1573.77 (+72.71) | - | - | 7/7/69/76/0 | 1662.3/1674.0 |
| huihui-moe-0-8b-2e | unrelated_prompts | radix_only | 44.38 (+8.50) | 29.48 | 33.33 | 958.27 (+5.16) | 0.0 | 0 | - | 1749.0/1764.0 |
| huihui-moe-0-8b-2e | unrelated_prompts | paged_radix | 68.05 (+66.37) | 47.40 | 20.78 | 1537.57 (+68.73) | 0.0 | 0 | 56/56/29/32/9 | 1751.5/1768.0 |

Key findings and regressions:

- **Radix pays off on repeated prefixes.** TTFT dropped by 92% on Qwen3.5,
  64% on LFM2.5, and 59% on Huihui-MoE; end-to-end latency improved by 32%,
  3.6%, and 10.4% respectively. Full and suffix hits avoided prompt prefill
  and reused the expected tokens.
- **Pure-PyTorch PagedAttention adds overhead here.** Paged-only increased
  latency by 27-113% on repeated prefixes and 27-73% on unrelated prompts;
  per-block attention and masking loops outweigh block savings on these small,
  short-output workloads.
- **Combined mode gets prefix reuse but still pays paged decode cost.** It
  recorded the same 91.7% hit rate and reused tokens as radix-only, but
  latency was 28-124% worse than radix-only on repeated prefixes (10-60%
  worse on unrelated prompts) and exceeded `off_off` on LFM2.5 (+58.6%) and
  Huihui-MoE (+100.9%). Qwen3.5 stayed 12.9% faster than `off_off` overall
  because of its much larger prompt-prefill savings.
- **Unrelated prompts neither benefit nor hit the cache.** Radix-only had
  0.0% hit rate, and radix/combined incurred snapshot and memory overhead
  (roughly +2-5% latency for radix-only; PagedAttention dominated combined
  regressions). Peak GPU allocation was up to ~238 MiB higher when radix
  snapshots were retained, mostly +10-238 MiB across cached cells (LFM
  repeated combined was about even).
- **Traffic was tiny and serialized.** These 10-request measurements are
  indicative rather than statistically robust; the server runs one request at
  a time and does not batch or schedule concurrently.
