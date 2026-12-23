# Phase 2 Cache Profiling Report

- Generated: 2026-12-23 11:57:43 UTC
- Artifact root: `/home/rdx/Projects/nerona/artifacts/profiling_phase2`
- Models profiled: `qwen35` (Qwen/Qwen3.5-0.8B), `lfm25` (LiquidAI/LFM2.5-350M), `huihui-moe` (huihui-ai/Huihui-MoE-0.8B-2E)
- Modes: `off_off` (contiguous KV + no radix baseline), `paged_only` (paged KV + no radix), `radix_only` (contiguous KV + radix), `paged_radix` (paged KV + radix).

## 1. Scope, method, and Phase 1 context

This Phase 2 investigation profiles the inference implementation **without editing inference code**. All new tooling lives under `benchmarks/` (generation-mirroring profiling driver, monkeypatch instrumentation, per-cell worker, orchestrator, GPU microbenchmark, and this analyzer). Existing Phase 1 validation artifacts under `artifacts/aiperf_cache/validation_100/` were left untouched.

The profiling driver mirrors `engine/generation.py` request preparation, radix lookup/restore/insert/release, cache updates, greedy sampling, and decode loop; generated tokens were validated against the reference `generate` path and deterministic repeats. Four scenarios per mode are covered: `repeated_prefix_cold` (shared base prompt, no suffix, cold runtime), `repeated_prefix_suffix` (base prompt seeded then base + suffix target), `repeated_prefix_full` (same base prompt target after seeding), and `unrelated_prompt_cold` (fresh runtime, chat-formatted unrelated prompt).

Workload settings preserve the Phase 1 context: deterministic 12-row datasets (`repeated_prefix.jsonl`, `unrelated_prompts.jsonl`), concurrency 1, 32 output tokens, `min_new_tokens=32`, streaming, `block_size=16`, radix capacity 4096, LRU eviction, equivalent server flags (`--device cuda --dtype float16 --gpu-memory-utilization 80 --min-new-tokens 32 --block-size 16 --radix-cache-capacity 4096 --log-level warning`), and env `TRITON_DEFAULT_FP_FUSION=1 PYTHONUNBUFFERED=1`.

**Measurement split:** timing and method-instrumentation phases run the full 32-output-token request (2 timing repeats per scenario and median aggregation, plus CUDA-event timestamps on the same stream); PyTorch-profiler traces and Nsight Systems captures use 4 output tokens (3 decode steps) to control trace size while preserving phase structure. Phase ranges are annotated for `PREFILL`, `SAMPLE0`, `DECODE`, and `CLEANUP` via `torch.profiler.record_function` (plus NVTX; confirmed present in Chrome traces and Nsight reports). Trace/nsys phase CPU host ranges cover host-side dispatch; synchronization waits occur outside the host NVTX range, so Nsight's projected GPU time and PyTorch GPU-kernel attribution are used for GPU execution, while timing-phase wall times include boundary synchronization.

**Phase 1 caveats retained:** the Phase 1 100-request dataset wrap causes repeated-prefix reuse after the first 12 requests (109/110 radix hits), and makes unrelated-prompt radix cells not pure no-reuse (98/110 hits). The paged block pool has `max_blocks=null` and no capacity-eviction counter; Phase 1 counters `freed_blocks` count release-to-pool transitions, `reused_blocks` count allocations from the free pool, and `allocated_blocks` count ever-created blocks. In contrast, each Phase 2 scenario uses a fresh runtime, so `unrelated_prompt_cold` has no cross-request radix reuse and isolates cold behavior.

### Phase 1 validation context (preserved)

Source: `artifacts/aiperf_cache/validation_100/summary.json` (schema `nerona.aiperf.cache_matrix.v1`). Phase 1 timed the server end-to-end over 100 requests per cell; values are for context only and are not directly comparable in absolute terms to this host's currently throttled profiling runs.

| Model ID | Workload | Mode | Latency ms | TTFT ms | ITL ms | Δ latency | Δ TTFT | Radix hits | Full hits | Suffix hits | Misses |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LiquidAI/LFM2.5-350M | repeated_prefix | off_off | 349.53 | 23.98 | 10.50 | +0.0% | +0.0% | 0 | 0 | 0 | 0 |
| LiquidAI/LFM2.5-350M | repeated_prefix | paged_only | 583.20 | 28.86 | 17.88 | +66.8% | +20.3% | 0 | 0 | 0 | 0 |
| LiquidAI/LFM2.5-350M | repeated_prefix | paged_radix | 575.68 | 2.90 | 18.48 | +64.7% | -87.9% | 109 | 103 | 6 | 1 |
| LiquidAI/LFM2.5-350M | repeated_prefix | radix_only | 327.83 | 2.81 | 10.48 | -6.2% | -88.3% | 109 | 103 | 6 | 1 |
| LiquidAI/LFM2.5-350M | unrelated_prompts | off_off | 343.57 | 16.77 | 10.54 | +0.0% | +0.0% | 0 | 0 | 0 | 0 |
| LiquidAI/LFM2.5-350M | unrelated_prompts | paged_only | 478.55 | 20.28 | 14.78 | +39.3% | +20.9% | 0 | 0 | 0 | 0 |
| LiquidAI/LFM2.5-350M | unrelated_prompts | paged_radix | 444.57 | 3.19 | 14.24 | +29.4% | -81.0% | 98 | 98 | 0 | 12 |
| LiquidAI/LFM2.5-350M | unrelated_prompts | radix_only | 339.53 | 2.97 | 10.86 | -1.2% | -82.3% | 98 | 98 | 0 | 12 |
| Qwen/Qwen3.5-0.8B | repeated_prefix | off_off | 1192.41 | 415.17 | 25.07 | +0.0% | +0.0% | 0 | 0 | 0 | 0 |
| Qwen/Qwen3.5-0.8B | repeated_prefix | paged_only | 1443.96 | 428.05 | 32.77 | +21.1% | +3.1% | 0 | 0 | 0 | 0 |
| Qwen/Qwen3.5-0.8B | repeated_prefix | paged_radix | 1050.55 | 3.59 | 33.77 | -11.9% | -99.1% | 109 | 103 | 6 | 1 |
| Qwen/Qwen3.5-0.8B | repeated_prefix | radix_only | 771.29 | 3.57 | 24.77 | -35.3% | -99.1% | 109 | 103 | 6 | 1 |
| Qwen/Qwen3.5-0.8B | unrelated_prompts | off_off | 967.74 | 193.06 | 24.99 | +0.0% | +0.0% | 0 | 0 | 0 | 0 |
| Qwen/Qwen3.5-0.8B | unrelated_prompts | paged_only | 1127.67 | 199.30 | 29.95 | +16.5% | +3.2% | 0 | 0 | 0 | 0 |
| Qwen/Qwen3.5-0.8B | unrelated_prompts | paged_radix | 953.20 | 6.89 | 30.53 | -1.5% | -96.4% | 98 | 98 | 0 | 12 |
| Qwen/Qwen3.5-0.8B | unrelated_prompts | radix_only | 817.69 | 6.82 | 26.16 | -15.5% | -96.5% | 98 | 98 | 0 | 12 |
| huihui-ai/Huihui-MoE-0.8B-2E | repeated_prefix | off_off | 1109.25 | 56.58 | 33.96 | +0.0% | +0.0% | 0 | 0 | 0 | 0 |
| huihui-ai/Huihui-MoE-0.8B-2E | repeated_prefix | paged_only | 2162.32 | 102.62 | 66.44 | +94.9% | +81.4% | 0 | 0 | 0 | 0 |
| huihui-ai/Huihui-MoE-0.8B-2E | repeated_prefix | paged_radix | 2032.00 | 3.36 | 65.44 | +83.2% | -94.1% | 109 | 103 | 6 | 1 |
| huihui-ai/Huihui-MoE-0.8B-2E | repeated_prefix | radix_only | 1061.39 | 3.00 | 34.14 | -4.3% | -94.7% | 109 | 103 | 6 | 1 |
| huihui-ai/Huihui-MoE-0.8B-2E | unrelated_prompts | off_off | 1022.20 | 50.36 | 31.35 | +0.0% | +0.0% | 0 | 0 | 0 | 0 |
| huihui-ai/Huihui-MoE-0.8B-2E | unrelated_prompts | paged_only | 1575.09 | 66.81 | 48.65 | +54.1% | +32.7% | 0 | 0 | 0 | 0 |
| huihui-ai/Huihui-MoE-0.8B-2E | unrelated_prompts | paged_radix | 1454.61 | 3.81 | 46.80 | +42.3% | -92.4% | 98 | 98 | 0 | 12 |
| huihui-ai/Huihui-MoE-0.8B-2E | unrelated_prompts | radix_only | 1019.59 | 3.94 | 32.76 | -0.3% | -92.2% | 98 | 98 | 0 | 12 |

## 2. Hardware, telemetry, and GPU microbenchmark

- Device(s): cuda (float16, CUDA). Telemetry samples aggregated across worker phases: 4291.
- Observed P-states: `{'P5': 4189, 'P8': 46, 'P3': 56}`; throttle reasons: `{'SW_POWER_CAP': 4291, 'UNKNOWN_0x400': 4159, 'SW_THERMAL_SLOWDOWN': 1371}`.
- Observed SM clock range: `[210.0, 1747.0]` MHz; memory clock range: `[375.0, 5486.0]` MHz; power range: `[7.5, 28.702]` W; temperature range: `[48.0, 65.0]` °C; GPU utilization range: `[0.0, 100.0]`%.

**Telemetry caveat:** this host's GPU transitions between idle P8 and load P5 under the power cap (`SW_POWER_CAP`, plus an unmapped throttle bit reported as `UNKNOWN_0x400`) and cannot lock clocks without root. Absolute timings therefore differ from Phase 1 and may drift over time; repeated timing medians and within-run paged-vs-contiguous comparisons are the valid basis for relative conclusions. Hardware performance counters are unavailable: `ncu` fails with `ERR_NVGPUCTRPERM` and Nsight Systems GPU metrics are unsupported on this GA107/driver combination. Evidence below therefore combines Nsight Systems CUDA/NVTX reports, PyTorch profiler traces, method instrumentation, NVML telemetry, and GPU microbenchmarks.

### GPU microbenchmark (clock/bandwidth context)

**Before** — device `NVIDIA GeForce RTX 2050`, CC [8, 6], 16 SMs, L2 n/a, telemetry P-states `{'P8': 3, 'P5': 4}`, clocks SM `{'min': 210.0, 'max': 1747.0, 'mean': 1088.286}`, mem `{'min': 375.0, 'max': 780.0, 'mean': 606.429}`.

| Benchmark | Median ms | Min ms | Median GB/s | Peak obs GB/s | Median TFLOP/s | Peak obs TFLOP/s / launch |
| --- | --- | --- | --- | --- | --- | --- |
| copy_1MiB_fp16 | 0.213 | 0.207 | 9.8 | 10.1 | — | — |
| copy_16MiB_fp16 | 3.418 | 3.407 | 9.8 | 9.8 | — | — |
| copy_64MiB_fp16 | 13.682 | 13.652 | 9.8 | 9.8 | — | — |
| copy_256MiB_fp16 | 54.731 | 54.689 | 9.8 | 9.8 | — | — |
| read_sum_64MiB_fp16 | 6.459 | 6.441 | 10.4 | 10.4 | — | — |
| write_fill_64MiB_fp16 | 6.559 | 6.491 | 10.2 | 10.3 | — | — |
| matmul_512_fp16 | 0.149 | 0.147 | — | — | 1.80 | 1.82 |
| matmul_1024_fp16 | 1.101 | 1.091 | — | — | 1.95 | 1.97 |
| matmul_2048_fp16 | 13.237 | 12.712 | — | — | 1.30 | 1.35 |
| tiny_kernel_launch | — | — | — | — | async launch 2.99 µs | stream 3.40 µs; wall+sync 3.00 µs |

**After** — device `NVIDIA GeForce RTX 2050`, CC [8, 6], 16 SMs, L2 n/a, telemetry P-states `{'P8': 3, 'P5': 6}`, clocks SM `{'min': 735.0, 'max': 1747.0, 'mean': 1377.222}`, mem `{'min': 780.0, 'max': 780.0, 'mean': 780.0}`.

| Benchmark | Median ms | Min ms | Median GB/s | Peak obs GB/s | Median TFLOP/s | Peak obs TFLOP/s / launch |
| --- | --- | --- | --- | --- | --- | --- |
| copy_1MiB_fp16 | 0.212 | 0.208 | 9.9 | 10.1 | — | — |
| copy_16MiB_fp16 | 3.418 | 3.409 | 9.8 | 9.8 | — | — |
| copy_64MiB_fp16 | 13.677 | 13.647 | 9.8 | 9.8 | — | — |
| copy_256MiB_fp16 | 54.674 | 54.610 | 9.8 | 9.8 | — | — |
| read_sum_64MiB_fp16 | 6.471 | 6.446 | 10.4 | 10.4 | — | — |
| write_fill_64MiB_fp16 | 6.542 | 6.469 | 10.3 | 10.4 | — | — |
| matmul_512_fp16 | 0.151 | 0.149 | — | — | 1.78 | 1.80 |
| matmul_1024_fp16 | 1.097 | 1.090 | — | — | 1.96 | 1.97 |
| matmul_2048_fp16 | 13.450 | 11.828 | — | — | 1.28 | 1.45 |
| tiny_kernel_launch | — | — | — | — | async launch 3.34 µs | stream 3.41 µs; wall+sync 3.35 µs |

## 3. Per-model profiling results

### 3.1 Model `qwen35` (Qwen/Qwen3.5-0.8B)

Architecture context: 24 decoder layers in a 3:1 hybrid layout: 18 linear-attention (GatedDeltaNet) layers whose `_recurrent_gated_delta_rule` loops over sequence length in Python with per-token FP32 state elementwise/reduction ops, plus 6 full-attention layers that use the injected KV cache.

Instrumentation-derived cached-attention layer activity: `repeated_prefix_cold`: 186 `PagedKVCache.attend` calls in 31 decode steps (≈6.00 calls/decode step); `repeated_prefix_suffix`: 186 `PagedKVCache.attend` calls in 31 decode steps (≈6.00 calls/decode step).

Validation against `generate` / deterministic repeats: `off_off` 4/4 scenarios matched reference; `paged_only` 4/4 scenarios matched reference; `radix_only` 4/4 scenarios matched reference; `paged_radix` 4/4 scenarios matched reference.

#### Timing (full 32-token requests; median of repeats where available)

| Scenario | Mode | Total ms | Total CV% | Prefill ms | Decode ms | ITL ms | TTFT ms | CUDA-event total ms | CUDA-event decode ms | Decode steps | Repeats |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| repeated_prefix_cold | off_off | 8815.84 | 0.3 | 3313.08 | 5501.57 | 177.470 | 3314.21 | 8814.81 | 5501.41 | 31 | 2 |
| repeated_prefix_suffix | off_off | 9146.81 | 0.0 | 3638.99 | 5507.20 | 177.652 | 3639.57 | 9146.34 | 5507.05 | 31 | 2 |
| repeated_prefix_full | off_off | 9147.40 | 0.0 | 3639.18 | 5507.60 | 177.664 | 3639.74 | 9146.93 | 5507.44 | 31 | 2 |
| unrelated_prompt_cold | off_off | 7207.70 | 0.1 | 1741.22 | 5465.82 | 176.317 | 1741.83 | 7207.21 | 5465.66 | 31 | 2 |
| repeated_prefix_cold | paged_only | 9253.68 | 7.9 | 3703.87 | 5547.87 | 178.964 | 3705.41 | 9252.64 | 5547.90 | 31 | 2 |
| repeated_prefix_suffix | paged_only | 5975.84 | 86.6 | 2100.60 | 3874.30 | 124.978 | 2101.30 | 5975.50 | 3874.32 | 31 | 2 |
| repeated_prefix_full | paged_only | 6088.89 | 103.1 | 2088.39 | 3999.42 | 129.013 | 2089.18 | 6088.49 | 3999.42 | 31 | 2 |
| unrelated_prompt_cold | paged_only | 7254.26 | 0.1 | 1747.11 | 5506.00 | 177.613 | 1747.98 | 7253.83 | 5506.01 | 31 | 2 |
| repeated_prefix_cold | radix_only | 9233.24 | 8.7 | 3706.95 | 5524.51 | 178.210 | 3708.62 | 9231.94 | 5524.47 | 31 | 2 |
| repeated_prefix_suffix | radix_only | 4339.13 | 76.6 | 485.66 | 3852.48 | 124.274 | 486.57 | 4338.73 | 3852.45 | 31 | 2 |
| repeated_prefix_full | radix_only | 2927.92 | 138.1 | 2.62 | 2924.64 | 94.343 | 3.21 | 2927.51 | 2924.60 | 31 | 2 |
| unrelated_prompt_cold | radix_only | 7181.04 | 1.5 | 1696.57 | 5483.52 | 176.888 | 1697.42 | 7180.56 | 5483.47 | 31 | 2 |
| repeated_prefix_cold | paged_radix | 8907.67 | 0.8 | 3369.07 | 5536.85 | 178.608 | 3370.63 | 8906.42 | 5536.76 | 31 | 2 |
| repeated_prefix_suffix | paged_radix | 3632.33 | 131.4 | 305.31 | 3325.65 | 107.279 | 306.55 | 3631.87 | 3325.55 | 31 | 2 |
| repeated_prefix_full | paged_radix | 4516.67 | 45.9 | 2.63 | 4513.22 | 145.588 | 3.25 | 4516.18 | 4513.14 | 31 | 2 |
| unrelated_prompt_cold | paged_radix | 7600.10 | 8.8 | 2090.09 | 5508.68 | 177.699 | 2091.23 | 7599.34 | 5508.58 | 31 | 2 |

#### Mode comparison deltas (timing medians)

| Scenario | Comparison | Δ Total | Δ Prefill | Δ Decode | Δ ITL | Δ TTFT | Δ CUDA decode |
| --- | --- | --- | --- | --- | --- | --- | --- |
| repeated_prefix_cold | paged_only vs off_off | +437.84 ms (+5.0%) | +390.80 ms (+11.8%) | +46.30 ms (+0.8%) | +1.49 ms (+0.8%) | +391.20 ms (+11.8%) | +46.49 ms (+0.8%) |
| repeated_prefix_suffix | paged_only vs off_off | -3170.97 ms (-34.7%) | -1538.39 ms (-42.3%) | -1632.89 ms (-29.6%) | -52.67 ms (-29.6%) | -1538.27 ms (-42.3%) | -1632.72 ms (-29.6%) |
| repeated_prefix_full | paged_only vs off_off | -3058.51 ms (-33.4%) | -1550.79 ms (-42.6%) | -1508.18 ms (-27.4%) | -48.65 ms (-27.4%) | -1550.56 ms (-42.6%) | -1508.02 ms (-27.4%) |
| unrelated_prompt_cold | paged_only vs off_off | +46.56 ms (+0.6%) | +5.89 ms (+0.3%) | +40.18 ms (+0.7%) | +1.30 ms (+0.7%) | +6.15 ms (+0.4%) | +40.35 ms (+0.7%) |
| repeated_prefix_cold | paged_radix vs radix_only | -325.57 ms (-3.5%) | -337.88 ms (-9.1%) | +12.34 ms (+0.2%) | +0.40 ms (+0.2%) | -337.99 ms (-9.1%) | +12.29 ms (+0.2%) |
| repeated_prefix_suffix | paged_radix vs radix_only | -706.79 ms (-16.3%) | -180.35 ms (-37.1%) | -526.84 ms (-13.7%) | -17.00 ms (-13.7%) | -180.02 ms (-37.0%) | -526.89 ms (-13.7%) |
| repeated_prefix_full | paged_radix vs radix_only | +1588.75 ms (+54.3%) | +0.01 ms (+0.3%) | +1588.58 ms (+54.3%) | +51.24 ms (+54.3%) | +0.04 ms (+1.4%) | +1588.53 ms (+54.3%) |
| unrelated_prompt_cold | paged_radix vs radix_only | +419.06 ms (+5.8%) | +393.52 ms (+23.2%) | +25.16 ms (+0.5%) | +0.81 ms (+0.5%) | +393.81 ms (+23.2%) | +25.10 ms (+0.5%) |
| repeated_prefix_cold | radix_only vs off_off | +417.40 ms (+4.7%) | +393.88 ms (+11.9%) | +22.94 ms (+0.4%) | +0.74 ms (+0.4%) | +394.41 ms (+11.9%) | +23.05 ms (+0.4%) |
| repeated_prefix_suffix | radix_only vs off_off | -4807.69 ms (-52.6%) | -3153.33 ms (-86.7%) | -1654.72 ms (-30.0%) | -53.38 ms (-30.0%) | -3153.00 ms (-86.6%) | -1654.60 ms (-30.0%) |
| repeated_prefix_full | radix_only vs off_off | -6219.48 ms (-68.0%) | -3636.55 ms (-99.9%) | -2582.95 ms (-46.9%) | -83.32 ms (-46.9%) | -3636.53 ms (-99.9%) | -2582.84 ms (-46.9%) |
| unrelated_prompt_cold | radix_only vs off_off | -26.66 ms (-0.4%) | -44.65 ms (-2.6%) | +17.70 ms (+0.3%) | +0.57 ms (+0.3%) | -44.42 ms (-2.5%) | +17.81 ms (+0.3%) |
| repeated_prefix_cold | paged_radix vs paged_only | -346.01 ms (-3.7%) | -334.80 ms (-9.0%) | -11.03 ms (-0.2%) | -0.36 ms (-0.2%) | -334.78 ms (-9.0%) | -11.15 ms (-0.2%) |
| repeated_prefix_suffix | paged_radix vs paged_only | -2343.51 ms (-39.2%) | -1795.28 ms (-85.5%) | -548.66 ms (-14.2%) | -17.70 ms (-14.2%) | -1794.75 ms (-85.4%) | -548.77 ms (-14.2%) |
| repeated_prefix_full | paged_radix vs paged_only | -1572.22 ms (-25.8%) | -2085.76 ms (-99.9%) | +513.81 ms (+12.8%) | +16.57 ms (+12.8%) | -2085.93 ms (-99.8%) | +513.71 ms (+12.8%) |
| unrelated_prompt_cold | paged_radix vs paged_only | +345.84 ms (+4.8%) | +342.98 ms (+19.6%) | +2.68 ms (+0.0%) | +0.09 ms (+0.0%) | +343.25 ms (+19.6%) | +2.56 ms (+0.0%) |
| repeated_prefix_cold | paged_radix vs off_off | +91.83 ms (+1.0%) | +56.00 ms (+1.7%) | +35.28 ms (+0.6%) | +1.14 ms (+0.6%) | +56.42 ms (+1.7%) | +35.34 ms (+0.6%) |
| repeated_prefix_suffix | paged_radix vs off_off | -5514.48 ms (-60.3%) | -3333.67 ms (-91.6%) | -2181.55 ms (-39.6%) | -70.37 ms (-39.6%) | -3333.02 ms (-91.6%) | -2181.49 ms (-39.6%) |
| repeated_prefix_full | paged_radix vs off_off | -4630.73 ms (-50.6%) | -3636.55 ms (-99.9%) | -994.37 ms (-18.1%) | -32.08 ms (-18.1%) | -3636.49 ms (-99.9%) | -994.31 ms (-18.1%) |
| unrelated_prompt_cold | paged_radix vs off_off | +392.40 ms (+5.4%) | +348.87 ms (+20.0%) | +42.86 ms (+0.8%) | +1.38 ms (+0.8%) | +349.40 ms (+20.1%) | +42.91 ms (+0.8%) |

#### Radix scenario/hit coverage

| Mode | Scenario | Prompt tokens | Output tokens | Lookup hit | Matched tokens | Suffix tokens | Full hit | Radix miss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| radix_only | repeated_prefix_cold | 132 | 32 | False | 0 | 132 | False | True |
| radix_only | repeated_prefix_suffix | 146 | 32 | True | 132 | 14 | False | False |
| radix_only | repeated_prefix_full | 146 | 32 | True | 146 | 0 | True | False |
| radix_only | unrelated_prompt_cold | 69 | 32 | False | 0 | 69 | False | True |
| paged_radix | repeated_prefix_cold | 132 | 32 | False | 0 | 132 | False | True |
| paged_radix | repeated_prefix_suffix | 146 | 32 | True | 132 | 14 | False | False |
| paged_radix | repeated_prefix_full | 146 | 32 | True | 146 | 0 | True | False |
| paged_radix | unrelated_prompt_cold | 69 | 32 | False | 0 | 69 | False | True |

#### Per-operation instrumentation (target 32-output-token request)

Monkeypatched Python method timers split inclusive and self time by phase. `self_ms` subtracts only time inside other instrumented cache/runtime method annotations, not ordinary PyTorch operator dispatch or Python work inside the method, so inclusive time is the method-cost measure and trace CPU-op tables provide the operator breakdown. Only target-request methods after seed execution are counted.

| Mode | Scenario | Top methods by inclusive CPU time |
| --- | --- | --- |
| off_off | repeated_prefix_cold | attention.cached_attention (192 calls; incl 311.05 ms; self 2.91 ms); attention.dense_causal_attention (192 calls; incl 243.00 ms; self 176.68 ms); attention._repeat_kv (384 calls; incl 66.32 ms; self 66.32 ms); ContiguousKVCache.update (192 calls; incl 65.14 ms; self 65.14 ms); state.release_state (1 calls; incl 0.03 ms; self 0.01 ms); ContiguousKVCache.release (1 calls; incl 0.02 ms; self 0.02 ms) |
| off_off | repeated_prefix_suffix | attention.cached_attention (192 calls; incl 178.82 ms; self 3.05 ms); attention.dense_causal_attention (192 calls; incl 107.72 ms; self 36.59 ms); attention._repeat_kv (384 calls; incl 71.12 ms; self 71.12 ms); ContiguousKVCache.update (192 calls; incl 68.05 ms; self 68.05 ms); state.release_state (1 calls; incl 0.03 ms; self 0.01 ms); ContiguousKVCache.release (1 calls; incl 0.02 ms; self 0.02 ms) |
| off_off | repeated_prefix_full | attention.cached_attention (192 calls; incl 178.85 ms; self 3.12 ms); attention.dense_causal_attention (192 calls; incl 108.16 ms; self 37.20 ms); attention._repeat_kv (384 calls; incl 70.96 ms; self 70.96 ms); ContiguousKVCache.update (192 calls; incl 67.57 ms; self 67.57 ms); state.release_state (1 calls; incl 0.03 ms; self 0.01 ms); ContiguousKVCache.release (1 calls; incl 0.02 ms; self 0.02 ms) |
| off_off | unrelated_prompt_cold | attention.cached_attention (192 calls; incl 283.95 ms; self 2.94 ms); attention.dense_causal_attention (192 calls; incl 213.75 ms; self 145.79 ms); attention._repeat_kv (384 calls; incl 67.96 ms; self 67.96 ms); ContiguousKVCache.update (192 calls; incl 67.25 ms; self 67.25 ms); state.release_state (1 calls; incl 0.03 ms; self 0.01 ms); ContiguousKVCache.release (1 calls; incl 0.02 ms; self 0.02 ms) |
| paged_only | repeated_prefix_cold | attention.cached_attention (192 calls; incl 1022.13 ms; self 2.60 ms); PagedKVCache.attend (192 calls; incl 1019.53 ms; self 718.84 ms); paged._expand_kv_heads (3720 calls; incl 248.68 ms; self 248.68 ms); PagedKVCache._append_layer (192 calls; incl 50.52 ms; self 48.02 ms); PagedBlockManager.refcount (229 calls; incl 2.04 ms; self 1.65 ms); PagedBlockManager.get (2329 calls; incl 2.00 ms; self 2.00 ms); state.release_state (1 calls; incl 0.37 ms; self 0.01 ms) |
| paged_only | repeated_prefix_suffix | attention.cached_attention (192 calls; incl 535.99 ms; self 2.33 ms); PagedKVCache.attend (192 calls; incl 533.65 ms; self 402.52 ms); paged._expand_kv_heads (4056 calls; incl 96.26 ms; self 96.26 ms); PagedKVCache._append_layer (192 calls; incl 33.43 ms; self 30.73 ms); PagedBlockManager.refcount (234 calls; incl 2.16 ms; self 1.78 ms); PagedBlockManager.get (2508 calls; incl 1.96 ms; self 1.96 ms); PagedBlockManager.record_append (192 calls; incl 0.35 ms; self 0.35 ms) |
| paged_only | repeated_prefix_full | attention.cached_attention (192 calls; incl 876.71 ms; self 2.44 ms); PagedKVCache.attend (192 calls; incl 874.26 ms; self 656.40 ms); paged._expand_kv_heads (4056 calls; incl 162.92 ms; self 162.92 ms); PagedKVCache._append_layer (192 calls; incl 53.40 ms; self 50.84 ms); PagedBlockManager.refcount (234 calls; incl 2.10 ms; self 1.71 ms); PagedBlockManager.get (2508 calls; incl 2.04 ms; self 2.04 ms); state.release_state (1 calls; incl 0.38 ms; self 0.01 ms) |
| paged_only | unrelated_prompt_cold | attention.cached_attention (192 calls; incl 535.98 ms; self 3.29 ms); PagedKVCache.attend (192 calls; incl 532.69 ms; self 433.26 ms); paged._expand_kv_heads (2208 calls; incl 73.37 ms; self 73.37 ms); PagedKVCache._append_layer (192 calls; incl 25.00 ms; self 21.64 ms); PagedBlockManager.refcount (209 calls; incl 2.74 ms; self 2.29 ms); PagedBlockManager.get (1529 calls; incl 1.67 ms; self 1.67 ms); PagedBlockManager.record_append (192 calls; incl 0.42 ms; self 0.42 ms) |
| radix_only | repeated_prefix_cold | attention.cached_attention (192 calls; incl 304.07 ms; self 5.27 ms); attention.dense_causal_attention (192 calls; incl 252.00 ms; self 200.41 ms); attention._repeat_kv (384 calls; incl 51.60 ms; self 51.60 ms); ContiguousKVCache.update (192 calls; incl 46.80 ms; self 46.80 ms); CacheRuntime.insert_prefix (1 calls; incl 39.85 ms; self 0.03 ms); runtime.snapshot_state (1 calls; incl 39.76 ms; self 39.74 ms); state.release_state (1 calls; incl 0.06 ms; self 0.03 ms) |
| radix_only | repeated_prefix_suffix | attention.cached_attention (192 calls; incl 171.82 ms; self 6.79 ms); attention.dense_causal_attention (192 calls; incl 123.20 ms; self 74.61 ms); attention._repeat_kv (384 calls; incl 48.59 ms; self 48.59 ms); ContiguousKVCache.update (192 calls; incl 41.83 ms; self 41.83 ms); CacheRuntime.insert_prefix (1 calls; incl 40.98 ms; self 0.04 ms); runtime.snapshot_state (1 calls; incl 40.81 ms; self 40.79 ms); state.restore_state (1 calls; incl 0.60 ms; self 0.60 ms) |
| radix_only | repeated_prefix_full | attention.cached_attention (186 calls; incl 170.81 ms; self 6.30 ms); attention.dense_causal_attention (186 calls; incl 119.95 ms; self 69.96 ms); attention._repeat_kv (372 calls; incl 49.99 ms; self 49.99 ms); ContiguousKVCache.update (186 calls; incl 44.55 ms; self 44.55 ms); state.restore_state (1 calls; incl 0.62 ms; self 0.61 ms); CacheRuntime.lookup_prefix (1 calls; incl 0.14 ms; self 0.01 ms); RadixPrefixCache.lookup (1 calls; incl 0.13 ms; self 0.11 ms) |
| radix_only | unrelated_prompt_cold | attention.cached_attention (192 calls; incl 287.83 ms; self 6.63 ms); attention.dense_causal_attention (192 calls; incl 236.39 ms; self 185.13 ms); attention._repeat_kv (384 calls; incl 51.25 ms; self 51.25 ms); ContiguousKVCache.update (192 calls; incl 44.81 ms; self 44.81 ms); CacheRuntime.insert_prefix (1 calls; incl 4.31 ms; self 0.03 ms); runtime.snapshot_state (1 calls; incl 4.20 ms; self 4.18 ms); CacheRuntime.lookup_prefix (1 calls; incl 0.07 ms; self 0.04 ms) |
| paged_radix | repeated_prefix_cold | attention.cached_attention (192 calls; incl 1012.93 ms; self 2.27 ms); PagedKVCache.attend (192 calls; incl 1010.66 ms; self 706.01 ms); paged._expand_kv_heads (3720 calls; incl 251.42 ms; self 251.42 ms); PagedKVCache._append_layer (192 calls; incl 51.94 ms; self 49.39 ms); CacheRuntime.insert_prefix (1 calls; incl 3.84 ms; self 0.01 ms); runtime.snapshot_state (1 calls; incl 3.78 ms; self 3.74 ms); PagedBlockManager.refcount (229 calls; incl 2.01 ms; self 1.65 ms) |
| paged_radix | repeated_prefix_suffix | attention.cached_attention (192 calls; incl 882.24 ms; self 3.36 ms); PagedKVCache.attend (192 calls; incl 878.88 ms; self 688.37 ms); paged._expand_kv_heads (4056 calls; incl 150.55 ms; self 150.55 ms); CacheRuntime.insert_prefix (1 calls; incl 61.02 ms; self 0.05 ms); runtime.snapshot_state (1 calls; incl 60.82 ms; self 60.76 ms); PagedKVCache._append_layer (192 calls; incl 38.04 ms; self 34.14 ms); PagedBlockManager.refcount (195 calls; incl 2.87 ms; self 2.35 ms) |
| paged_radix | repeated_prefix_full | attention.cached_attention (186 calls; incl 781.08 ms; self 3.25 ms); PagedKVCache.attend (186 calls; incl 777.83 ms; self 598.37 ms); paged._expand_kv_heads (3936 calls; incl 142.33 ms; self 142.33 ms); PagedKVCache._append_layer (186 calls; incl 35.20 ms; self 31.69 ms); PagedBlockManager.refcount (184 calls; incl 2.70 ms; self 2.24 ms); PagedBlockManager.get (2340 calls; incl 2.53 ms; self 2.53 ms); state.restore_state (1 calls; incl 0.68 ms; self 0.62 ms) |
| paged_radix | unrelated_prompt_cold | attention.cached_attention (192 calls; incl 557.27 ms; self 3.37 ms); PagedKVCache.attend (192 calls; incl 553.90 ms; self 453.00 ms); paged._expand_kv_heads (2208 calls; incl 74.14 ms; self 74.14 ms); PagedKVCache._append_layer (192 calls; incl 25.71 ms; self 21.96 ms); CacheRuntime.insert_prefix (1 calls; incl 5.79 ms; self 0.03 ms); runtime.snapshot_state (1 calls; incl 5.69 ms; self 5.64 ms); PagedBlockManager.refcount (209 calls; incl 2.87 ms; self 2.38 ms) |

**Phase-split top methods (PREFILL vs DECODE):**

| Mode | Scenario | PREFILL top methods (inclusive) | DECODE top methods (inclusive) |
| --- | --- | --- | --- |
| off_off | repeated_prefix_cold | attention.cached_attention (6 calls; incl 131.09 ms; self 0.14 ms); attention.dense_causal_attention (6 calls; incl 130.93 ms; self 130.24 ms); attention._repeat_kv (12 calls; incl 0.69 ms; self 0.69 ms); ContiguousKVCache.update (6 calls; incl 0.02 ms; self 0.02 ms) | attention.cached_attention (186 calls; incl 179.96 ms; self 2.77 ms); attention.dense_causal_attention (186 calls; incl 112.07 ms; self 46.44 ms); attention._repeat_kv (372 calls; incl 65.64 ms; self 65.64 ms); ContiguousKVCache.update (186 calls; incl 65.12 ms; self 65.12 ms) |
| off_off | repeated_prefix_suffix | attention.cached_attention (6 calls; incl 7.90 ms; self 0.12 ms); attention.dense_causal_attention (6 calls; incl 7.76 ms; self 5.46 ms); attention._repeat_kv (12 calls; incl 2.30 ms; self 2.30 ms); ContiguousKVCache.update (6 calls; incl 0.02 ms; self 0.02 ms) | attention.cached_attention (186 calls; incl 170.93 ms; self 2.94 ms); attention.dense_causal_attention (186 calls; incl 99.96 ms; self 31.14 ms); attention._repeat_kv (372 calls; incl 68.83 ms; self 68.83 ms); ContiguousKVCache.update (186 calls; incl 68.03 ms; self 68.03 ms) |
| off_off | repeated_prefix_full | attention.cached_attention (6 calls; incl 7.89 ms; self 0.12 ms); attention.dense_causal_attention (6 calls; incl 7.75 ms; self 5.45 ms); attention._repeat_kv (12 calls; incl 2.29 ms; self 2.29 ms); ContiguousKVCache.update (6 calls; incl 0.02 ms; self 0.02 ms) | attention.cached_attention (186 calls; incl 170.97 ms; self 3.01 ms); attention.dense_causal_attention (186 calls; incl 100.41 ms; self 31.75 ms); attention._repeat_kv (372 calls; incl 68.67 ms; self 68.67 ms); ContiguousKVCache.update (186 calls; incl 67.54 ms; self 67.54 ms) |
| off_off | unrelated_prompt_cold | attention.cached_attention (6 calls; incl 116.69 ms; self 0.13 ms); attention.dense_causal_attention (6 calls; incl 116.54 ms; self 116.29 ms); attention._repeat_kv (12 calls; incl 0.26 ms; self 0.26 ms); ContiguousKVCache.update (6 calls; incl 0.02 ms; self 0.02 ms) | attention.cached_attention (186 calls; incl 167.25 ms; self 2.81 ms); attention.dense_causal_attention (186 calls; incl 97.21 ms; self 29.51 ms); attention._repeat_kv (372 calls; incl 67.70 ms; self 67.70 ms); ContiguousKVCache.update (186 calls; incl 67.23 ms; self 67.23 ms) |
| paged_only | repeated_prefix_cold | attention.cached_attention (6 calls; incl 248.12 ms; self 0.06 ms); PagedKVCache.attend (6 calls; incl 248.06 ms; self 225.76 ms); PagedKVCache._append_layer (6 calls; incl 11.85 ms; self 11.71 ms); paged._expand_kv_heads (108 calls; incl 10.41 ms; self 10.41 ms); PagedBlockManager.refcount (45 calls; incl 0.10 ms; self 0.08 ms) | attention.cached_attention (186 calls; incl 774.01 ms; self 2.53 ms); PagedKVCache.attend (186 calls; incl 771.47 ms; self 493.08 ms); paged._expand_kv_heads (3612 calls; incl 238.27 ms; self 238.27 ms); PagedKVCache._append_layer (186 calls; incl 38.67 ms; self 36.31 ms); PagedBlockManager.refcount (184 calls; incl 1.94 ms; self 1.57 ms) |
| paged_only | repeated_prefix_suffix | attention.cached_attention (6 calls; incl 104.97 ms; self 0.13 ms); PagedKVCache.attend (6 calls; incl 104.84 ms; self 79.13 ms); PagedKVCache._append_layer (6 calls; incl 14.32 ms; self 13.99 ms); paged._expand_kv_heads (120 calls; incl 11.31 ms; self 11.31 ms); PagedBlockManager.refcount (50 calls; incl 0.23 ms; self 0.18 ms) | attention.cached_attention (186 calls; incl 431.01 ms; self 2.20 ms); PagedKVCache.attend (186 calls; incl 428.81 ms; self 323.39 ms); paged._expand_kv_heads (3936 calls; incl 84.94 ms; self 84.94 ms); PagedKVCache._append_layer (186 calls; incl 19.11 ms; self 16.74 ms); PagedBlockManager.refcount (184 calls; incl 1.93 ms; self 1.60 ms) |
| paged_only | repeated_prefix_full | attention.cached_attention (6 calls; incl 89.21 ms; self 0.07 ms); PagedKVCache.attend (6 calls; incl 89.14 ms; self 66.90 ms); PagedKVCache._append_layer (6 calls; incl 12.26 ms; self 12.12 ms); paged._expand_kv_heads (120 calls; incl 9.94 ms; self 9.94 ms); PagedBlockManager.refcount (50 calls; incl 0.11 ms; self 0.08 ms) | attention.cached_attention (186 calls; incl 787.50 ms; self 2.38 ms); PagedKVCache.attend (186 calls; incl 785.12 ms; self 589.50 ms); paged._expand_kv_heads (3936 calls; incl 152.98 ms; self 152.98 ms); PagedKVCache._append_layer (186 calls; incl 41.13 ms; self 38.72 ms); PagedBlockManager.refcount (184 calls; incl 1.99 ms; self 1.63 ms) |
| paged_only | unrelated_prompt_cold | attention.cached_attention (6 calls; incl 156.51 ms; self 0.13 ms); PagedKVCache.attend (6 calls; incl 156.38 ms; self 143.28 ms); PagedKVCache._append_layer (6 calls; incl 6.71 ms; self 6.50 ms); paged._expand_kv_heads (60 calls; incl 6.35 ms; self 6.35 ms); PagedBlockManager.refcount (25 calls; incl 0.15 ms; self 0.13 ms) | attention.cached_attention (186 calls; incl 379.47 ms; self 3.16 ms); PagedKVCache.attend (186 calls; incl 376.31 ms; self 289.98 ms); paged._expand_kv_heads (2148 calls; incl 67.02 ms; self 67.02 ms); PagedKVCache._append_layer (186 calls; incl 18.29 ms; self 15.14 ms); PagedBlockManager.refcount (184 calls; incl 2.58 ms; self 2.16 ms) |
| radix_only | repeated_prefix_cold | attention.cached_attention (6 calls; incl 129.80 ms; self 0.13 ms); attention.dense_causal_attention (6 calls; incl 129.65 ms; self 128.94 ms); CacheRuntime.insert_prefix (1 calls; incl 39.85 ms; self 0.03 ms); runtime.snapshot_state (1 calls; incl 39.76 ms; self 39.74 ms); attention._repeat_kv (12 calls; incl 0.71 ms; self 0.71 ms) | attention.cached_attention (186 calls; incl 174.27 ms; self 5.14 ms); attention.dense_causal_attention (186 calls; incl 122.35 ms; self 71.46 ms); attention._repeat_kv (372 calls; incl 50.89 ms; self 50.89 ms); ContiguousKVCache.update (186 calls; incl 46.78 ms; self 46.78 ms) |
| radix_only | repeated_prefix_suffix | CacheRuntime.insert_prefix (1 calls; incl 40.98 ms; self 0.04 ms); runtime.snapshot_state (1 calls; incl 40.81 ms; self 40.79 ms); attention.cached_attention (6 calls; incl 4.62 ms; self 0.24 ms); attention.dense_causal_attention (6 calls; incl 4.16 ms; self 3.71 ms); state.restore_state (1 calls; incl 0.60 ms; self 0.60 ms) | attention.cached_attention (186 calls; incl 167.20 ms; self 6.54 ms); attention.dense_causal_attention (186 calls; incl 119.05 ms; self 70.90 ms); attention._repeat_kv (372 calls; incl 48.14 ms; self 48.14 ms); ContiguousKVCache.update (186 calls; incl 41.61 ms; self 41.61 ms) |
| radix_only | repeated_prefix_full | state.restore_state (1 calls; incl 0.62 ms; self 0.61 ms); CacheRuntime.lookup_prefix (1 calls; incl 0.14 ms; self 0.01 ms); RadixPrefixCache.lookup (1 calls; incl 0.13 ms; self 0.11 ms); RadixPrefixCache._touch_path (1 calls; incl 0.02 ms; self 0.02 ms); CacheRuntime.release_match (1 calls; incl 0.02 ms; self 0.01 ms) | attention.cached_attention (186 calls; incl 170.81 ms; self 6.30 ms); attention.dense_causal_attention (186 calls; incl 119.95 ms; self 69.96 ms); attention._repeat_kv (372 calls; incl 49.99 ms; self 49.99 ms); ContiguousKVCache.update (186 calls; incl 44.55 ms; self 44.55 ms) |
| radix_only | unrelated_prompt_cold | attention.cached_attention (6 calls; incl 117.82 ms; self 0.25 ms); attention.dense_causal_attention (6 calls; incl 117.53 ms; self 117.06 ms); CacheRuntime.insert_prefix (1 calls; incl 4.31 ms; self 0.03 ms); runtime.snapshot_state (1 calls; incl 4.20 ms; self 4.18 ms); attention._repeat_kv (12 calls; incl 0.47 ms; self 0.47 ms) | attention.cached_attention (186 calls; incl 170.00 ms; self 6.38 ms); attention.dense_causal_attention (186 calls; incl 118.86 ms; self 68.08 ms); attention._repeat_kv (372 calls; incl 50.78 ms; self 50.78 ms); ContiguousKVCache.update (186 calls; incl 44.77 ms; self 44.77 ms) |
| paged_radix | repeated_prefix_cold | attention.cached_attention (6 calls; incl 249.01 ms; self 0.07 ms); PagedKVCache.attend (6 calls; incl 248.95 ms; self 226.63 ms); PagedKVCache._append_layer (6 calls; incl 11.84 ms; self 11.70 ms); paged._expand_kv_heads (108 calls; incl 10.43 ms; self 10.43 ms); CacheRuntime.insert_prefix (1 calls; incl 3.84 ms; self 0.01 ms) | attention.cached_attention (186 calls; incl 763.91 ms; self 2.20 ms); PagedKVCache.attend (186 calls; incl 761.71 ms; self 479.38 ms); paged._expand_kv_heads (3612 calls; incl 240.99 ms; self 240.99 ms); PagedKVCache._append_layer (186 calls; incl 40.10 ms; self 37.68 ms); PagedBlockManager.refcount (184 calls; incl 1.92 ms; self 1.57 ms) |
| paged_radix | repeated_prefix_suffix | attention.cached_attention (6 calls; incl 106.52 ms; self 0.13 ms); PagedKVCache.attend (6 calls; incl 106.40 ms; self 95.12 ms); CacheRuntime.insert_prefix (1 calls; incl 61.02 ms; self 0.05 ms); runtime.snapshot_state (1 calls; incl 60.82 ms; self 60.76 ms); paged._expand_kv_heads (120 calls; incl 8.94 ms; self 8.94 ms) | attention.cached_attention (186 calls; incl 775.72 ms; self 3.24 ms); PagedKVCache.attend (186 calls; incl 772.48 ms; self 593.25 ms); paged._expand_kv_heads (3936 calls; incl 141.61 ms; self 141.61 ms); PagedKVCache._append_layer (186 calls; incl 35.80 ms; self 32.26 ms); PagedBlockManager.refcount (184 calls; incl 2.74 ms; self 2.25 ms) |
| paged_radix | repeated_prefix_full | state.restore_state (1 calls; incl 0.68 ms; self 0.62 ms); CacheRuntime.lookup_prefix (1 calls; incl 0.15 ms; self 0.01 ms); RadixPrefixCache.lookup (1 calls; incl 0.14 ms; self 0.12 ms); PagedCacheSnapshot.restore (1 calls; incl 0.05 ms; self 0.04 ms); RadixPrefixCache._touch_path (1 calls; incl 0.02 ms; self 0.02 ms) | attention.cached_attention (186 calls; incl 781.08 ms; self 3.25 ms); PagedKVCache.attend (186 calls; incl 777.83 ms; self 598.37 ms); paged._expand_kv_heads (3936 calls; incl 142.33 ms; self 142.33 ms); PagedKVCache._append_layer (186 calls; incl 35.20 ms; self 31.69 ms); PagedBlockManager.refcount (184 calls; incl 2.70 ms; self 2.24 ms) |
| paged_radix | unrelated_prompt_cold | attention.cached_attention (6 calls; incl 156.71 ms; self 0.15 ms); PagedKVCache.attend (6 calls; incl 156.56 ms; self 143.44 ms); PagedKVCache._append_layer (6 calls; incl 6.73 ms; self 6.52 ms); paged._expand_kv_heads (60 calls; incl 6.34 ms; self 6.34 ms); CacheRuntime.insert_prefix (1 calls; incl 5.79 ms; self 0.03 ms) | attention.cached_attention (186 calls; incl 400.57 ms; self 3.22 ms); PagedKVCache.attend (186 calls; incl 397.35 ms; self 309.56 ms); paged._expand_kv_heads (2148 calls; incl 67.80 ms; self 67.80 ms); PagedKVCache._append_layer (186 calls; incl 18.98 ms; self 15.44 ms); PagedBlockManager.refcount (184 calls; incl 2.73 ms; self 2.26 ms) |

#### PyTorch profiler traces (4 output tokens = 3 decode calls)

Host ms is the phase annotation CPU-dispatch interval (boundary synchronization is disabled in trace runs); GPU ms is the sum of CUDA kernel durations correlated through launch API correlation IDs; kernels/launches are counts inside the annotated phase. Trace process totals may include small unassigned setup/validation work. Device alloc/free columns count PyTorch profiler `[memory]` allocator events (positive/negative device-size changes), not raw `cudaMalloc`/`cudaFree` API calls; alloc MiB sums positive event sizes and process peak is the allocator's peak allocated bytes.

| Mode | Scenario | PREFILL host ms | PREFILL GPU ms | PREFILL kernels | PREFILL launches | DECODE host ms | DECODE GPU ms | DECODE kernels | DECODE launches |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| off_off | repeated_prefix_cold | 3179.53 | 3303.06 | 27981 | 27981 | 534.83 | 527.93 | 5814 | 5814 |
| off_off | repeated_prefix_suffix | 3492.04 | 3637.93 | 30753 | 30753 | 536.00 | 529.02 | 5814 | 5814 |
| off_off | repeated_prefix_full | 3491.72 | 3637.66 | 30753 | 30753 | 535.44 | 528.79 | 5814 | 5814 |
| off_off | unrelated_prompt_cold | 1591.44 | 1734.60 | 15519 | 15519 | 532.10 | 524.71 | 5814 | 5814 |
| paged_only | repeated_prefix_cold | 3265.03 | 3329.93 | 28695 | 28695 | 537.94 | 529.20 | 7056 | 7056 |
| paged_only | repeated_prefix_suffix | 3552.05 | 3674.64 | 31551 | 31551 | 558.24 | 530.01 | 7200 | 7200 |
| paged_only | repeated_prefix_full | 3539.48 | 3673.75 | 31551 | 31551 | 543.48 | 530.40 | 7200 | 7200 |
| paged_only | unrelated_prompt_cold | 1605.47 | 1742.19 | 15897 | 15897 | 534.03 | 526.48 | 6480 | 6480 |
| radix_only | repeated_prefix_cold | 3204.21 | 3305.46 | 27981 | 27981 | 536.45 | 528.61 | 5814 | 5814 |
| radix_only | repeated_prefix_suffix | 340.85 | 470.23 | 4575 | 4575 | 539.86 | 529.13 | 5814 | 5814 |
| radix_only | repeated_prefix_full | 1.30 | 0.00 | 0 | 0 | 537.88 | 529.74 | 5814 | 5814 |
| radix_only | unrelated_prompt_cold | 1597.04 | 1735.06 | 15519 | 15519 | 578.54 | 525.37 | 5814 | 5814 |
| paged_radix | repeated_prefix_cold | 3270.56 | 3330.15 | 28695 | 28695 | 538.63 | 529.14 | 7056 | 7056 |
| paged_radix | repeated_prefix_suffix | 430.18 | 471.15 | 5265 | 5265 | 538.44 | 529.67 | 7200 | 7200 |
| paged_radix | repeated_prefix_full | 1.25 | 0.00 | 0 | 0 | 538.56 | 530.01 | 7200 | 7200 |
| paged_radix | unrelated_prompt_cold | 1612.30 | 1742.62 | 15897 | 15897 | 534.56 | 526.68 | 6480 | 6480 |

| Mode | Scenario | DECODE CUDA runtime CPU ms | DECODE launch API CPU ms | DECODE sync calls | DECODE sync CPU ms | DECODE memcpy calls | DECODE GPU memcpy ms | DECODE memset calls | DECODE GPU memset ms | DECODE PyTorch allocator alloc events | DECODE alloc MiB | DECODE PyTorch allocator free events | Process peak allocated MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| off_off | repeated_prefix_cold | 462.27 | 112.01 | 9 | 348.52 | 66 | 0.34 | 57 | 0.09 | 6477 | 5174.31 | 6476 | 1488.65 |
| off_off | repeated_prefix_suffix | 452.13 | 101.07 | 9 | 349.51 | 66 | 0.34 | 57 | 0.09 | 6477 | 5176.78 | 6476 | 1488.95 |
| off_off | repeated_prefix_full | 458.90 | 108.01 | 9 | 349.18 | 66 | 0.35 | 57 | 0.09 | 6477 | 5176.78 | 6476 | 1488.95 |
| off_off | unrelated_prompt_cold | 458.85 | 110.63 | 9 | 346.52 | 66 | 0.34 | 57 | 0.09 | 6477 | 5163.15 | 6476 | 1483.16 |
| paged_only | repeated_prefix_cold | 417.73 | 96.00 | 9 | 306.35 | 84 | 0.38 | 75 | 0.12 | 8007 | 7531.38 | 8006 | 1488.90 |
| paged_only | repeated_prefix_suffix | 271.95 | 56.31 | 9 | 211.07 | 84 | 0.37 | 75 | 0.12 | 8187 | 7828.13 | 8186 | 1489.52 |
| paged_only | repeated_prefix_full | 312.72 | 45.60 | 9 | 263.48 | 84 | 0.37 | 75 | 0.12 | 8187 | 7828.13 | 8186 | 1489.52 |
| paged_only | unrelated_prompt_cold | 440.17 | 111.84 | 9 | 324.65 | 84 | 0.36 | 75 | 0.12 | 7287 | 6342.36 | 7286 | 1483.50 |
| radix_only | repeated_prefix_cold | 415.58 | 51.77 | 9 | 343.86 | 66 | 0.33 | 57 | 0.09 | 6477 | 5174.31 | 6464 | 1503.67 |
| radix_only | repeated_prefix_suffix | 409.64 | 53.44 | 9 | 348.14 | 66 | 0.34 | 57 | 0.09 | 6477 | 5176.78 | 6464 | 1524.73 |
| radix_only | repeated_prefix_full | 400.78 | 49.70 | 9 | 348.19 | 66 | 0.34 | 57 | 0.09 | 6477 | 5176.78 | 6463 | 1504.08 |
| radix_only | unrelated_prompt_cold | 430.10 | 81.50 | 9 | 346.46 | 66 | 0.34 | 57 | 0.09 | 6477 | 5163.15 | 6464 | 1502.20 |
| paged_radix | repeated_prefix_cold | 419.81 | 97.45 | 9 | 306.22 | 96 | 0.40 | 75 | 0.12 | 8019 | 7531.56 | 8006 | 1502.42 |
| paged_radix | repeated_prefix_suffix | 361.11 | 56.13 | 9 | 300.05 | 96 | 0.40 | 75 | 0.12 | 8199 | 7828.32 | 8186 | 1521.90 |
| paged_radix | repeated_prefix_full | 357.26 | 53.31 | 9 | 300.41 | 96 | 0.40 | 75 | 0.12 | 8199 | 7828.32 | 8185 | 1502.61 |
| paged_radix | unrelated_prompt_cold | 407.78 | 78.22 | 9 | 324.78 | 96 | 0.41 | 75 | 0.12 | 7299 | 6342.54 | 7286 | 1501.67 |

**Whole-trace kernel attribution (all phases/unassigned included; top rows by GPU time):**

| Mode | Scenario | Top kernels (GPU ms) | Kernel categories (calls / ms) | Float32-named kernels (calls / ms) |
| --- | --- | --- | --- | --- |
| off_off | repeated_prefix_cold | void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_imp (12729 calls, 1841.19 ms); void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunc (2484 calls, 773.93 ms); void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (286 calls, 406.21 ms); void at::native::reduce_kernel<128, 4, at::native::ReduceOp<float, at: (4860 calls, 336.80 ms); void cutlass::Kernel2<cutlass_80_tensorop_f16_s16816gemm_relu_f16_256x (66 calls, 129.14 ms) | elementwise (23270 calls, 2702.44 ms); gemm_matmul (832 calls, 717.14 ms); reduction (5324 calls, 347.75 ms); conv (1560 calls, 36.60 ms); copy_cat_index (2787 calls, 26.91 ms); softmax (24 calls, 0.30 ms) | 25928 / 3553.54 |
| off_off | repeated_prefix_suffix | void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_imp (13989 calls, 2029.46 ms); void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunc (2736 calls, 854.68 ms); void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (286 calls, 406.50 ms); void at::native::reduce_kernel<128, 4, at::native::ReduceOp<float, at: (5364 calls, 369.36 ms); void cutlass::Kernel2<cutlass_80_tensorop_f16_s16816gemm_relu_f16_256x (90 calls, 182.22 ms) | elementwise (25286 calls, 2979.77 ms); gemm_matmul (832 calls, 733.52 ms); reduction (5828 calls, 381.87 ms); conv (1560 calls, 42.45 ms); copy_cat_index (3039 calls, 29.14 ms); softmax (24 calls, 0.37 ms) | 28190 / 3864.28 |
| off_off | repeated_prefix_full | void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_imp (13989 calls, 2029.60 ms); void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunc (2736 calls, 854.50 ms); void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (286 calls, 406.34 ms); void at::native::reduce_kernel<128, 4, at::native::ReduceOp<float, at: (5364 calls, 369.61 ms); void cutlass::Kernel2<cutlass_80_tensorop_f16_s16816gemm_relu_f16_256x (90 calls, 181.72 ms) | elementwise (25286 calls, 2979.68 ms); gemm_matmul (832 calls, 732.91 ms); reduction (5828 calls, 382.09 ms); conv (1560 calls, 42.40 ms); copy_cat_index (3039 calls, 29.18 ms); softmax (24 calls, 0.36 ms) | 28190 / 3864.30 |
| off_off | unrelated_prompt_cold | void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_imp (7059 calls, 974.72 ms); void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunc (1350 calls, 413.72 ms); void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (280 calls, 405.08 ms); void at::native::reduce_kernel<128, 4, at::native::ReduceOp<float, at: (2592 calls, 179.01 ms); ampere_fp16_s16816gemm_fp16_64x128_ldg8_f2f_stages_32x6_tn (72 calls, 57.54 ms) | elementwise (14198 calls, 1431.20 ms); gemm_matmul (844 calls, 613.19 ms); reduction (3056 calls, 183.16 ms); conv (1560 calls, 17.22 ms); copy_cat_index (1653 calls, 14.60 ms); softmax (24 calls, 0.12 ms) | 15740 / 2091.22 |
| paged_only | repeated_prefix_cold | void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_imp (12729 calls, 1841.70 ms); void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunc (2700 calls, 791.84 ms); void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (286 calls, 405.68 ms); void at::native::reduce_kernel<128, 4, at::native::ReduceOp<float, at: (4860 calls, 337.00 ms); void cutlass::Kernel2<cutlass_80_tensorop_f16_s16816gemm_relu_f16_256x (66 calls, 129.63 ms) | elementwise (23774 calls, 2721.02 ms); gemm_matmul (1216 calls, 722.03 ms); reduction (5324 calls, 348.11 ms); conv (2016 calls, 40.45 ms); copy_cat_index (3399 calls, 27.47 ms); softmax (24 calls, 0.22 ms) | 26702 / 3578.35 |
| paged_only | repeated_prefix_suffix | void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_imp (13989 calls, 2032.23 ms); void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunc (2976 calls, 877.06 ms); void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (286 calls, 405.72 ms); void at::native::reduce_kernel<128, 4, at::native::ReduceOp<float, at: (5364 calls, 369.87 ms); void cutlass::Kernel2<cutlass_80_tensorop_f16_s16816gemm_relu_f16_256x (90 calls, 182.54 ms) | elementwise (25850 calls, 3005.46 ms); gemm_matmul (1264 calls, 738.95 ms); reduction (5828 calls, 382.42 ms); conv (2064 calls, 47.38 ms); copy_cat_index (3723 calls, 30.27 ms); softmax (24 calls, 0.31 ms) | 29060 / 3897.88 |
| paged_only | repeated_prefix_full | void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_imp (13989 calls, 2031.91 ms); void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunc (2976 calls, 876.95 ms); void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (286 calls, 405.71 ms); void at::native::reduce_kernel<128, 4, at::native::ReduceOp<float, at: (5364 calls, 370.08 ms); void cutlass::Kernel2<cutlass_80_tensorop_f16_s16816gemm_relu_f16_256x (90 calls, 182.47 ms) | elementwise (25850 calls, 3005.01 ms); gemm_matmul (1264 calls, 738.86 ms); reduction (5828 calls, 382.57 ms); conv (2064 calls, 47.33 ms); copy_cat_index (3723 calls, 30.23 ms); softmax (24 calls, 0.30 ms) | 29060 / 3897.60 |
| paged_only | unrelated_prompt_cold | void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_imp (7059 calls, 975.33 ms); void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunc (1470 calls, 417.93 ms); void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (280 calls, 405.48 ms); void at::native::reduce_kernel<128, 4, at::native::ReduceOp<float, at: (2592 calls, 179.36 ms); ampere_fp16_s16816gemm_fp16_64x128_ldg8_f2f_stages_32x6_tn (72 calls, 57.63 ms) | elementwise (14462 calls, 1435.90 ms); gemm_matmul (1036 calls, 615.28 ms); reduction (3056 calls, 183.57 ms); conv (1824 calls, 18.41 ms); copy_cat_index (1977 calls, 15.60 ms); softmax (24 calls, 0.09 ms) | 16160 / 2098.88 |
| radix_only | repeated_prefix_cold | void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_imp (12729 calls, 1841.99 ms); void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunc (2484 calls, 774.55 ms); void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (286 calls, 406.75 ms); void at::native::reduce_kernel<128, 4, at::native::ReduceOp<float, at: (4860 calls, 336.86 ms); void cutlass::Kernel2<cutlass_80_tensorop_f16_s16816gemm_relu_f16_256x (66 calls, 129.91 ms) | elementwise (23270 calls, 2704.22 ms); gemm_matmul (832 calls, 718.58 ms); reduction (5324 calls, 347.91 ms); conv (1560 calls, 36.65 ms); copy_cat_index (2787 calls, 26.55 ms); softmax (24 calls, 0.32 ms) | 25928 / 3556.04 |
| radix_only | repeated_prefix_suffix | void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (286 calls, 406.61 ms); void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_imp (2109 calls, 229.11 ms); void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunc (360 calls, 97.84 ms); std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, (180 calls, 52.19 ms); void cutlass::Kernel2<cutlass_80_wmma_tensorop_f16_s161616gemm_f16_16x (108 calls, 49.74 ms) | gemm_matmul (796 calls, 601.16 ms); elementwise (6260 calls, 339.02 ms); reduction (1076 calls, 45.95 ms); copy_cat_index (676 calls, 6.98 ms); conv (1560 calls, 6.38 ms); softmax (24 calls, 0.07 ms) | 6746 / 872.33 |
| radix_only | repeated_prefix_full | void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (285 calls, 357.56 ms); std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, (180 calls, 52.21 ms); void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_imp (654 calls, 39.51 ms); void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (72 calls, 32.07 ms); void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunc (108 calls, 17.51 ms) | gemm_matmul (597 calls, 447.36 ms); elementwise (3282 calls, 63.25 ms); reduction (457 calls, 10.28 ms); conv (1171 calls, 5.12 ms); copy_cat_index (292 calls, 3.83 ms); softmax (18 calls, 0.07 ms) | 3619 / 514.16 |
| radix_only | unrelated_prompt_cold | void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_imp (7059 calls, 974.81 ms); void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunc (1350 calls, 413.90 ms); void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (280 calls, 405.52 ms); void at::native::reduce_kernel<128, 4, at::native::ReduceOp<float, at: (2592 calls, 179.16 ms); ampere_fp16_s16816gemm_fp16_64x128_ldg8_f2f_stages_32x6_tn (72 calls, 57.58 ms) | elementwise (14198 calls, 1431.41 ms); gemm_matmul (844 calls, 613.91 ms); reduction (3056 calls, 183.33 ms); conv (1560 calls, 17.27 ms); copy_cat_index (1653 calls, 14.58 ms); softmax (24 calls, 0.11 ms) | 15740 / 2092.18 |
| paged_radix | repeated_prefix_cold | void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_imp (12729 calls, 1841.59 ms); void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunc (2700 calls, 791.94 ms); void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (286 calls, 405.44 ms); void at::native::reduce_kernel<128, 4, at::native::ReduceOp<float, at: (4860 calls, 337.42 ms); void cutlass::Kernel2<cutlass_80_tensorop_f16_s16816gemm_relu_f16_256x (66 calls, 129.78 ms) | elementwise (23774 calls, 2721.09 ms); gemm_matmul (1216 calls, 721.95 ms); reduction (5324 calls, 348.40 ms); conv (2016 calls, 40.37 ms); copy_cat_index (3399 calls, 27.41 ms); softmax (24 calls, 0.22 ms) | 26702 / 3578.48 |
| paged_radix | repeated_prefix_suffix | void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (286 calls, 405.32 ms); void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_imp (2109 calls, 229.04 ms); void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunc (600 calls, 97.93 ms); std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, (180 calls, 52.19 ms); void cutlass::Kernel2<cutlass_80_wmma_tensorop_f16_s161616gemm_f16_16x (108 calls, 49.78 ms) | gemm_matmul (1228 calls, 599.34 ms); elementwise (6824 calls, 339.49 ms); reduction (1076 calls, 46.14 ms); conv (2064 calls, 8.91 ms); copy_cat_index (1252 calls, 7.06 ms); softmax (24 calls, 0.07 ms) | 7616 / 872.20 |
| paged_radix | repeated_prefix_full | void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (285 calls, 355.97 ms); std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, (180 calls, 52.19 ms); void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_imp (654 calls, 39.54 ms); void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (72 calls, 32.56 ms); void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunc (288 calls, 17.75 ms) | gemm_matmul (921 calls, 445.56 ms); elementwise (3624 calls, 63.66 ms); reduction (457 calls, 10.32 ms); conv (1549 calls, 6.76 ms); copy_cat_index (634 calls, 3.83 ms); softmax (18 calls, 0.05 ms) | 4309 / 513.45 |
| paged_radix | unrelated_prompt_cold | void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_imp (7059 calls, 975.50 ms); void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunc (1470 calls, 418.06 ms); void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (280 calls, 405.64 ms); void at::native::reduce_kernel<128, 4, at::native::ReduceOp<float, at: (2592 calls, 179.57 ms); ampere_fp16_s16816gemm_fp16_64x128_ldg8_f2f_stages_32x6_tn (72 calls, 57.65 ms) | elementwise (14462 calls, 1436.15 ms); gemm_matmul (1036 calls, 615.45 ms); reduction (3056 calls, 183.73 ms); conv (1824 calls, 18.51 ms); copy_cat_index (1977 calls, 15.55 ms); softmax (24 calls, 0.08 ms) | 16160 / 2099.33 |

**Method-level CPU self time vs correlated GPU kernel time (whole trace):**

GPU attribution assigns each CUDA kernel to the innermost containing instrumented-method launch annotation; nested methods own their direct launches (for example, kernels launched inside `attention.dense_causal_attention` are not double-counted on an outer `attention.cached_attention`), and `(none)` holds model kernels launched outside instrumented cache methods.

| Mode | Scenario | Methods (CPU self / GPU kernels / GPU ms) |
| --- | --- | --- |
| off_off | repeated_prefix_cold | (model kernels outside instrumented methods) (CPU self — ms, GPU 3823.89 ms/33570 kernels); attention.dense_causal_attention (CPU self 169.28 ms, GPU 4.41 ms/144 kernels); attention._repeat_kv (CPU self 6.87 ms, GPU 2.30 ms/48 kernels); ContiguousKVCache.update (CPU self 4.96 ms, GPU 0.59 ms/36 kernels); ContiguousKVCache.release (CPU self 0.03 ms, GPU — ms/0 kernels); attention.cached_attention (CPU self 0.97 ms, GPU — ms/0 kernels); state.release_state (CPU self 0.01 ms, GPU — ms/0 kernels) |
| off_off | unrelated_prompt_cold | (model kernels outside instrumented methods) (CPU self — ms, GPU 2257.39 ms/21108 kernels); attention.dense_causal_attention (CPU self 120.75 ms, GPU 1.31 ms/144 kernels); attention._repeat_kv (CPU self 5.79 ms, GPU 0.43 ms/48 kernels); ContiguousKVCache.update (CPU self 4.74 ms, GPU 0.38 ms/36 kernels); ContiguousKVCache.release (CPU self 0.03 ms, GPU — ms/0 kernels); attention.cached_attention (CPU self 1.00 ms, GPU — ms/0 kernels); state.release_state (CPU self 0.01 ms, GPU — ms/0 kernels) |
| paged_only | repeated_prefix_cold | (model kernels outside instrumented methods) (CPU self — ms, GPU 3825.38 ms/33570 kernels); PagedKVCache.attend (CPU self 280.36 ms, GPU 30.49 ms/1608 kernels); paged._expand_kv_heads (CPU self 31.92 ms, GPU 2.86 ms/432 kernels); PagedKVCache._append_layer (CPU self 12.07 ms, GPU 0.59 ms/144 kernels); PagedBlockManager.allocate (CPU self 0.10 ms, GPU — ms/0 kernels); PagedBlockManager.get (CPU self 2.54 ms, GPU — ms/0 kernels); PagedBlockManager.record_append (CPU self 0.15 ms, GPU — ms/0 kernels); PagedBlockManager.refcount (CPU self 0.59 ms, GPU — ms/0 kernels) |
| paged_only | unrelated_prompt_cold | (model kernels outside instrumented methods) (CPU self — ms, GPU 2258.76 ms/21108 kernels); PagedKVCache.attend (CPU self 163.96 ms, GPU 8.47 ms/936 kernels); paged._expand_kv_heads (CPU self 15.68 ms, GPU 1.28 ms/240 kernels); PagedKVCache._append_layer (CPU self 7.21 ms, GPU 0.36 ms/96 kernels); PagedBlockManager.allocate (CPU self 0.05 ms, GPU — ms/0 kernels); PagedBlockManager.get (CPU self 1.50 ms, GPU — ms/0 kernels); PagedBlockManager.record_append (CPU self 0.15 ms, GPU — ms/0 kernels); PagedBlockManager.refcount (CPU self 0.44 ms, GPU — ms/0 kernels) |
| radix_only | repeated_prefix_cold | (model kernels outside instrumented methods) (CPU self — ms, GPU 3826.91 ms/33570 kernels); attention.dense_causal_attention (CPU self 136.09 ms, GPU 4.46 ms/144 kernels); attention._repeat_kv (CPU self 4.11 ms, GPU 2.31 ms/48 kernels); ContiguousKVCache.update (CPU self 2.64 ms, GPU 0.59 ms/36 kernels); CacheRuntime.insert_prefix (CPU self 0.07 ms, GPU — ms/0 kernels); CacheRuntime.lookup_prefix (CPU self 0.02 ms, GPU — ms/0 kernels); ContiguousKVCache.release (CPU self 0.04 ms, GPU — ms/0 kernels); ContiguousKVCache.snapshot (CPU self 0.03 ms, GPU — ms/0 kernels) |
| radix_only | repeated_prefix_suffix | (model kernels outside instrumented methods) (CPU self — ms, GPU 991.94 ms/10152 kernels); attention.dense_causal_attention (CPU self 10.42 ms, GPU 4.09 ms/144 kernels); attention._repeat_kv (CPU self 4.68 ms, GPU 2.67 ms/48 kernels); ContiguousKVCache.update (CPU self 3.49 ms, GPU 0.85 ms/48 kernels); CacheRuntime.insert_prefix (CPU self 0.07 ms, GPU — ms/0 kernels); CacheRuntime.lookup_prefix (CPU self 0.02 ms, GPU — ms/0 kernels); CacheRuntime.release_match (CPU self 0.03 ms, GPU — ms/0 kernels); ContiguousCacheSnapshot.restore (CPU self 0.01 ms, GPU — ms/0 kernels) |
| radix_only | repeated_prefix_full | (model kernels outside instrumented methods) (CPU self — ms, GPU 524.43 ms/5655 kernels); attention.dense_causal_attention (CPU self 6.99 ms, GPU 2.87 ms/90 kernels); attention._repeat_kv (CPU self 4.07 ms, GPU 1.97 ms/36 kernels); ContiguousKVCache.update (CPU self 3.19 ms, GPU 0.64 ms/36 kernels); CacheRuntime.lookup_prefix (CPU self 0.02 ms, GPU — ms/0 kernels); CacheRuntime.release_match (CPU self 0.02 ms, GPU — ms/0 kernels); ContiguousCacheSnapshot.restore (CPU self 0.01 ms, GPU — ms/0 kernels); ContiguousKVCache.release (CPU self 0.05 ms, GPU — ms/0 kernels) |
| radix_only | unrelated_prompt_cold | (model kernels outside instrumented methods) (CPU self — ms, GPU 2258.51 ms/21108 kernels); attention.dense_causal_attention (CPU self 122.17 ms, GPU 1.33 ms/144 kernels); attention._repeat_kv (CPU self 5.89 ms, GPU 0.42 ms/48 kernels); ContiguousKVCache.update (CPU self 4.88 ms, GPU 0.37 ms/36 kernels); CacheRuntime.insert_prefix (CPU self 0.06 ms, GPU — ms/0 kernels); CacheRuntime.lookup_prefix (CPU self 0.02 ms, GPU — ms/0 kernels); ContiguousKVCache.release (CPU self 0.03 ms, GPU — ms/0 kernels); ContiguousKVCache.snapshot (CPU self 0.03 ms, GPU — ms/0 kernels) |
| paged_radix | repeated_prefix_cold | (model kernels outside instrumented methods) (CPU self — ms, GPU 3825.65 ms/33570 kernels); PagedKVCache.attend (CPU self 278.74 ms, GPU 30.38 ms/1608 kernels); paged._expand_kv_heads (CPU self 31.50 ms, GPU 2.88 ms/432 kernels); PagedKVCache._append_layer (CPU self 12.10 ms, GPU 0.59 ms/144 kernels); CacheRuntime.insert_prefix (CPU self 0.04 ms, GPU — ms/0 kernels); CacheRuntime.lookup_prefix (CPU self 0.02 ms, GPU — ms/0 kernels); PagedBlockManager.allocate (CPU self 0.07 ms, GPU — ms/0 kernels); PagedBlockManager.get (CPU self 2.48 ms, GPU — ms/0 kernels) |
| paged_radix | repeated_prefix_suffix | (model kernels outside instrumented methods) (CPU self — ms, GPU 992.41 ms/10152 kernels); PagedKVCache.attend (CPU self 149.63 ms, GPU 5.19 ms/1776 kernels); paged._expand_kv_heads (CPU self 28.48 ms, GPU 3.27 ms/480 kernels); PagedKVCache._append_layer (CPU self 4.91 ms, GPU 0.14 ms/60 kernels); CacheRuntime.insert_prefix (CPU self 0.07 ms, GPU — ms/0 kernels); CacheRuntime.lookup_prefix (CPU self 0.02 ms, GPU — ms/0 kernels); CacheRuntime.release_match (CPU self 0.01 ms, GPU — ms/0 kernels); PagedBlockManager.allocate (CPU self 0.03 ms, GPU — ms/0 kernels) |
| paged_radix | repeated_prefix_full | (model kernels outside instrumented methods) (CPU self — ms, GPU 524.46 ms/5655 kernels); PagedKVCache.attend (CPU self 55.50 ms, GPU 3.20 ms/1152 kernels); paged._expand_kv_heads (CPU self 19.28 ms, GPU 2.44 ms/360 kernels); PagedKVCache._append_layer (CPU self 3.49 ms, GPU 0.09 ms/36 kernels); CacheRuntime.lookup_prefix (CPU self 0.02 ms, GPU — ms/0 kernels); CacheRuntime.release_match (CPU self 0.01 ms, GPU — ms/0 kernels); PagedBlockManager.allocate (CPU self 0.01 ms, GPU — ms/0 kernels); PagedBlockManager.get (CPU self 2.45 ms, GPU — ms/0 kernels) |
| paged_radix | unrelated_prompt_cold | (model kernels outside instrumented methods) (CPU self — ms, GPU 2259.41 ms/21108 kernels); PagedKVCache.attend (CPU self 171.11 ms, GPU 8.46 ms/936 kernels); paged._expand_kv_heads (CPU self 14.73 ms, GPU 1.28 ms/240 kernels); PagedKVCache._append_layer (CPU self 7.32 ms, GPU 0.35 ms/96 kernels); CacheRuntime.insert_prefix (CPU self 0.07 ms, GPU — ms/0 kernels); CacheRuntime.lookup_prefix (CPU self 0.02 ms, GPU — ms/0 kernels); PagedBlockManager.allocate (CPU self 0.10 ms, GPU — ms/0 kernels); PagedBlockManager.get (CPU self 2.09 ms, GPU — ms/0 kernels) |

**Top PyTorch CPU operators in `repeated_prefix_cold` (whole trace):**

| Mode | Top CPU operators |
| --- | --- |
| off_off | aten::mul (13462 calls, 1202.07 ms); aten::copy_ (4127 calls, 753.47 ms); aten::sum (5004 calls, 661.11 ms); aten::to (2164 calls, 569.19 ms); aten::_to_copy (1501 calls, 568.20 ms); aten::sub (2430 calls, 331.75 ms); aten::add (3446 calls, 239.05 ms); aten::exp (2502 calls, 210.24 ms) |
| paged_only | aten::mul (13654 calls, 1235.89 ms); aten::sum (5004 calls, 699.14 ms); aten::copy_ (5159 calls, 666.10 ms); aten::to (2620 calls, 539.16 ms); aten::_to_copy (1957 calls, 537.74 ms); aten::add (3662 calls, 320.69 ms); aten::sub (2430 calls, 291.76 ms); aten::matmul (1180 calls, 271.75 ms) |

#### Nsight Systems captures (4 output tokens = 3 decode calls)

Target-scenario NVTX ranges: `host range` is the CPU NVTX annotation interval (synchronization happens after range pop in the harness, so GPU execution can extend beyond host range); `projected GPU` and `GPU ops` come from `nvtx_gpu_proj_sum` / `nvtx_kern_sum` and represent GPU kernel time attributed to each range. Whole-process API/kernel tables cover warmup, seeds, and target runs in that nsys cell.

| Mode | Scenario | PREFILL host range ms | PREFILL projected GPU ms | PREFILL GPU ops | DECODE host range ms | DECODE projected GPU ms | DECODE GPU ops |
| --- | --- | --- | --- | --- | --- | --- | --- |
| off_off | repeated_prefix_cold | 3256.07 | 3363.59 | 28089 | 535.69 | 535.61 | 5937 |
| off_off | repeated_prefix_suffix | 3499.23 | 3671.32 | 30909 | 541.15 | 541.02 | 5937 |
| off_off | repeated_prefix_full | 3497.39 | 3669.25 | 30909 | 538.60 | 538.48 | 5937 |
| off_off | unrelated_prompt_cold | 1606.43 | 1765.01 | 15561 | 535.00 | 534.89 | 5937 |
| paged_only | repeated_prefix_cold | 3274.54 | 3433.77 | 28863 | 538.47 | 538.37 | 7215 |
| paged_only | repeated_prefix_suffix | 3543.01 | 3704.48 | 31773 | 540.17 | 540.04 | 7359 |
| paged_only | repeated_prefix_full | 3541.58 | 3702.85 | 31773 | 540.22 | 540.10 | 7359 |
| paged_only | unrelated_prompt_cold | 1609.43 | 1761.88 | 15975 | 536.17 | 536.04 | 6639 |
| radix_only | repeated_prefix_cold | 3865.22 | 4033.64 | 28126 | 537.45 | 537.36 | 5937 |
| radix_only | repeated_prefix_suffix | 370.60 | 484.76 | 4672 | 539.31 | 539.17 | 5937 |
| radix_only | repeated_prefix_full | 1.19 | 4.32 | 36 | 538.91 | 538.80 | 5937 |
| radix_only | unrelated_prompt_cold | 1599.23 | 1757.91 | 15598 | 534.74 | 534.62 | 5937 |
| paged_radix | repeated_prefix_cold | 3282.45 | 3442.38 | 28900 | 540.78 | 540.66 | 7227 |
| paged_radix | repeated_prefix_suffix | 494.51 | 494.38 | 5440 | 548.58 | 548.47 | 7371 |
| paged_radix | repeated_prefix_full | 1.09 | 4.24 | 36 | 540.68 | 540.57 | 7371 |
| paged_radix | unrelated_prompt_cold | 1614.82 | 1765.75 | 16012 | 536.44 | 536.31 | 6651 |

| Mode | Nsys report | Launch API calls | Launch API CPU ms | Sync calls | Sync CPU ms | Memcpy calls | Memset calls | Kernel instances | Kernel GPU ms | Float32-named calls / ms | Top CUDA APIs | Kernel categories | Top kernels |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| off_off | nsys/qwen35/off_off/report.nsys-rep | 187014 | 15884.13 | 91 | 2341.06 | 330 | 924 | 187014 | 21402.60 | 144696 / 19795.70 | cudaLaunchKernel (185550 calls, 15784.46 ms); cudaStreamSynchronize (60 calls, 1385.19 ms); cudaDeviceSynchronize (31 calls, 955.88 ms) | elementwise (130032 calls, 15672.86 ms); gemm_matmul (3810 calls, 3362.46 ms); reduction (30276 calls, 2007.03 ms); conv (7020 calls, 208.22 ms); copy_cat_index (15762 calls, 150.05 ms) | void at::native::elementwise_kernel<(int)128, (int)2, void a (73176 calls, 10685.31 ms); void at::native::vectorized_elementwise_kernel<(int)4, at::n (14310 calls, 4495.08 ms); void at::native::reduce_kernel<(int)128, (int)4, at::native: (28188 calls, 1947.30 ms) |
| paged_only | nsys/qwen35/paged_only/report.nsys-rep | 195894 | 15994.43 | 91 | 2120.28 | 720 | 1032 | 195894 | 21547.48 | 147972 / 19925.55 | cudaLaunchKernel (194202 calls, 15886.36 ms); cudaStreamSynchronize (60 calls, 1161.90 ms); cudaDeviceSynchronize (31 calls, 958.38 ms) | elementwise (132348 calls, 15771.19 ms); gemm_matmul (5454 calls, 3385.07 ms); reduction (30276 calls, 2005.26 ms); conv (8988 calls, 228.80 ms); copy_cat_index (18714 calls, 155.60 ms) | void at::native::elementwise_kernel<(int)128, (int)2, void a (73176 calls, 10679.28 ms); void at::native::vectorized_elementwise_kernel<(int)4, at::n (15240 calls, 4599.03 ms); void at::native::reduce_kernel<(int)128, (int)4, at::native: (28188 calls, 1945.68 ms) |
| radix_only | nsys/qwen35/radix_only/report.nsys-rep | 130083 | 10256.56 | 91 | 2100.34 | 581 | 642 | 130083 | 15236.17 | 98753 / 14030.23 | cudaLaunchKernel (128865 calls, 10194.33 ms); cudaStreamSynchronize (60 calls, 1312.00 ms); cudaDeviceSynchronize (31 calls, 788.34 ms) | elementwise (89002 calls, 10627.66 ms); gemm_matmul (3539 calls, 2991.00 ms); reduction (20153 calls, 1365.16 ms); conv (6631 calls, 142.50 ms); copy_cat_index (10652 calls, 108.52 ms) | void at::native::elementwise_kernel<(int)128, (int)2, void a (47961 calls, 7240.48 ms); void at::native::vectorized_elementwise_kernel<(int)4, at::n (9306 calls, 3046.41 ms); void gemv2T_kernel_val<int, int, __half, __half, __half, flo (1139 calls, 1675.53 ms) |
| paged_radix | nsys/qwen35/paged_radix/report.nsys-rep | 138057 | 9854.69 | 91 | 1737.88 | 971 | 744 | 138057 | 14670.45 | 101849 / 13518.09 | cudaLaunchKernel (136659 calls, 9784.75 ms); cudaStreamSynchronize (60 calls, 1099.93 ms); cudaDeviceSynchronize (31 calls, 637.95 ms) | elementwise (91096 calls, 10164.30 ms); gemm_matmul (5075 calls, 2952.68 ms); reduction (20153 calls, 1297.33 ms); conv (8473 calls, 149.70 ms); copy_cat_index (13154 calls, 105.45 ms) | void at::native::elementwise_kernel<(int)128, (int)2, void a (47961 calls, 6884.30 ms); void at::native::vectorized_elementwise_kernel<(int)4, at::n (10176 calls, 2959.91 ms); void gemv2T_kernel_val<int, int, __half, __half, __half, flo (1139 calls, 1673.22 ms) |

#### GPU telemetry by mode (timing-phase worker where available)

| Mode | P-states | Throttle reasons | SM clock MHz mean (min–max) | Mem clock MHz mean (min–max) | Power W mean | Temp °C mean | GPU util % mean | Samples |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| off_off | {'P5': 394} | {'SW_POWER_CAP': 394, 'UNKNOWN_0x400': 394} | 1747 (1747–1747) | 780 (780–780) | 17.59 | 61.6 | 98.7 | 394 |
| paged_only | {'P5': 270, 'P8': 3, 'P3': 21} | {'SW_POWER_CAP': 294, 'UNKNOWN_0x400': 284, 'SW_THERMAL_SLOWDOWN': 42} | 1727 (210–1747) | 1112 (375–5486) | 17.84 | 53.0 | 97.2 | 294 |
| radix_only | {'P5': 244, 'P8': 5, 'P3': 11} | {'SW_POWER_CAP': 260, 'UNKNOWN_0x400': 252, 'SW_THERMAL_SLOWDOWN': 86} | 1716 (210–1747) | 989 (375–5486) | 17.99 | 57.0 | 96.7 | 260 |
| paged_radix | {'P5': 258, 'P3': 15, 'P8': 4} | {'SW_POWER_CAP': 277, 'UNKNOWN_0x400': 269, 'SW_THERMAL_SLOWDOWN': 52} | 1724 (210–1747) | 1029 (375–5486) | 18.22 | 58.7 | 96.1 | 277 |

#### Top three bottlenecks (ranked by measured evidence)

Ranking method: Candidates ranked by measured CPU/GPU attributable milliseconds for a full 32-token request where available; allocation churn is reported as event counts/bytes context only (not scored), and GPU memcpy/memset time is scaled from trace decode steps to timing decode steps.

| Rank | Bottleneck | Score ms | Score basis |
| --- | --- | --- | --- |
| 1 | PagedKVCache.attend per-block Python/operator dispatch loop | 740.03 | mean PagedKVCache.attend inclusive CPU time per target request across scenarios (instrumented 32-output-token runs; self excludes only nested instrumented ranges); trace launch/annotation deltas are corroborating evidence |
| 2 | Per-block attention GPU kernels, casts and FP32 accumulation | 65.81 | trace GPU-kernel delta (paged_only - off_off) for cold scenarios, decode delta scaled from trace output-token count to timing output-token count plus unscaled prefill delta |
| 3 | Paged KV append/_append_layer block-slice writes and block-table management | 40.59 | mean PagedKVCache._append_layer inclusive CPU time per target request across scenarios (instrumented run) |

**#1 — PagedKVCache.attend per-block Python/operator dispatch loop** (score: 740.03 ms)

- PagedKVCache.attend consumes 740.04 ms mean CPU time per target request across the four scenarios (self 552.75 ms; 192 calls mean).
- paged._expand_kv_heads adds 145.31 ms mean CPU self time; it is called inside every per-block attend iteration.
- In repeated_prefix_cold trace, decode launches 7056 CUDA launch events vs 5814 for contiguous (delta 1242).

<details><summary>Candidate evidence JSON</summary>

```json
{
  "attend_calls_in_decode": 186,
  "attend_calls_per_decode_step": 6.0,
  "attend_mean_calls": 192,
  "attend_mean_inclusive_ms": 740.035,
  "attend_mean_self_ms": 552.755,
  "attend_per_scenario": {
    "repeated_prefix_cold": {
      "calls": 192,
      "dense_attention_calls": 0,
      "dense_attention_ms": 0.0,
      "expand_calls": 3720,
      "expand_self_ms": 248.677,
      "inclusive_ms": 1019.532,
      "self_ms": 718.841
    },
    "repeated_prefix_full": {
      "calls": 192,
      "dense_attention_calls": 0,
      "dense_attention_ms": 0.0,
      "expand_calls": 4056,
      "expand_self_ms": 162.921,
      "inclusive_ms": 874.262,
      "self_ms": 656.402
    },
    "repeated_prefix_suffix": {
      "calls": 192,
      "dense_attention_calls": 0,
      "dense_attention_ms": 0.0,
      "expand_calls": 4056,
      "expand_self_ms": 96.255,
      "inclusive_ms": 533.653,
      "self_ms": 402.521
    },
    "unrelated_prompt_cold": {
      "calls": 192,
      "dense_attention_calls": 0,
      "dense_attention_ms": 0.0,
      "expand_calls": 2208,
      "expand_self_ms": 73.369,
      "inclusive_ms": 532.693,
      "self_ms": 433.255
    }
  },
  "attend_repeated_prefix_cold_method": {
    "calls": 192,
    "inclusive_ms": 1019.532,
    "self_ms": 718.841
  },
  "cold_trace_cpu_and_launch_deltas": {
    "repeated_prefix_cold": {
      "decode_host_annotation_delta_ms": 3.11,
      "decode_host_annotation_ms_contiguous": 534.834,
      "decode_host_annotation_ms_paged": 537.944,
      "decode_launch_event_delta": 1242,
      "decode_launch_events_contiguous": 5814,
      "decode_launch_events_paged": 7056,
      "decode_runtime_cpu_ms_contiguous": 462.268,
      "decode_runtime_cpu_ms_paged": 417.734,
      "prefill_launch_events_contiguous": 27981,
      "prefill_launch_events_paged": 28695
    },
    "unrelated_prompt_cold": {
      "decode_host_annotation_delta_ms": 1.93,
      "decode_host_annotation_ms_contiguous": 532.099,
      "decode_host_annotation_ms_paged": 534.029,
      "decode_launch_event_delta": 666,
      "decode_launch_events_contiguous": 5814,
      "decode_launch_events_paged": 6480,
      "decode_runtime_cpu_ms_contiguous": 458.845,
      "decode_runtime_cpu_ms_paged": 440.169,
      "prefill_launch_events_contiguous": 15519,
      "prefill_launch_events_paged": 15897
    }
  },
  "decode_steps": 31.0,
  "expand_kv_heads_mean_self_ms": 145.306
}
```
</details>

**#2 — Per-block attention GPU kernels, casts and FP32 accumulation** (score: 65.81 ms)

- Repeated-prefix-cold trace decode GPU kernel time is 529.204 ms for paged_only vs 527.932 ms for off_off over 3 decode steps (7056 vs 5814 kernels).
- Scaled full-request GPU-kernel delta across cold scenarios totals 65.81 ms (heuristic projection). Prefill delta is 3329.925 - 3303.059 ms for repeated_prefix_cold.
- Trace method GPU attribution (innermost annotated method; `(model kernels outside instrumented methods)` covers model ops outside instrumented cache methods) for paged_only decode highlights [{'label': '(model kernels outside instrumented methods)', 'gpu_kernels': 33570, 'gpu_kernel_ms': 3825.379, 'cpu_calls': 0, 'cpu_self_ms': None}, {'label': 'PagedKVCache.attend', 'gpu_kernels': 1608, 'gpu_kernel_ms': 30.493, 'cpu_calls': 24, 'cpu_self_ms': 280.36}, {'label': 'paged._expand_kv_heads', 'gpu_kernels': 432, 'gpu_kernel_ms': 2.864, 'cpu_calls': 432, 'cpu_self_ms': 31.922}].

<details><summary>Candidate evidence JSON</summary>

```json
{
  "cold_trace_kernel_deltas": {
    "repeated_prefix_cold": {
      "decode_kernel_count_contiguous": 5814,
      "decode_kernel_count_paged": 7056,
      "decode_kernel_gpu_delta_ms": 1.272,
      "decode_kernel_gpu_ms_contiguous": 527.932,
      "decode_kernel_gpu_ms_paged": 529.204,
      "prefill_kernel_gpu_delta_ms": 26.866,
      "prefill_kernel_gpu_ms_contiguous": 3303.059,
      "prefill_kernel_gpu_ms_paged": 3329.925,
      "scaled_full_request_delta_ms": 40.01,
      "timing_decode_steps": 31.0,
      "trace_decode_steps": 3.0
    },
    "unrelated_prompt_cold": {
      "decode_kernel_count_contiguous": 5814,
      "decode_kernel_count_paged": 6480,
      "decode_kernel_gpu_delta_ms": 1.763,
      "decode_kernel_gpu_ms_contiguous": 524.712,
      "decode_kernel_gpu_ms_paged": 526.475,
      "prefill_kernel_gpu_delta_ms": 7.586,
      "prefill_kernel_gpu_ms_contiguous": 1734.603,
      "prefill_kernel_gpu_ms_paged": 1742.189,
      "scaled_full_request_delta_ms": 25.804,
      "timing_decode_steps": 31.0,
      "trace_decode_steps": 3.0
    }
  },
  "nsys_decode_kernel_gpu_comparison": {
    "repeated_prefix_cold": {
      "decode_nvtx_kernel_gpu_ms_contiguous": 528.845,
      "decode_nvtx_kernel_gpu_ms_paged": 529.485,
      "decode_nvtx_kernel_instances_contiguous": 5814,
      "decode_nvtx_kernel_instances_paged": 7056
    },
    "unrelated_prompt_cold": {
      "decode_nvtx_kernel_gpu_ms_contiguous": 526.572,
      "decode_nvtx_kernel_gpu_ms_paged": 526.801,
      "decode_nvtx_kernel_instances_contiguous": 5814,
      "decode_nvtx_kernel_instances_paged": 6480
    }
  },
  "paged_only_repeated_prefix_cold_decode_method_gpu": [
    {
      "cpu_calls": 0,
      "cpu_self_ms": null,
      "gpu_kernel_ms": 3825.379,
      "gpu_kernels": 33570,
      "label": "(model kernels outside instrumented methods)"
    },
    {
      "cpu_calls": 24,
      "cpu_self_ms": 280.36,
      "gpu_kernel_ms": 30.493,
      "gpu_kernels": 1608,
      "label": "PagedKVCache.attend"
    },
    {
      "cpu_calls": 432,
      "cpu_self_ms": 31.922,
      "gpu_kernel_ms": 2.864,
      "gpu_kernels": 432,
      "label": "paged._expand_kv_heads"
    },
    {
      "cpu_calls": 24,
      "cpu_self_ms": 12.072,
      "gpu_kernel_ms": 0.592,
      "gpu_kernels": 144,
      "label": "PagedKVCache._append_layer"
    }
  ],
  "paged_only_repeated_prefix_cold_whole_trace_float32_named": {
    "calls": 26702,
    "gpu_ms": 3578.346
  },
  "paged_only_repeated_prefix_cold_whole_trace_kernel_categories": [
    {
      "avg_ms": 0.1145,
      "calls": 23774,
      "max_ms": 0.364,
      "name": "elementwise",
      "total_ms": 2721.016
    },
    {
      "avg_ms": 0.5938,
      "calls": 1216,
      "max_ms": 49.566,
      "name": "gemm_matmul",
      "total_ms": 722.027
    },
    {
      "avg_ms": 0.0654,
      "calls": 5324,
      "max_ms": 0.17,
      "name": "reduction",
      "total_ms": 348.107
    },
    {
      "avg_ms": 0.0201,
      "calls": 2016,
      "max_ms": 0.356,
      "name": "conv",
      "total_ms": 40.446
    },
    {
      "avg_ms": 0.0081,
      "calls": 3399,
      "max_ms": 0.354,
      "name": "copy_cat_index",
      "total_ms": 27.468
    },
    {
      "avg_ms": 0.0091,
      "calls": 24,
      "max_ms": 0.03,
      "name": "softmax",
      "total_ms": 0.218
    },
    {
      "avg_ms": 0.0459,
      "calls": 1,
      "max_ms": 0.046,
      "name": "other",
      "total_ms": 0.046
    }
  ],
  "paged_only_repeated_prefix_cold_whole_trace_top_kernels": [
    {
      "avg_ms": 0.1447,
      "calls": 12729,
      "max_ms": 0.241,
      "name": "void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float> > >(at::TensorIteratorBase&, at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float> > const&)::{lambda(int)#1}>(int, at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float> > >(at::TensorIteratorBase&, at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float> > const&)::{lambda(int)#1})",
      "total_ms": 1841.703
    },
    {
      "avg_ms": 0.2933,
      "calls": 2700,
      "max_ms": 0.364,
      "name": "void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<float>, std::array<char*, 3ul>, false>(int, at::native::CUDAFunctor_add<float>, std::array<char*, 3ul>)",
      "total_ms": 791.84
    },
    {
      "avg_ms": 1.4185,
      "calls": 286,
      "max_ms": 49.566,
      "name": "void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 16, 4, 4, false, false, cublasGemvParamsEx<int, cublasGemvTensorStridedBatched<__half const>, cublasGemvTensorStridedBatched<__half const>, cublasGemvTensorStridedBatched<__half>, float> >(cublasGemvParamsEx<int, cublasGemvTensorStridedBatched<__half const>, cublasGemvTensorStridedBatched<__half const>, cublasGemvTensorStridedBatched<__half>, float>, float, float)",
      "total_ms": 405.682
    },
    {
      "avg_ms": 0.0693,
      "calls": 4860,
      "max_ms": 0.088,
      "name": "void at::native::reduce_kernel<128, 4, at::native::ReduceOp<float, at::native::func_wrapper_t<float, at::native::sum_functor<float, float, float>::operator()(at::TensorIterator&)::{lambda(float, float)#1}>, unsigned int, float, 4, 4> >(at::native::ReduceOp<float, at::native::func_wrapper_t<float, at::native::sum_functor<float, float, float>::operator()(at::TensorIterator&)::{lambda(float, float)#1}>, unsigned int, float, 4, 4>)",
      "total_ms": 337.005
    },
    {
      "avg_ms": 1.9641,
      "calls": 66,
      "max_ms": 2.309,
      "name": "void cutlass::Kernel2<cutlass_80_tensorop_f16_s16816gemm_relu_f16_256x64_32x4_tn_align8>(cutlass_80_tensorop_f16_s16816gemm_relu_f16_256x64_32x4_tn_align8::Params)",
      "total_ms": 129.632
    },
    {
      "avg_ms": 1.1349,
      "calls": 48,
      "max_ms": 1.637,
      "name": "ampere_fp16_s16816gemm_fp16_128x64_ldg8_f2f_stages_32x6_tn",
      "total_ms": 54.477
    },
    {
      "avg_ms": 0.2898,
      "calls": 180,
      "max_ms": 0.716,
      "name": "std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, __half, __half, __half, float, false, true, true, false, 7, false, cublasGemvParamsEx<int, cublasGemvTensorStridedBatched<__half const>, cublasGemvTensorStridedBatched<__half const>, cublasGemvTensorStridedBatched<__half>, float> >(cublasGemvParamsEx<int, cublasGemvTensorStridedBatched<__half const>, cublasGemvTensorStridedBatched<__half const>, cublasGemvTensorStridedBatched<__half>, float>)",
      "total_ms": 52.167
    },
    {
      "avg_ms": 1.3698,
      "calls": 24,
      "max_ms": 1.504,
      "name": "sm80_xmma_gemm_f16f16_f16f32_f32_tn_n_tilesize192x128x32_stage3_warpsize4x2x1_tensor16x8x16_execute_kernel__5x_cublas",
      "total_ms": 32.876
    }
  ]
}
```
</details>

**#3 — Paged KV append/_append_layer block-slice writes and block-table management** (score: 40.59 ms)

- PagedKVCache._append_layer consumes 40.59 ms mean CPU time per request (self 37.81 ms), including block allocation/COW checks and slice writes.
- In repeated_prefix_cold it is called 192 times and takes 50.52 ms.

<details><summary>Candidate evidence JSON</summary>

```json
{
  "append_mean_inclusive_ms": 40.586,
  "append_mean_self_ms": 37.808,
  "append_per_scenario": {
    "repeated_prefix_cold": {
      "calls": 192,
      "inclusive_ms": 50.515,
      "self_ms": 48.022
    },
    "repeated_prefix_full": {
      "calls": 192,
      "inclusive_ms": 53.397,
      "self_ms": 50.839
    },
    "repeated_prefix_suffix": {
      "calls": 192,
      "inclusive_ms": 33.428,
      "self_ms": 30.73
    },
    "unrelated_prompt_cold": {
      "calls": 192,
      "inclusive_ms": 25.003,
      "self_ms": 21.639
    }
  },
  "trace_method_attribution_repeated_prefix_cold": {
    "PagedBlockManager.allocate": {
      "by_phase": {},
      "cpu_calls": 9,
      "cpu_inclusive_ms": 0.097,
      "cpu_max_ms": 0.046,
      "cpu_self_ms": 0.097,
      "gpu_annotation_count": 0,
      "gpu_annotation_sum_ms": null,
      "gpu_kernel_ms": null,
      "gpu_kernels": 0
    },
    "PagedBlockManager.get": {
      "by_phase": {},
      "cpu_calls": 351,
      "cpu_inclusive_ms": 2.536,
      "cpu_max_ms": 0.037,
      "cpu_self_ms": 2.536,
      "gpu_annotation_count": 0,
      "gpu_annotation_sum_ms": null,
      "gpu_kernel_ms": null,
      "gpu_kernels": 0
    },
    "PagedBlockManager.record_append": {
      "by_phase": {},
      "cpu_calls": 24,
      "cpu_inclusive_ms": 0.15,
      "cpu_max_ms": 0.008,
      "cpu_self_ms": 0.15,
      "gpu_annotation_count": 0,
      "gpu_annotation_sum_ms": null,
      "gpu_kernel_ms": null,
      "gpu_kernels": 0
    },
    "PagedBlockManager.refcount": {
      "by_phase": {},
      "cpu_calls": 63,
      "cpu_inclusive_ms": 1.162,
      "cpu_max_ms": 0.035,
      "cpu_self_ms": 0.592,
      "gpu_annotation_count": 0,
      "gpu_annotation_sum_ms": null,
      "gpu_kernel_ms": null,
      "gpu_kernels": 0
    },
    "PagedBlockManager.release": {
      "by_phase": {},
      "cpu_calls": 9,
      "cpu_inclusive_ms": 0.194,
      "cpu_max_ms": 0.039,
      "cpu_self_ms": 0.194,
      "gpu_annotation_count": 0,
      "gpu_annotation_sum_ms": null,
      "gpu_kernel_ms": null,
      "gpu_kernels": 0
    },
    "PagedKVCache._append_layer": {
      "by_phase": {
        "DECODE": {
          "gpu_kernel_ms": 0.088,
          "gpu_kernels": 36
        },
        "PREFILL": {
          "gpu_kernel_ms": 0.504,
          "gpu_kernels": 108
        }
      },
      "cpu_calls": 24,
      "cpu_inclusive_ms": 13.761,
      "cpu_max_ms": 2.247,
      "cpu_self_ms": 12.072,
      "gpu_annotation_count": 24,
      "gpu_annotation_sum_ms": 0.67,
      "gpu_kernel_ms": 0.592,
      "gpu_kernels": 144
    }
  }
}
```
</details>

| Rank | Other measured candidate | Score ms |
| --- | --- | --- |
| 4 | Radix state snapshot/restore and copy-on-write block overhead | 18.44 |
| 5 | Device memcpy/memset overhead; allocator churn reported separately | 1.31 |
| 6 | Host synchronization / wall overhead outside CUDA stream events | -0.07 |

#### Radix suffix/full-hit and copy-on-write observations

Radix/state snapshot-restore-COW score: 18.44 ms mean CPU self-time per target request in `paged_radix` (ranking position #4).

- Radix/state/COW-attributed CPU self time in paged_radix averages 18.44 ms per target request across scenarios.
- Largest state/radix contributors in repeated_prefix_suffix: [{'label': 'runtime.snapshot_state', 'calls': 1, 'inclusive_ms': 60.819, 'self_ms': 60.762}, {'label': 'state.restore_state', 'calls': 1, 'inclusive_ms': 0.648, 'self_ms': 0.608}, {'label': 'PagedKVCache._cow_block', 'calls': 2, 'inclusive_ms': 0.413, 'self_ms': 0.384}].

`paged_radix` / `repeated_prefix_suffix` selected instrumentation: CacheRuntime.insert_prefix (1 calls; incl 61.02 ms; self 0.05 ms); runtime.snapshot_state (1 calls; incl 60.82 ms; self 60.76 ms); state.restore_state (1 calls; incl 0.65 ms; self 0.61 ms); PagedKVCache._cow_block (2 calls; incl 0.41 ms; self 0.38 ms); RadixPrefixCache.insert (1 calls; incl 0.15 ms; self 0.15 ms); CacheRuntime.lookup_prefix (1 calls; incl 0.13 ms; self 0.01 ms); RadixPrefixCache.lookup (1 calls; incl 0.12 ms; self 0.10 ms); PagedKVCache.snapshot (1 calls; incl 0.06 ms; self 0.05 ms); PagedCacheSnapshot.restore (1 calls; incl 0.04 ms; self 0.03 ms); RadixPrefixCache._touch_path (1 calls; incl 0.01 ms; self 0.01 ms)

`paged_radix` / `repeated_prefix_full` selected instrumentation: state.restore_state (1 calls; incl 0.68 ms; self 0.62 ms); PagedKVCache._cow_block (1 calls; incl 0.21 ms; self 0.20 ms); CacheRuntime.lookup_prefix (1 calls; incl 0.15 ms; self 0.01 ms); RadixPrefixCache.lookup (1 calls; incl 0.14 ms; self 0.12 ms); PagedCacheSnapshot.restore (1 calls; incl 0.05 ms; self 0.04 ms); RadixPrefixCache._touch_path (1 calls; incl 0.02 ms; self 0.02 ms); RadixPrefixCache.release (1 calls; incl 0.01 ms; self 0.01 ms)

### 3.2 Model `lfm25` (LiquidAI/LFM2.5-350M)

Architecture context: 16 decoder layers: 10 short-convolution mixer layers (rolling conv state, no KV cache) plus 6 full-attention grouped-query layers that use the injected KV cache.

Instrumentation-derived cached-attention layer activity: `repeated_prefix_cold`: 186 `PagedKVCache.attend` calls in 31 decode steps (≈6.00 calls/decode step); `repeated_prefix_suffix`: 186 `PagedKVCache.attend` calls in 31 decode steps (≈6.00 calls/decode step).

Validation against `generate` / deterministic repeats: `off_off` 4/4 scenarios matched reference; `paged_only` 4/4 scenarios matched reference; `radix_only` 4/4 scenarios matched reference; `paged_radix` 4/4 scenarios matched reference.

#### Timing (full 32-token requests; median of repeats where available)

| Scenario | Mode | Total ms | Total CV% | Prefill ms | Decode ms | ITL ms | TTFT ms | CUDA-event total ms | CUDA-event decode ms | Decode steps | Repeats |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| repeated_prefix_cold | off_off | 2778.64 | 27.3 | 139.02 | 2638.27 | 85.105 | 140.29 | 2777.50 | 2638.20 | 31 | 2 |
| repeated_prefix_suffix | off_off | 2425.72 | 0.0 | 148.74 | 2275.92 | 73.417 | 149.66 | 2425.04 | 2275.82 | 31 | 2 |
| repeated_prefix_full | off_off | 2426.75 | 0.5 | 148.59 | 2277.15 | 73.457 | 149.50 | 2426.09 | 2277.06 | 31 | 2 |
| unrelated_prompt_cold | off_off | 2358.50 | 0.3 | 96.82 | 2260.67 | 72.925 | 97.73 | 2357.85 | 2260.59 | 31 | 2 |
| repeated_prefix_cold | paged_only | 2707.14 | 20.1 | 152.74 | 2553.18 | 82.361 | 153.77 | 2706.28 | 2553.12 | 31 | 2 |
| repeated_prefix_suffix | paged_only | 2466.96 | 0.3 | 166.45 | 2299.39 | 74.174 | 167.22 | 2466.39 | 2299.30 | 31 | 2 |
| repeated_prefix_full | paged_only | 2473.83 | 0.0 | 166.40 | 2306.18 | 74.393 | 167.25 | 2473.16 | 2306.09 | 31 | 2 |
| unrelated_prompt_cold | paged_only | 2381.15 | 0.6 | 100.45 | 2279.36 | 73.528 | 101.53 | 2380.41 | 2279.26 | 31 | 2 |
| repeated_prefix_cold | radix_only | 2399.99 | 1.0 | 135.97 | 2262.93 | 72.998 | 137.00 | 2399.11 | 2262.86 | 31 | 2 |
| repeated_prefix_suffix | radix_only | 2345.73 | 0.5 | 77.89 | 2267.11 | 73.132 | 78.53 | 2345.23 | 2267.02 | 31 | 2 |
| repeated_prefix_full | radix_only | 2274.54 | 0.0 | 0.48 | 2273.37 | 73.335 | 1.06 | 2273.99 | 2273.28 | 31 | 2 |
| unrelated_prompt_cold | radix_only | 2357.96 | 0.3 | 96.94 | 2260.14 | 72.908 | 97.71 | 2357.37 | 2260.05 | 31 | 2 |
| repeated_prefix_cold | paged_radix | 2695.86 | 19.1 | 152.57 | 2542.19 | 82.006 | 153.57 | 2694.99 | 2542.11 | 31 | 2 |
| repeated_prefix_suffix | paged_radix | 2381.52 | 0.4 | 79.37 | 2301.24 | 74.233 | 80.09 | 2380.88 | 2301.10 | 31 | 2 |
| repeated_prefix_full | paged_radix | 2306.45 | 0.1 | 0.48 | 2305.25 | 74.363 | 1.02 | 2305.92 | 2305.16 | 31 | 2 |
| unrelated_prompt_cold | paged_radix | 2381.97 | 0.6 | 99.99 | 2280.96 | 73.579 | 100.86 | 2381.32 | 2280.86 | 31 | 2 |

#### Mode comparison deltas (timing medians)

| Scenario | Comparison | Δ Total | Δ Prefill | Δ Decode | Δ ITL | Δ TTFT | Δ CUDA decode |
| --- | --- | --- | --- | --- | --- | --- | --- |
| repeated_prefix_cold | paged_only vs off_off | -71.50 ms (-2.6%) | +13.72 ms (+9.9%) | -85.09 ms (-3.2%) | -2.74 ms (-3.2%) | +13.48 ms (+9.6%) | -85.08 ms (-3.2%) |
| repeated_prefix_suffix | paged_only vs off_off | +41.24 ms (+1.7%) | +17.71 ms (+11.9%) | +23.46 ms (+1.0%) | +0.76 ms (+1.0%) | +17.55 ms (+11.7%) | +23.48 ms (+1.0%) |
| repeated_prefix_full | paged_only vs off_off | +47.08 ms (+1.9%) | +17.82 ms (+12.0%) | +29.03 ms (+1.3%) | +0.94 ms (+1.3%) | +17.76 ms (+11.9%) | +29.02 ms (+1.3%) |
| unrelated_prompt_cold | paged_only vs off_off | +22.65 ms (+1.0%) | +3.63 ms (+3.7%) | +18.69 ms (+0.8%) | +0.60 ms (+0.8%) | +3.80 ms (+3.9%) | +18.68 ms (+0.8%) |
| repeated_prefix_cold | paged_radix vs radix_only | +295.88 ms (+12.3%) | +16.60 ms (+12.2%) | +279.26 ms (+12.3%) | +9.01 ms (+12.3%) | +16.58 ms (+12.1%) | +279.25 ms (+12.3%) |
| repeated_prefix_suffix | paged_radix vs radix_only | +35.79 ms (+1.5%) | +1.47 ms (+1.9%) | +34.13 ms (+1.5%) | +1.10 ms (+1.5%) | +1.56 ms (+2.0%) | +34.08 ms (+1.5%) |
| repeated_prefix_full | paged_radix vs radix_only | +31.91 ms (+1.4%) | -0.00 ms (-0.2%) | +31.88 ms (+1.4%) | +1.03 ms (+1.4%) | -0.04 ms (-3.8%) | +31.88 ms (+1.4%) |
| unrelated_prompt_cold | paged_radix vs radix_only | +24.02 ms (+1.0%) | +3.05 ms (+3.1%) | +20.81 ms (+0.9%) | +0.67 ms (+0.9%) | +3.15 ms (+3.2%) | +20.80 ms (+0.9%) |
| repeated_prefix_cold | radix_only vs off_off | -378.65 ms (-13.6%) | -3.04 ms (-2.2%) | -375.34 ms (-14.2%) | -12.11 ms (-14.2%) | -3.29 ms (-2.3%) | -375.33 ms (-14.2%) |
| repeated_prefix_suffix | radix_only vs off_off | -79.98 ms (-3.3%) | -70.84 ms (-47.6%) | -8.81 ms (-0.4%) | -0.28 ms (-0.4%) | -71.13 ms (-47.5%) | -8.79 ms (-0.4%) |
| repeated_prefix_full | radix_only vs off_off | -152.21 ms (-6.3%) | -148.10 ms (-99.7%) | -3.78 ms (-0.2%) | -0.12 ms (-0.2%) | -148.43 ms (-99.3%) | -3.79 ms (-0.2%) |
| unrelated_prompt_cold | radix_only vs off_off | -0.54 ms (-0.0%) | +0.12 ms (+0.1%) | -0.53 ms (-0.0%) | -0.02 ms (-0.0%) | -0.02 ms (-0.0%) | -0.53 ms (-0.0%) |
| repeated_prefix_cold | paged_radix vs paged_only | -11.28 ms (-0.4%) | -0.16 ms (-0.1%) | -10.99 ms (-0.4%) | -0.35 ms (-0.4%) | -0.20 ms (-0.1%) | -11.00 ms (-0.4%) |
| repeated_prefix_suffix | paged_radix vs paged_only | -85.44 ms (-3.5%) | -87.08 ms (-52.3%) | +1.85 ms (+0.1%) | +0.06 ms (+0.1%) | -87.12 ms (-52.1%) | +1.80 ms (+0.1%) |
| repeated_prefix_full | paged_radix vs paged_only | -167.38 ms (-6.8%) | -165.92 ms (-99.7%) | -0.93 ms (-0.0%) | -0.03 ms (-0.0%) | -166.23 ms (-99.4%) | -0.93 ms (-0.0%) |
| unrelated_prompt_cold | paged_radix vs paged_only | +0.82 ms (+0.0%) | -0.46 ms (-0.5%) | +1.60 ms (+0.1%) | +0.05 ms (+0.1%) | -0.67 ms (-0.7%) | +1.59 ms (+0.1%) |
| repeated_prefix_cold | paged_radix vs off_off | -82.78 ms (-3.0%) | +13.55 ms (+9.8%) | -96.08 ms (-3.6%) | -3.10 ms (-3.6%) | +13.28 ms (+9.5%) | -96.08 ms (-3.6%) |
| repeated_prefix_suffix | paged_radix vs off_off | -44.19 ms (-1.8%) | -69.37 ms (-46.6%) | +25.31 ms (+1.1%) | +0.82 ms (+1.1%) | -69.57 ms (-46.5%) | +25.29 ms (+1.1%) |
| repeated_prefix_full | paged_radix vs off_off | -120.30 ms (-5.0%) | -148.10 ms (-99.7%) | +28.10 ms (+1.2%) | +0.91 ms (+1.2%) | -148.47 ms (-99.3%) | +28.09 ms (+1.2%) |
| unrelated_prompt_cold | paged_radix vs off_off | +23.47 ms (+1.0%) | +3.17 ms (+3.3%) | +20.28 ms (+0.9%) | +0.65 ms (+0.9%) | +3.13 ms (+3.2%) | +20.27 ms (+0.9%) |

#### Radix scenario/hit coverage

| Mode | Scenario | Prompt tokens | Output tokens | Lookup hit | Matched tokens | Suffix tokens | Full hit | Radix miss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| radix_only | repeated_prefix_cold | 139 | 32 | False | 0 | 139 | False | True |
| radix_only | repeated_prefix_suffix | 153 | 32 | True | 139 | 14 | False | False |
| radix_only | repeated_prefix_full | 153 | 32 | True | 153 | 0 | True | False |
| radix_only | unrelated_prompt_cold | 67 | 32 | False | 0 | 67 | False | True |
| paged_radix | repeated_prefix_cold | 139 | 32 | False | 0 | 139 | False | True |
| paged_radix | repeated_prefix_suffix | 153 | 32 | True | 139 | 14 | False | False |
| paged_radix | repeated_prefix_full | 153 | 32 | True | 153 | 0 | True | False |
| paged_radix | unrelated_prompt_cold | 67 | 32 | False | 0 | 67 | False | True |

#### Per-operation instrumentation (target 32-output-token request)

Monkeypatched Python method timers split inclusive and self time by phase. `self_ms` subtracts only time inside other instrumented cache/runtime method annotations, not ordinary PyTorch operator dispatch or Python work inside the method, so inclusive time is the method-cost measure and trace CPU-op tables provide the operator breakdown. Only target-request methods after seed execution are counted.

| Mode | Scenario | Top methods by inclusive CPU time |
| --- | --- | --- |
| off_off | repeated_prefix_cold | attention.cached_attention (192 calls; incl 46.82 ms; self 2.05 ms); attention.dense_causal_attention (192 calls; incl 41.91 ms; self 36.42 ms); attention._repeat_kv (384 calls; incl 5.49 ms; self 5.49 ms); ContiguousKVCache.update (192 calls; incl 2.86 ms; self 2.86 ms); state.release_state (1 calls; incl 0.03 ms; self 0.01 ms); ContiguousKVCache.release (1 calls; incl 0.02 ms; self 0.02 ms) |
| off_off | repeated_prefix_suffix | attention.cached_attention (192 calls; incl 36.75 ms; self 2.25 ms); attention.dense_causal_attention (192 calls; incl 31.38 ms; self 25.18 ms); attention._repeat_kv (384 calls; incl 6.20 ms; self 6.20 ms); ContiguousKVCache.update (192 calls; incl 3.12 ms; self 3.12 ms); state.release_state (1 calls; incl 0.03 ms; self 0.01 ms); ContiguousKVCache.release (1 calls; incl 0.02 ms; self 0.02 ms) |
| off_off | repeated_prefix_full | attention.cached_attention (192 calls; incl 48.51 ms; self 2.93 ms); attention.dense_causal_attention (192 calls; incl 41.41 ms; self 33.08 ms); attention._repeat_kv (384 calls; incl 8.33 ms; self 8.33 ms); ContiguousKVCache.update (192 calls; incl 4.17 ms; self 4.17 ms); state.release_state (1 calls; incl 0.04 ms; self 0.02 ms); ContiguousKVCache.release (1 calls; incl 0.03 ms; self 0.03 ms) |
| off_off | unrelated_prompt_cold | attention.cached_attention (192 calls; incl 72.79 ms; self 4.40 ms); attention.dense_causal_attention (192 calls; incl 62.28 ms; self 50.02 ms); attention._repeat_kv (384 calls; incl 12.26 ms; self 12.26 ms); ContiguousKVCache.update (192 calls; incl 6.10 ms; self 6.10 ms); state.release_state (1 calls; incl 0.07 ms; self 0.03 ms); ContiguousKVCache.release (1 calls; incl 0.04 ms; self 0.04 ms) |
| paged_only | repeated_prefix_cold | attention.cached_attention (192 calls; incl 750.49 ms; self 1.28 ms); PagedKVCache.attend (192 calls; incl 749.22 ms; self 698.54 ms); paged._expand_kv_heads (3888 calls; incl 38.94 ms; self 38.94 ms); PagedKVCache._append_layer (192 calls; incl 11.04 ms; self 9.76 ms); PagedBlockManager.refcount (229 calls; incl 1.01 ms; self 0.83 ms); PagedBlockManager.get (2413 calls; incl 0.94 ms; self 0.94 ms); state.release_state (1 calls; incl 0.27 ms; self 0.01 ms) |
| paged_only | repeated_prefix_suffix | attention.cached_attention (192 calls; incl 286.47 ms; self 1.34 ms); PagedKVCache.attend (192 calls; incl 285.13 ms; self 231.67 ms); paged._expand_kv_heads (4224 calls; incl 43.27 ms; self 43.27 ms); PagedKVCache._append_layer (192 calls; incl 9.36 ms; self 8.01 ms); PagedBlockManager.get (2592 calls; incl 1.09 ms; self 1.09 ms); PagedBlockManager.refcount (234 calls; incl 1.06 ms; self 0.86 ms); state.release_state (1 calls; incl 0.22 ms; self 0.01 ms) |
| paged_only | repeated_prefix_full | attention.cached_attention (192 calls; incl 359.54 ms; self 1.85 ms); PagedKVCache.attend (192 calls; incl 357.69 ms; self 282.28 ms); paged._expand_kv_heads (4224 calls; incl 61.38 ms; self 61.38 ms); PagedKVCache._append_layer (192 calls; incl 12.76 ms; self 10.90 ms); PagedBlockManager.get (2592 calls; incl 1.64 ms; self 1.64 ms); PagedBlockManager.refcount (234 calls; incl 1.47 ms; self 1.20 ms); state.release_state (1 calls; incl 0.28 ms; self 0.01 ms) |
| paged_only | unrelated_prompt_cold | attention.cached_attention (192 calls; incl 305.45 ms; self 2.68 ms); PagedKVCache.attend (192 calls; incl 302.78 ms; self 237.59 ms); paged._expand_kv_heads (2160 calls; incl 47.44 ms; self 47.44 ms); PagedKVCache._append_layer (192 calls; incl 16.90 ms; self 14.27 ms); PagedBlockManager.refcount (209 calls; incl 2.08 ms; self 1.72 ms); PagedBlockManager.get (1505 calls; incl 1.33 ms; self 1.33 ms); PagedBlockManager.record_append (192 calls; incl 0.38 ms; self 0.38 ms) |
| radix_only | repeated_prefix_cold | attention.cached_attention (192 calls; incl 45.76 ms; self 2.02 ms); attention.dense_causal_attention (192 calls; incl 40.90 ms; self 35.49 ms); attention._repeat_kv (384 calls; incl 5.41 ms; self 5.41 ms); ContiguousKVCache.update (192 calls; incl 2.84 ms; self 2.84 ms); CacheRuntime.insert_prefix (1 calls; incl 0.15 ms; self 0.01 ms); runtime.snapshot_state (1 calls; incl 0.10 ms; self 0.09 ms); CacheRuntime.lookup_prefix (1 calls; incl 0.04 ms; self 0.01 ms) |
| radix_only | repeated_prefix_suffix | attention.cached_attention (192 calls; incl 59.11 ms; self 2.22 ms); attention.dense_causal_attention (192 calls; incl 53.69 ms; self 33.07 ms); attention._repeat_kv (384 calls; incl 20.62 ms; self 20.62 ms); ContiguousKVCache.update (192 calls; incl 3.20 ms; self 3.20 ms); CacheRuntime.insert_prefix (1 calls; incl 0.19 ms; self 0.01 ms); runtime.snapshot_state (1 calls; incl 0.12 ms; self 0.11 ms); state.restore_state (1 calls; incl 0.12 ms; self 0.11 ms) |
| radix_only | repeated_prefix_full | attention.cached_attention (186 calls; incl 45.16 ms; self 2.86 ms); attention.dense_causal_attention (186 calls; incl 38.16 ms; self 30.41 ms); attention._repeat_kv (372 calls; incl 7.76 ms; self 7.76 ms); ContiguousKVCache.update (186 calls; incl 4.13 ms; self 4.13 ms); state.restore_state (1 calls; incl 0.24 ms; self 0.23 ms); CacheRuntime.lookup_prefix (1 calls; incl 0.07 ms; self 0.01 ms); RadixPrefixCache.lookup (1 calls; incl 0.07 ms; self 0.06 ms) |
| radix_only | unrelated_prompt_cold | attention.cached_attention (192 calls; incl 71.20 ms; self 4.48 ms); attention.dense_causal_attention (192 calls; incl 60.59 ms; self 48.85 ms); attention._repeat_kv (384 calls; incl 11.75 ms; self 11.75 ms); ContiguousKVCache.update (192 calls; incl 6.13 ms; self 6.13 ms); CacheRuntime.insert_prefix (1 calls; incl 0.25 ms; self 0.02 ms); runtime.snapshot_state (1 calls; incl 0.19 ms; self 0.16 ms); state.release_state (1 calls; incl 0.06 ms; self 0.02 ms) |
| paged_radix | repeated_prefix_cold | attention.cached_attention (192 calls; incl 729.34 ms; self 1.38 ms); PagedKVCache.attend (192 calls; incl 727.96 ms; self 676.95 ms); paged._expand_kv_heads (3888 calls; incl 39.58 ms; self 39.58 ms); PagedKVCache._append_layer (192 calls; incl 10.72 ms; self 9.38 ms); PagedBlockManager.refcount (229 calls; incl 0.98 ms; self 0.82 ms); PagedBlockManager.get (2415 calls; incl 0.94 ms; self 0.94 ms); CacheRuntime.insert_prefix (1 calls; incl 0.64 ms; self 0.01 ms) |
| paged_radix | repeated_prefix_suffix | attention.cached_attention (192 calls; incl 260.67 ms; self 1.43 ms); PagedKVCache.attend (192 calls; incl 259.24 ms; self 205.07 ms); paged._expand_kv_heads (4224 calls; incl 44.56 ms; self 44.56 ms); PagedKVCache._append_layer (192 calls; incl 8.70 ms; self 7.16 ms); PagedBlockManager.get (2509 calls; incl 1.21 ms; self 1.21 ms); PagedBlockManager.refcount (195 calls; incl 1.05 ms; self 0.87 ms); PagedKVCache._cow_block (2 calls; incl 0.19 ms; self 0.17 ms) |
| paged_radix | repeated_prefix_full | attention.cached_attention (186 calls; incl 331.04 ms; self 1.80 ms); PagedKVCache.attend (186 calls; incl 329.24 ms; self 259.61 ms); paged._expand_kv_heads (4104 calls; incl 57.77 ms; self 57.77 ms); PagedKVCache._append_layer (186 calls; incl 10.68 ms; self 8.87 ms); PagedBlockManager.get (2424 calls; incl 1.53 ms; self 1.53 ms); PagedBlockManager.refcount (184 calls; incl 1.31 ms; self 1.09 ms); state.restore_state (1 calls; incl 0.43 ms; self 0.38 ms) |
| paged_radix | unrelated_prompt_cold | attention.cached_attention (192 calls; incl 308.45 ms; self 2.68 ms); PagedKVCache.attend (192 calls; incl 305.76 ms; self 240.51 ms); paged._expand_kv_heads (2160 calls; incl 47.43 ms; self 47.43 ms); PagedKVCache._append_layer (192 calls; incl 16.92 ms; self 14.27 ms); PagedBlockManager.refcount (209 calls; incl 1.98 ms; self 1.63 ms); PagedBlockManager.get (1507 calls; incl 1.38 ms; self 1.38 ms); PagedBlockManager.record_append (192 calls; incl 0.36 ms; self 0.36 ms) |

**Phase-split top methods (PREFILL vs DECODE):**

| Mode | Scenario | PREFILL top methods (inclusive) | DECODE top methods (inclusive) |
| --- | --- | --- | --- |
| off_off | repeated_prefix_cold | attention.cached_attention (6 calls; incl 14.70 ms; self 0.08 ms); attention.dense_causal_attention (6 calls; incl 14.60 ms; self 14.42 ms); attention._repeat_kv (12 calls; incl 0.18 ms; self 0.18 ms); ContiguousKVCache.update (6 calls; incl 0.02 ms; self 0.02 ms) | attention.cached_attention (186 calls; incl 32.12 ms; self 1.97 ms); attention.dense_causal_attention (186 calls; incl 27.31 ms; self 22.00 ms); attention._repeat_kv (372 calls; incl 5.31 ms; self 5.31 ms); ContiguousKVCache.update (186 calls; incl 2.84 ms; self 2.84 ms) |
| off_off | repeated_prefix_suffix | attention.cached_attention (6 calls; incl 1.27 ms; self 0.06 ms); attention.dense_causal_attention (6 calls; incl 1.19 ms; self 1.02 ms); attention._repeat_kv (12 calls; incl 0.17 ms; self 0.17 ms); ContiguousKVCache.update (6 calls; incl 0.01 ms; self 0.01 ms) | attention.cached_attention (186 calls; incl 35.48 ms; self 2.18 ms); attention.dense_causal_attention (186 calls; incl 30.19 ms; self 24.15 ms); attention._repeat_kv (372 calls; incl 6.03 ms; self 6.03 ms); ContiguousKVCache.update (186 calls; incl 3.11 ms; self 3.11 ms) |
| off_off | repeated_prefix_full | attention.cached_attention (6 calls; incl 1.76 ms; self 0.09 ms); attention.dense_causal_attention (6 calls; incl 1.66 ms; self 1.43 ms); attention._repeat_kv (12 calls; incl 0.23 ms; self 0.23 ms); ContiguousKVCache.update (6 calls; incl 0.02 ms; self 0.02 ms) | attention.cached_attention (186 calls; incl 46.75 ms; self 2.84 ms); attention.dense_causal_attention (186 calls; incl 39.75 ms; self 31.65 ms); attention._repeat_kv (372 calls; incl 8.10 ms; self 8.10 ms); ContiguousKVCache.update (186 calls; incl 4.15 ms; self 4.15 ms) |
| off_off | unrelated_prompt_cold | attention.cached_attention (6 calls; incl 2.49 ms; self 0.14 ms); attention.dense_causal_attention (6 calls; incl 2.33 ms; self 2.02 ms); attention._repeat_kv (12 calls; incl 0.31 ms; self 0.31 ms); ContiguousKVCache.update (6 calls; incl 0.02 ms; self 0.02 ms) | attention.cached_attention (186 calls; incl 70.30 ms; self 4.27 ms); attention.dense_causal_attention (186 calls; incl 59.95 ms; self 48.00 ms); attention._repeat_kv (372 calls; incl 11.95 ms; self 11.95 ms); ContiguousKVCache.update (186 calls; incl 6.08 ms; self 6.08 ms) |
| paged_only | repeated_prefix_cold | attention.cached_attention (6 calls; incl 36.04 ms; self 0.06 ms); PagedKVCache.attend (6 calls; incl 35.98 ms; self 28.81 ms); PagedKVCache._append_layer (6 calls; incl 3.63 ms; self 3.51 ms); paged._expand_kv_heads (108 calls; incl 3.52 ms; self 3.52 ms); PagedBlockManager.refcount (45 calls; incl 0.08 ms; self 0.06 ms) | attention.cached_attention (186 calls; incl 714.46 ms; self 1.22 ms); PagedKVCache.attend (186 calls; incl 713.24 ms; self 669.73 ms); paged._expand_kv_heads (3780 calls; incl 35.42 ms; self 35.42 ms); PagedKVCache._append_layer (186 calls; incl 7.42 ms; self 6.25 ms); PagedBlockManager.refcount (184 calls; incl 0.93 ms; self 0.77 ms) |
| paged_only | repeated_prefix_suffix | attention.cached_attention (6 calls; incl 48.99 ms; self 0.06 ms); PagedKVCache.attend (6 calls; incl 48.94 ms; self 46.12 ms); PagedKVCache._append_layer (6 calls; incl 1.67 ms; self 1.55 ms); paged._expand_kv_heads (120 calls; incl 1.12 ms; self 1.12 ms); PagedBlockManager.refcount (50 calls; incl 0.08 ms; self 0.06 ms) | attention.cached_attention (186 calls; incl 237.48 ms; self 1.28 ms); PagedKVCache.attend (186 calls; incl 236.19 ms; self 185.55 ms); paged._expand_kv_heads (4104 calls; incl 42.15 ms; self 42.15 ms); PagedKVCache._append_layer (186 calls; incl 7.69 ms; self 6.46 ms); PagedBlockManager.get (2422 calls; incl 1.04 ms; self 1.04 ms) |
| paged_only | repeated_prefix_full | attention.cached_attention (6 calls; incl 18.95 ms; self 0.06 ms); PagedKVCache.attend (6 calls; incl 18.90 ms; self 15.42 ms); PagedKVCache._append_layer (6 calls; incl 2.01 ms; self 1.87 ms); paged._expand_kv_heads (120 calls; incl 1.43 ms; self 1.43 ms); PagedBlockManager.refcount (50 calls; incl 0.10 ms; self 0.08 ms) | attention.cached_attention (186 calls; incl 340.59 ms; self 1.80 ms); PagedKVCache.attend (186 calls; incl 338.79 ms; self 266.86 ms); paged._expand_kv_heads (4104 calls; incl 59.94 ms; self 59.94 ms); PagedKVCache._append_layer (186 calls; incl 10.75 ms; self 9.03 ms); PagedBlockManager.get (2422 calls; incl 1.57 ms; self 1.57 ms) |
| paged_only | unrelated_prompt_cold | attention.cached_attention (6 calls; incl 11.18 ms; self 0.08 ms); PagedKVCache.attend (6 calls; incl 11.11 ms; self 8.49 ms); PagedKVCache._append_layer (6 calls; incl 1.47 ms; self 1.34 ms); paged._expand_kv_heads (60 calls; incl 1.12 ms; self 1.12 ms); PagedBlockManager.refcount (25 calls; incl 0.09 ms; self 0.07 ms) | attention.cached_attention (186 calls; incl 294.27 ms; self 2.60 ms); PagedKVCache.attend (186 calls; incl 291.67 ms; self 229.10 ms); paged._expand_kv_heads (2100 calls; incl 46.32 ms; self 46.32 ms); PagedKVCache._append_layer (186 calls; incl 15.43 ms; self 12.93 ms); PagedBlockManager.refcount (184 calls; incl 2.00 ms; self 1.65 ms) |
| radix_only | repeated_prefix_cold | attention.cached_attention (6 calls; incl 14.59 ms; self 0.08 ms); attention.dense_causal_attention (6 calls; incl 14.49 ms; self 14.32 ms); attention._repeat_kv (12 calls; incl 0.17 ms; self 0.17 ms); CacheRuntime.insert_prefix (1 calls; incl 0.15 ms; self 0.01 ms); runtime.snapshot_state (1 calls; incl 0.10 ms; self 0.09 ms) | attention.cached_attention (186 calls; incl 31.17 ms; self 1.94 ms); attention.dense_causal_attention (186 calls; incl 26.40 ms; self 21.17 ms); attention._repeat_kv (372 calls; incl 5.24 ms; self 5.24 ms); ContiguousKVCache.update (186 calls; incl 2.83 ms; self 2.83 ms) |
| radix_only | repeated_prefix_suffix | attention.cached_attention (6 calls; incl 9.36 ms; self 0.11 ms); attention.dense_causal_attention (6 calls; incl 9.17 ms; self 8.98 ms); CacheRuntime.insert_prefix (1 calls; incl 0.19 ms; self 0.01 ms); attention._repeat_kv (12 calls; incl 0.19 ms; self 0.19 ms); runtime.snapshot_state (1 calls; incl 0.12 ms; self 0.11 ms) | attention.cached_attention (186 calls; incl 49.75 ms; self 2.11 ms); attention.dense_causal_attention (186 calls; incl 44.53 ms; self 24.09 ms); attention._repeat_kv (372 calls; incl 20.44 ms; self 20.44 ms); ContiguousKVCache.update (186 calls; incl 3.12 ms; self 3.12 ms) |
| radix_only | repeated_prefix_full | state.restore_state (1 calls; incl 0.24 ms; self 0.23 ms); CacheRuntime.lookup_prefix (1 calls; incl 0.07 ms; self 0.01 ms); RadixPrefixCache.lookup (1 calls; incl 0.07 ms; self 0.06 ms); CacheRuntime.release_match (1 calls; incl 0.01 ms; self 0.00 ms); RadixPrefixCache._touch_path (1 calls; incl 0.01 ms; self 0.01 ms) | attention.cached_attention (186 calls; incl 45.16 ms; self 2.86 ms); attention.dense_causal_attention (186 calls; incl 38.16 ms; self 30.41 ms); attention._repeat_kv (372 calls; incl 7.76 ms; self 7.76 ms); ContiguousKVCache.update (186 calls; incl 4.13 ms; self 4.13 ms) |
| radix_only | unrelated_prompt_cold | attention.cached_attention (6 calls; incl 2.40 ms; self 0.13 ms); attention.dense_causal_attention (6 calls; incl 2.25 ms; self 1.95 ms); attention._repeat_kv (12 calls; incl 0.30 ms; self 0.30 ms); CacheRuntime.insert_prefix (1 calls; incl 0.25 ms; self 0.02 ms); runtime.snapshot_state (1 calls; incl 0.19 ms; self 0.16 ms) | attention.cached_attention (186 calls; incl 68.80 ms; self 4.36 ms); attention.dense_causal_attention (186 calls; incl 58.35 ms; self 46.90 ms); attention._repeat_kv (372 calls; incl 11.45 ms; self 11.45 ms); ContiguousKVCache.update (186 calls; incl 6.10 ms; self 6.10 ms) |
| paged_radix | repeated_prefix_cold | attention.cached_attention (6 calls; incl 35.64 ms; self 0.06 ms); PagedKVCache.attend (6 calls; incl 35.58 ms; self 28.64 ms); paged._expand_kv_heads (108 calls; incl 3.57 ms; self 3.57 ms); PagedKVCache._append_layer (6 calls; incl 3.34 ms; self 3.23 ms); CacheRuntime.insert_prefix (1 calls; incl 0.64 ms; self 0.01 ms) | attention.cached_attention (186 calls; incl 693.69 ms; self 1.31 ms); PagedKVCache.attend (186 calls; incl 692.38 ms; self 648.31 ms); paged._expand_kv_heads (3780 calls; incl 36.01 ms; self 36.01 ms); PagedKVCache._append_layer (186 calls; incl 7.38 ms; self 6.15 ms); PagedBlockManager.refcount (184 calls; incl 0.91 ms; self 0.76 ms) |
| paged_radix | repeated_prefix_suffix | attention.cached_attention (6 calls; incl 15.33 ms; self 0.05 ms); PagedKVCache.attend (6 calls; incl 15.29 ms; self 12.78 ms); paged._expand_kv_heads (120 calls; incl 1.94 ms; self 1.94 ms); PagedKVCache._append_layer (6 calls; incl 0.54 ms; self 0.39 ms); CacheRuntime.insert_prefix (1 calls; incl 0.16 ms; self 0.01 ms) | attention.cached_attention (186 calls; incl 245.34 ms; self 1.39 ms); PagedKVCache.attend (186 calls; incl 243.95 ms; self 192.28 ms); paged._expand_kv_heads (4104 calls; incl 42.62 ms; self 42.62 ms); PagedKVCache._append_layer (186 calls; incl 8.17 ms; self 6.77 ms); PagedBlockManager.get (2424 calls; incl 1.16 ms; self 1.16 ms) |
| paged_radix | repeated_prefix_full | state.restore_state (1 calls; incl 0.43 ms; self 0.38 ms); CacheRuntime.lookup_prefix (1 calls; incl 0.12 ms; self 0.01 ms); RadixPrefixCache.lookup (1 calls; incl 0.11 ms; self 0.10 ms); PagedCacheSnapshot.restore (1 calls; incl 0.04 ms; self 0.03 ms); CacheRuntime.release_match (1 calls; incl 0.01 ms; self 0.01 ms) | attention.cached_attention (186 calls; incl 331.04 ms; self 1.80 ms); PagedKVCache.attend (186 calls; incl 329.24 ms; self 259.61 ms); paged._expand_kv_heads (4104 calls; incl 57.77 ms; self 57.77 ms); PagedKVCache._append_layer (186 calls; incl 10.68 ms; self 8.87 ms); PagedBlockManager.get (2424 calls; incl 1.53 ms; self 1.53 ms) |
| paged_radix | unrelated_prompt_cold | attention.cached_attention (6 calls; incl 11.21 ms; self 0.08 ms); PagedKVCache.attend (6 calls; incl 11.13 ms; self 8.54 ms); PagedKVCache._append_layer (6 calls; incl 1.43 ms; self 1.31 ms); paged._expand_kv_heads (60 calls; incl 1.13 ms; self 1.13 ms); CacheRuntime.insert_prefix (1 calls; incl 0.26 ms; self 0.02 ms) | attention.cached_attention (186 calls; incl 297.24 ms; self 2.60 ms); PagedKVCache.attend (186 calls; incl 294.64 ms; self 231.97 ms); paged._expand_kv_heads (2100 calls; incl 46.31 ms; self 46.31 ms); PagedKVCache._append_layer (186 calls; incl 15.48 ms; self 12.96 ms); PagedBlockManager.refcount (184 calls; incl 1.89 ms; self 1.56 ms) |

#### PyTorch profiler traces (4 output tokens = 3 decode calls)

Host ms is the phase annotation CPU-dispatch interval (boundary synchronization is disabled in trace runs); GPU ms is the sum of CUDA kernel durations correlated through launch API correlation IDs; kernels/launches are counts inside the annotated phase. Trace process totals may include small unassigned setup/validation work. Device alloc/free columns count PyTorch profiler `[memory]` allocator events (positive/negative device-size changes), not raw `cudaMalloc`/`cudaFree` API calls; alloc MiB sums positive event sizes and process peak is the allocator's peak allocated bytes.

| Mode | Scenario | PREFILL host ms | PREFILL GPU ms | PREFILL kernels | PREFILL launches | DECODE host ms | DECODE GPU ms | DECODE kernels | DECODE launches |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| off_off | repeated_prefix_cold | 41.97 | 129.33 | 724 | 724 | 233.45 | 215.78 | 2097 | 2097 |
| off_off | repeated_prefix_suffix | 13.53 | 147.11 | 724 | 724 | 219.72 | 216.06 | 2097 | 2097 |
| off_off | repeated_prefix_full | 13.18 | 147.50 | 724 | 724 | 219.62 | 215.82 | 2097 | 2097 |
| off_off | unrelated_prompt_cold | 20.80 | 90.03 | 740 | 740 | 218.26 | 214.59 | 2097 | 2097 |
| paged_only | repeated_prefix_cold | 60.15 | 144.14 | 1438 | 1438 | 241.66 | 217.69 | 3339 | 3339 |
| paged_only | repeated_prefix_suffix | 58.60 | 164.48 | 1522 | 1522 | 222.77 | 218.16 | 3483 | 3483 |
| paged_only | repeated_prefix_full | 58.93 | 165.06 | 1522 | 1522 | 222.78 | 218.16 | 3483 | 3483 |
| paged_only | unrelated_prompt_cold | 31.55 | 92.04 | 1118 | 1118 | 220.85 | 216.12 | 2763 | 2763 |
| radix_only | repeated_prefix_cold | 39.43 | 129.46 | 724 | 724 | 233.61 | 215.80 | 2097 | 2097 |
| radix_only | repeated_prefix_suffix | 20.78 | 76.18 | 726 | 726 | 219.50 | 215.80 | 2097 | 2097 |
| radix_only | repeated_prefix_full | 0.38 | 0.00 | 0 | 0 | 219.05 | 215.56 | 2097 | 2097 |
| radix_only | unrelated_prompt_cold | 20.76 | 89.89 | 740 | 740 | 218.60 | 214.66 | 2097 | 2097 |
| paged_radix | repeated_prefix_cold | 62.66 | 144.22 | 1438 | 1438 | 243.08 | 217.64 | 3339 | 3339 |
| paged_radix | repeated_prefix_suffix | 30.54 | 77.66 | 1416 | 1416 | 223.22 | 218.45 | 3483 | 3483 |
| paged_radix | repeated_prefix_full | 0.47 | 0.00 | 0 | 0 | 223.02 | 217.98 | 3483 | 3483 |
| paged_radix | unrelated_prompt_cold | 32.99 | 92.39 | 1118 | 1118 | 230.79 | 216.46 | 2763 | 2763 |

| Mode | Scenario | DECODE CUDA runtime CPU ms | DECODE launch API CPU ms | DECODE sync calls | DECODE sync CPU ms | DECODE memcpy calls | DECODE GPU memcpy ms | DECODE memset calls | DECODE GPU memset ms | DECODE PyTorch allocator alloc events | DECODE alloc MiB | DECODE PyTorch allocator free events | Process peak allocated MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| off_off | repeated_prefix_cold | 197.43 | 6.54 | 9 | 175.70 | 12 | 0.06 | 0 | 0.00 | 2418 | 2581.39 | 2417 | 692.27 |
| off_off | repeated_prefix_suffix | 190.75 | 5.95 | 9 | 184.49 | 12 | 0.06 | 0 | 0.00 | 2418 | 2582.91 | 2417 | 692.67 |
| off_off | repeated_prefix_full | 189.81 | 6.15 | 9 | 183.34 | 12 | 0.06 | 0 | 0.00 | 2418 | 2582.91 | 2417 | 692.67 |
| off_off | unrelated_prompt_cold | 187.89 | 6.07 | 9 | 181.45 | 12 | 0.06 | 0 | 0.00 | 2418 | 2573.61 | 2417 | 688.80 |
| paged_only | repeated_prefix_cold | 176.03 | 10.18 | 9 | 146.82 | 30 | 0.09 | 18 | 0.03 | 3948 | 4927.95 | 3947 | 692.45 |
| paged_only | repeated_prefix_suffix | 161.51 | 10.07 | 9 | 150.74 | 30 | 0.09 | 18 | 0.03 | 4128 | 5222.63 | 4127 | 693.27 |
| paged_only | repeated_prefix_full | 161.96 | 10.10 | 9 | 151.20 | 30 | 0.09 | 18 | 0.03 | 4128 | 5222.63 | 4127 | 693.27 |
| paged_only | unrelated_prompt_cold | 172.21 | 8.27 | 9 | 158.24 | 30 | 0.09 | 18 | 0.03 | 3228 | 3746.97 | 3227 | 688.97 |
| radix_only | repeated_prefix_cold | 198.17 | 6.16 | 9 | 176.62 | 12 | 0.06 | 0 | 0.00 | 2418 | 2581.39 | 2405 | 692.27 |
| radix_only | repeated_prefix_suffix | 188.66 | 6.11 | 9 | 165.69 | 12 | 0.06 | 0 | 0.00 | 2418 | 2582.91 | 2405 | 692.62 |
| radix_only | repeated_prefix_full | 189.17 | 6.12 | 9 | 182.74 | 12 | 0.06 | 0 | 0.00 | 2418 | 2582.91 | 2404 | 690.83 |
| radix_only | unrelated_prompt_cold | 187.84 | 6.14 | 9 | 181.33 | 12 | 0.06 | 0 | 0.00 | 2418 | 2573.61 | 2405 | 688.80 |
| paged_radix | repeated_prefix_cold | 177.17 | 10.21 | 9 | 146.67 | 42 | 0.13 | 18 | 0.03 | 3960 | 4928.14 | 3947 | 692.45 |
| paged_radix | repeated_prefix_suffix | 162.82 | 10.00 | 9 | 152.12 | 42 | 0.12 | 18 | 0.03 | 4140 | 5222.82 | 4127 | 689.42 |
| paged_radix | repeated_prefix_full | 161.36 | 10.44 | 9 | 150.19 | 42 | 0.12 | 18 | 0.03 | 4140 | 5222.82 | 4126 | 689.07 |
| paged_radix | unrelated_prompt_cold | 170.53 | 10.66 | 9 | 154.16 | 42 | 0.12 | 18 | 0.03 | 3240 | 3747.16 | 3227 | 688.97 |

**Whole-trace kernel attribution (all phases/unassigned included; top rows by GPU time):**

| Mode | Scenario | Top kernels (GPU ms) | Kernel categories (calls / ms) | Float32-named kernels (calls / ms) |
| --- | --- | --- | --- | --- |
| off_off | repeated_prefix_cold | void cutlass::Kernel2<cutlass_80_wmma_tensorop_f16_s161616gemm_f16_16x (96 calls, 88.10 ms); void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (34 calls, 71.14 ms); sm80_xmma_gemm_f16f16_f16f32_f32_tn_n_tilesize192x128x32_stage3_warpsi (42 calls, 46.21 ms); std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, (48 calls, 44.01 ms); ampere_fp16_s16816gemm_fp16_128x64_ldg8_f2f_stages_32x6_tn (16 calls, 33.68 ms) | gemm_matmul (420 calls, 312.20 ms); elementwise (1506 calls, 23.86 ms); conv (436 calls, 3.94 ms); copy_cat_index (253 calls, 2.46 ms); reduction (184 calls, 1.64 ms); softmax (24 calls, 0.98 ms) | 1552 / 181.90 |
| off_off | repeated_prefix_suffix | void cutlass::Kernel2<cutlass_80_wmma_tensorop_f16_s161616gemm_f16_16x (96 calls, 88.18 ms); void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (34 calls, 71.18 ms); sm80_xmma_gemm_f16f16_f16f32_f32_tn_n_tilesize192x128x32_stage3_warpsi (42 calls, 47.12 ms); void cutlass::Kernel2<cutlass_80_tensorop_f16_s16816gemm_relu_f16_256x (16 calls, 45.16 ms); std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, (48 calls, 43.99 ms) | gemm_matmul (420 calls, 325.16 ms); elementwise (1506 calls, 26.85 ms); conv (436 calls, 5.41 ms); copy_cat_index (253 calls, 2.79 ms); reduction (184 calls, 1.64 ms); softmax (24 calls, 1.30 ms) | 1552 / 185.60 |
| off_off | repeated_prefix_full | void cutlass::Kernel2<cutlass_80_wmma_tensorop_f16_s161616gemm_f16_16x (96 calls, 88.08 ms); void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (34 calls, 71.17 ms); sm80_xmma_gemm_f16f16_f16f32_f32_tn_n_tilesize192x128x32_stage3_warpsi (42 calls, 47.12 ms); void cutlass::Kernel2<cutlass_80_tensorop_f16_s16816gemm_relu_f16_256x (16 calls, 45.45 ms); std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, (48 calls, 43.94 ms) | gemm_matmul (420 calls, 325.29 ms); elementwise (1506 calls, 26.84 ms); conv (436 calls, 5.43 ms); copy_cat_index (253 calls, 2.78 ms); reduction (184 calls, 1.66 ms); softmax (24 calls, 1.30 ms) | 1552 / 185.56 |
| off_off | unrelated_prompt_cold | void cutlass::Kernel2<cutlass_80_wmma_tensorop_f16_s161616gemm_f16_16x (96 calls, 88.00 ms); void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (34 calls, 71.02 ms); std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, (48 calls, 43.94 ms); ampere_fp16_s16816gemm_fp16_64x128_ldg8_f2f_stages_32x6_tn (42 calls, 43.35 ms); void cutlass::Kernel2<cutlass_80_tensorop_f16_s16816gemm_relu_f16_256x (16 calls, 16.73 ms) | gemm_matmul (436 calls, 290.42 ms); elementwise (1506 calls, 9.99 ms); conv (436 calls, 1.45 ms); reduction (184 calls, 1.40 ms); copy_cat_index (253 calls, 1.29 ms); softmax (24 calls, 0.08 ms) | 1526 / 123.56 |
| paged_only | repeated_prefix_cold | void cutlass::Kernel2<cutlass_80_wmma_tensorop_f16_s161616gemm_f16_16x (96 calls, 87.96 ms); void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (34 calls, 71.04 ms); sm80_xmma_gemm_f16f16_f16f32_f32_tn_n_tilesize192x128x32_stage3_warpsi (42 calls, 46.27 ms); std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, (48 calls, 43.99 ms); ampere_fp16_s16816gemm_fp16_128x64_ldg8_f2f_stages_32x6_tn (16 calls, 33.73 ms) | gemm_matmul (804 calls, 314.02 ms); elementwise (2010 calls, 32.98 ms); conv (892 calls, 7.11 ms); copy_cat_index (865 calls, 5.27 ms); reduction (184 calls, 1.60 ms); softmax (24 calls, 0.83 ms) | 2326 / 193.47 |
| paged_only | repeated_prefix_suffix | void cutlass::Kernel2<cutlass_80_wmma_tensorop_f16_s161616gemm_f16_16x (96 calls, 88.08 ms); void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (34 calls, 71.07 ms); sm80_xmma_gemm_f16f16_f16f32_f32_tn_n_tilesize192x128x32_stage3_warpsi (42 calls, 47.12 ms); void cutlass::Kernel2<cutlass_80_tensorop_f16_s16816gemm_relu_f16_256x (16 calls, 44.99 ms); std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, (48 calls, 43.94 ms) | gemm_matmul (852 calls, 327.20 ms); elementwise (2070 calls, 37.53 ms); conv (940 calls, 9.15 ms); copy_cat_index (937 calls, 5.97 ms); reduction (184 calls, 1.65 ms); softmax (24 calls, 1.12 ms) | 2416 / 199.88 |
| paged_only | repeated_prefix_full | void cutlass::Kernel2<cutlass_80_wmma_tensorop_f16_s161616gemm_f16_16x (96 calls, 88.08 ms); void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (34 calls, 71.06 ms); sm80_xmma_gemm_f16f16_f16f32_f32_tn_n_tilesize192x128x32_stage3_warpsi (42 calls, 47.14 ms); void cutlass::Kernel2<cutlass_80_tensorop_f16_s16816gemm_relu_f16_256x (16 calls, 45.60 ms); std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, (48 calls, 43.96 ms) | gemm_matmul (852 calls, 327.94 ms); elementwise (2070 calls, 37.42 ms); conv (940 calls, 9.12 ms); copy_cat_index (937 calls, 5.97 ms); reduction (184 calls, 1.64 ms); softmax (24 calls, 1.10 ms) | 2416 / 199.84 |
| paged_only | unrelated_prompt_cold | void cutlass::Kernel2<cutlass_80_wmma_tensorop_f16_s161616gemm_f16_16x (96 calls, 88.08 ms); void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (34 calls, 71.13 ms); std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, (48 calls, 43.94 ms); ampere_fp16_s16816gemm_fp16_64x128_ldg8_f2f_stages_32x6_tn (42 calls, 43.10 ms); void cutlass::Kernel2<cutlass_80_tensorop_f16_s16816gemm_relu_f16_256x (16 calls, 16.70 ms) | gemm_matmul (628 calls, 290.60 ms); elementwise (1770 calls, 10.96 ms); conv (700 calls, 2.75 ms); copy_cat_index (577 calls, 2.35 ms); reduction (184 calls, 1.40 ms); softmax (24 calls, 0.10 ms) | 1940 / 125.35 |
| radix_only | repeated_prefix_cold | void cutlass::Kernel2<cutlass_80_wmma_tensorop_f16_s161616gemm_f16_16x (96 calls, 88.08 ms); void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (34 calls, 71.14 ms); sm80_xmma_gemm_f16f16_f16f32_f32_tn_n_tilesize192x128x32_stage3_warpsi (42 calls, 46.21 ms); std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, (48 calls, 44.01 ms); ampere_fp16_s16816gemm_fp16_128x64_ldg8_f2f_stages_32x6_tn (16 calls, 33.74 ms) | gemm_matmul (420 calls, 312.33 ms); elementwise (1506 calls, 23.91 ms); conv (436 calls, 3.91 ms); copy_cat_index (253 calls, 2.47 ms); reduction (184 calls, 1.65 ms); softmax (24 calls, 0.96 ms) | 1552 / 181.96 |
| radix_only | repeated_prefix_suffix | void cutlass::Kernel2<cutlass_80_wmma_tensorop_f16_s161616gemm_f16_16x (138 calls, 125.42 ms); void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (34 calls, 71.08 ms); std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, (48 calls, 43.95 ms); ampere_fp16_s16816gemm_fp16_64x64_ldg8_f2f_stages_64x5_tn (16 calls, 15.46 ms); void cutlass::Kernel2<cutlass_80_wmma_tensorop_f16_s161616gemm_f16_16x (66 calls, 14.75 ms) | gemm_matmul (420 calls, 282.00 ms); elementwise (1496 calls, 5.38 ms); copy_cat_index (266 calls, 2.28 ms); conv (436 calls, 1.27 ms); reduction (184 calls, 0.99 ms); softmax (24 calls, 0.09 ms) | 1510 / 120.27 |
| radix_only | repeated_prefix_full | void cutlass::Kernel2<cutlass_80_wmma_tensorop_f16_s161616gemm_f16_16x (96 calls, 87.96 ms); void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (33 calls, 57.93 ms); std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, (48 calls, 43.94 ms); void cutlass::Kernel2<cutlass_80_wmma_tensorop_f16_s161616gemm_f16_16x (66 calls, 14.76 ms); void cutlass::Kernel2<cutlass_80_tensorop_f16_s16816gemm_relu_f16_64x6 (36 calls, 3.94 ms) | gemm_matmul (315 calls, 208.92 ms); elementwise (1113 calls, 3.24 ms); copy_cat_index (187 calls, 1.63 ms); conv (328 calls, 1.02 ms); reduction (139 calls, 0.71 ms); softmax (18 calls, 0.09 ms) | 1162 / 105.37 |
| radix_only | unrelated_prompt_cold | void cutlass::Kernel2<cutlass_80_wmma_tensorop_f16_s161616gemm_f16_16x (96 calls, 87.99 ms); void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (34 calls, 71.08 ms); std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, (48 calls, 43.95 ms); ampere_fp16_s16816gemm_fp16_64x128_ldg8_f2f_stages_32x6_tn (42 calls, 43.25 ms); void cutlass::Kernel2<cutlass_80_tensorop_f16_s16816gemm_relu_f16_256x (16 calls, 16.70 ms) | gemm_matmul (436 calls, 290.34 ms); elementwise (1506 calls, 9.96 ms); conv (436 calls, 1.45 ms); reduction (184 calls, 1.43 ms); copy_cat_index (253 calls, 1.29 ms); softmax (24 calls, 0.08 ms) | 1526 / 123.65 |
| paged_radix | repeated_prefix_cold | void cutlass::Kernel2<cutlass_80_wmma_tensorop_f16_s161616gemm_f16_16x (96 calls, 87.97 ms); void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (34 calls, 71.05 ms); sm80_xmma_gemm_f16f16_f16f32_f32_tn_n_tilesize192x128x32_stage3_warpsi (42 calls, 46.25 ms); std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, (48 calls, 43.98 ms); ampere_fp16_s16816gemm_fp16_128x64_ldg8_f2f_stages_32x6_tn (16 calls, 33.78 ms) | gemm_matmul (804 calls, 314.02 ms); elementwise (2010 calls, 33.00 ms); conv (892 calls, 7.10 ms); copy_cat_index (865 calls, 5.29 ms); reduction (184 calls, 1.61 ms); softmax (24 calls, 0.83 ms) | 2326 / 193.43 |
| paged_radix | repeated_prefix_suffix | void cutlass::Kernel2<cutlass_80_wmma_tensorop_f16_s161616gemm_f16_16x (138 calls, 125.72 ms); void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (34 calls, 71.19 ms); std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, (48 calls, 43.95 ms); ampere_fp16_s16816gemm_fp16_64x64_ldg8_f2f_stages_64x5_tn (16 calls, 15.45 ms); void cutlass::Kernel2<cutlass_80_wmma_tensorop_f16_s161616gemm_f16_16x (66 calls, 14.85 ms) | gemm_matmul (852 calls, 282.95 ms); elementwise (2060 calls, 6.06 ms); copy_cat_index (842 calls, 3.86 ms); conv (940 calls, 2.22 ms); reduction (184 calls, 0.99 ms); softmax (24 calls, 0.07 ms) | 2374 / 121.37 |
| paged_radix | repeated_prefix_full | void cutlass::Kernel2<cutlass_80_wmma_tensorop_f16_s161616gemm_f16_16x (96 calls, 87.95 ms); void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (33 calls, 57.92 ms); std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, (48 calls, 43.97 ms); void cutlass::Kernel2<cutlass_80_wmma_tensorop_f16_s161616gemm_f16_16x (66 calls, 14.81 ms); void cutlass::Kernel2<cutlass_80_tensorop_f16_s16816gemm_relu_f16_64x6 (36 calls, 3.95 ms) | gemm_matmul (639 calls, 209.31 ms); elementwise (1455 calls, 3.69 ms); copy_cat_index (529 calls, 2.75 ms); conv (706 calls, 1.51 ms); reduction (139 calls, 0.71 ms); softmax (18 calls, 0.04 ms) | 1846 / 106.12 |
| paged_radix | unrelated_prompt_cold | void cutlass::Kernel2<cutlass_80_wmma_tensorop_f16_s161616gemm_f16_16x (96 calls, 88.11 ms); void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (34 calls, 71.21 ms); std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, (48 calls, 43.95 ms); ampere_fp16_s16816gemm_fp16_64x128_ldg8_f2f_stages_32x6_tn (42 calls, 43.22 ms); void cutlass::Kernel2<cutlass_80_tensorop_f16_s16816gemm_relu_f16_256x (16 calls, 16.81 ms) | gemm_matmul (628 calls, 291.04 ms); elementwise (1770 calls, 11.08 ms); conv (700 calls, 2.81 ms); copy_cat_index (577 calls, 2.37 ms); reduction (184 calls, 1.46 ms); softmax (24 calls, 0.09 ms) | 1940 / 125.62 |

**Method-level CPU self time vs correlated GPU kernel time (whole trace):**

GPU attribution assigns each CUDA kernel to the innermost containing instrumented-method launch annotation; nested methods own their direct launches (for example, kernels launched inside `attention.dense_causal_attention` are not double-counted on an outer `attention.cached_attention`), and `(none)` holds model kernels launched outside instrumented cache methods.

| Mode | Scenario | Methods (CPU self / GPU kernels / GPU ms) |
| --- | --- | --- |
| off_off | repeated_prefix_cold | (model kernels outside instrumented methods) (CPU self — ms, GPU 339.64 ms/2596 kernels); attention.dense_causal_attention (CPU self 18.01 ms, GPU 4.10 ms/144 kernels); attention._repeat_kv (CPU self 1.54 ms, GPU 0.78 ms/48 kernels); ContiguousKVCache.update (CPU self 0.82 ms, GPU 0.61 ms/36 kernels); ContiguousKVCache.release (CPU self 0.03 ms, GPU — ms/0 kernels); attention.cached_attention (CPU self 0.68 ms, GPU — ms/0 kernels); state.release_state (CPU self 0.01 ms, GPU — ms/0 kernels) |
| off_off | unrelated_prompt_cold | (model kernels outside instrumented methods) (CPU self — ms, GPU 303.26 ms/2612 kernels); attention.dense_causal_attention (CPU self 4.96 ms, GPU 0.78 ms/144 kernels); ContiguousKVCache.update (CPU self 0.70 ms, GPU 0.37 ms/36 kernels); attention._repeat_kv (CPU self 1.53 ms, GPU 0.24 ms/48 kernels); ContiguousKVCache.release (CPU self 0.02 ms, GPU — ms/0 kernels); attention.cached_attention (CPU self 0.64 ms, GPU — ms/0 kernels); state.release_state (CPU self 0.01 ms, GPU — ms/0 kernels) |
| paged_only | repeated_prefix_cold | (model kernels outside instrumented methods) (CPU self — ms, GPU 339.45 ms/2596 kernels); PagedKVCache.attend (CPU self 58.42 ms, GPU 19.27 ms/1608 kernels); paged._expand_kv_heads (CPU self 11.14 ms, GPU 2.53 ms/432 kernels); PagedKVCache._append_layer (CPU self 3.72 ms, GPU 0.60 ms/144 kernels); PagedBlockManager.allocate (CPU self 0.10 ms, GPU — ms/0 kernels); PagedBlockManager.get (CPU self 2.00 ms, GPU — ms/0 kernels); PagedBlockManager.record_append (CPU self 0.13 ms, GPU — ms/0 kernels); PagedBlockManager.refcount (CPU self 0.50 ms, GPU — ms/0 kernels) |
| paged_only | unrelated_prompt_cold | (model kernels outside instrumented methods) (CPU self — ms, GPU 303.08 ms/2612 kernels); PagedKVCache.attend (CPU self 30.86 ms, GPU 3.62 ms/936 kernels); paged._expand_kv_heads (CPU self 6.25 ms, GPU 1.14 ms/240 kernels); PagedKVCache._append_layer (CPU self 2.70 ms, GPU 0.34 ms/96 kernels); PagedBlockManager.allocate (CPU self 0.04 ms, GPU — ms/0 kernels); PagedBlockManager.get (CPU self 1.23 ms, GPU — ms/0 kernels); PagedBlockManager.record_append (CPU self 0.15 ms, GPU — ms/0 kernels); PagedBlockManager.refcount (CPU self 0.37 ms, GPU — ms/0 kernels) |
| radix_only | repeated_prefix_cold | (model kernels outside instrumented methods) (CPU self — ms, GPU 339.81 ms/2596 kernels); attention.dense_causal_attention (CPU self 17.63 ms, GPU 4.08 ms/144 kernels); attention._repeat_kv (CPU self 1.49 ms, GPU 0.78 ms/48 kernels); ContiguousKVCache.update (CPU self 0.78 ms, GPU 0.62 ms/36 kernels); CacheRuntime.insert_prefix (CPU self 0.03 ms, GPU — ms/0 kernels); CacheRuntime.lookup_prefix (CPU self 0.02 ms, GPU — ms/0 kernels); ContiguousKVCache.release (CPU self 0.03 ms, GPU — ms/0 kernels); ContiguousKVCache.snapshot (CPU self 0.02 ms, GPU — ms/0 kernels) |
| radix_only | repeated_prefix_suffix | (model kernels outside instrumented methods) (CPU self — ms, GPU 289.35 ms/2586 kernels); attention.dense_causal_attention (CPU self 11.68 ms, GPU 1.06 ms/144 kernels); ContiguousKVCache.update (CPU self 0.84 ms, GPU 0.87 ms/48 kernels); attention._repeat_kv (CPU self 18.19 ms, GPU 0.73 ms/48 kernels); CacheRuntime.insert_prefix (CPU self 0.03 ms, GPU — ms/0 kernels); CacheRuntime.lookup_prefix (CPU self 0.02 ms, GPU — ms/0 kernels); CacheRuntime.release_match (CPU self 0.01 ms, GPU — ms/0 kernels); ContiguousCacheSnapshot.restore (CPU self 0.01 ms, GPU — ms/0 kernels) |
| radix_only | repeated_prefix_full | (model kernels outside instrumented methods) (CPU self — ms, GPU 213.80 ms/1938 kernels); ContiguousKVCache.update (CPU self 0.62 ms, GPU 0.67 ms/36 kernels); attention.dense_causal_attention (CPU self 3.06 ms, GPU 0.62 ms/90 kernels); attention._repeat_kv (CPU self 1.11 ms, GPU 0.50 ms/36 kernels); CacheRuntime.lookup_prefix (CPU self 0.01 ms, GPU — ms/0 kernels); CacheRuntime.release_match (CPU self 0.01 ms, GPU — ms/0 kernels); ContiguousCacheSnapshot.restore (CPU self 0.01 ms, GPU — ms/0 kernels); ContiguousKVCache.release (CPU self 0.03 ms, GPU — ms/0 kernels) |
| radix_only | unrelated_prompt_cold | (model kernels outside instrumented methods) (CPU self — ms, GPU 303.19 ms/2612 kernels); attention.dense_causal_attention (CPU self 4.89 ms, GPU 0.78 ms/144 kernels); ContiguousKVCache.update (CPU self 0.69 ms, GPU 0.36 ms/36 kernels); attention._repeat_kv (CPU self 1.47 ms, GPU 0.24 ms/48 kernels); CacheRuntime.insert_prefix (CPU self 0.02 ms, GPU — ms/0 kernels); CacheRuntime.lookup_prefix (CPU self 0.02 ms, GPU — ms/0 kernels); ContiguousKVCache.release (CPU self 0.02 ms, GPU — ms/0 kernels); ContiguousKVCache.snapshot (CPU self 0.02 ms, GPU — ms/0 kernels) |
| paged_radix | repeated_prefix_cold | (model kernels outside instrumented methods) (CPU self — ms, GPU 339.51 ms/2596 kernels); PagedKVCache.attend (CPU self 61.43 ms, GPU 19.24 ms/1608 kernels); paged._expand_kv_heads (CPU self 11.11 ms, GPU 2.54 ms/432 kernels); PagedKVCache._append_layer (CPU self 3.70 ms, GPU 0.61 ms/144 kernels); CacheRuntime.insert_prefix (CPU self 0.03 ms, GPU — ms/0 kernels); CacheRuntime.lookup_prefix (CPU self 0.02 ms, GPU — ms/0 kernels); PagedBlockManager.allocate (CPU self 0.08 ms, GPU — ms/0 kernels); PagedBlockManager.get (CPU self 2.03 ms, GPU — ms/0 kernels) |
| paged_radix | repeated_prefix_suffix | (model kernels outside instrumented methods) (CPU self — ms, GPU 289.95 ms/2586 kernels); PagedKVCache.attend (CPU self 42.28 ms, GPU 3.21 ms/1776 kernels); paged._expand_kv_heads (CPU self 11.50 ms, GPU 2.84 ms/480 kernels); PagedKVCache._append_layer (CPU self 1.77 ms, GPU 0.14 ms/60 kernels); CacheRuntime.insert_prefix (CPU self 0.02 ms, GPU — ms/0 kernels); CacheRuntime.lookup_prefix (CPU self 0.01 ms, GPU — ms/0 kernels); CacheRuntime.release_match (CPU self 0.01 ms, GPU — ms/0 kernels); PagedBlockManager.allocate (CPU self 0.02 ms, GPU — ms/0 kernels) |
| paged_radix | repeated_prefix_full | (model kernels outside instrumented methods) (CPU self — ms, GPU 213.93 ms/1938 kernels); paged._expand_kv_heads (CPU self 8.76 ms, GPU 2.15 ms/360 kernels); PagedKVCache.attend (CPU self 28.37 ms, GPU 1.84 ms/1152 kernels); PagedKVCache._append_layer (CPU self 1.10 ms, GPU 0.09 ms/36 kernels); CacheRuntime.lookup_prefix (CPU self 0.01 ms, GPU — ms/0 kernels); CacheRuntime.release_match (CPU self 0.01 ms, GPU — ms/0 kernels); PagedBlockManager.allocate (CPU self 0.01 ms, GPU — ms/0 kernels); PagedBlockManager.get (CPU self 1.24 ms, GPU — ms/0 kernels) |
| paged_radix | unrelated_prompt_cold | (model kernels outside instrumented methods) (CPU self — ms, GPU 303.73 ms/2612 kernels); PagedKVCache.attend (CPU self 31.11 ms, GPU 3.67 ms/936 kernels); paged._expand_kv_heads (CPU self 6.72 ms, GPU 1.14 ms/240 kernels); PagedKVCache._append_layer (CPU self 2.97 ms, GPU 0.34 ms/96 kernels); CacheRuntime.insert_prefix (CPU self 0.03 ms, GPU — ms/0 kernels); CacheRuntime.lookup_prefix (CPU self 0.01 ms, GPU — ms/0 kernels); PagedBlockManager.allocate (CPU self 0.05 ms, GPU — ms/0 kernels); PagedBlockManager.get (CPU self 1.33 ms, GPU — ms/0 kernels) |

**Top PyTorch CPU operators in `repeated_prefix_cold` (whole trace):**

| Mode | Top CPU operators |
| --- | --- |
| off_off | aten::to (704 calls, 286.48 ms); aten::_to_copy (409 calls, 286.18 ms); aten::copy_ (523 calls, 284.07 ms); aten::matmul (420 calls, 48.26 ms); aten::linear (372 calls, 34.30 ms); aten::mm (372 calls, 31.76 ms); aten::bmm (48 calls, 14.81 ms); aten::conv1d (40 calls, 8.89 ms) |
| paged_only | aten::copy_ (1555 calls, 260.25 ms); aten::to (1160 calls, 259.50 ms); aten::_to_copy (865 calls, 259.04 ms); aten::matmul (804 calls, 66.52 ms); aten::linear (372 calls, 35.97 ms); aten::mm (372 calls, 33.28 ms); aten::bmm (432 calls, 28.54 ms); aten::conv1d (40 calls, 7.68 ms) |

#### Nsight Systems captures (4 output tokens = 3 decode calls)

Target-scenario NVTX ranges: `host range` is the CPU NVTX annotation interval (synchronization happens after range pop in the harness, so GPU execution can extend beyond host range); `projected GPU` and `GPU ops` come from `nvtx_gpu_proj_sum` / `nvtx_kern_sum` and represent GPU kernel time attributed to each range. Whole-process API/kernel tables cover warmup, seeds, and target runs in that nsys cell.

| Mode | Scenario | PREFILL host range ms | PREFILL projected GPU ms | PREFILL GPU ops | DECODE host range ms | DECODE projected GPU ms | DECODE GPU ops |
| --- | --- | --- | --- | --- | --- | --- | --- |
| off_off | repeated_prefix_cold | 52.27 | 150.94 | 730 | 247.22 | 247.12 | 2109 |
| off_off | repeated_prefix_suffix | 14.22 | 148.03 | 746 | 219.22 | 219.15 | 2109 |
| off_off | repeated_prefix_full | 16.62 | 148.73 | 746 | 220.49 | 220.39 | 2109 |
| off_off | unrelated_prompt_cold | 30.70 | 101.33 | 746 | 222.25 | 222.17 | 2109 |
| paged_only | repeated_prefix_cold | 62.50 | 165.74 | 1504 | 245.84 | 245.76 | 3387 |
| paged_only | repeated_prefix_suffix | 58.65 | 166.54 | 1610 | 222.78 | 222.72 | 3531 |
| paged_only | repeated_prefix_full | 58.06 | 165.95 | 1610 | 222.34 | 222.28 | 3531 |
| paged_only | unrelated_prompt_cold | 26.28 | 98.77 | 1160 | 221.11 | 221.05 | 2811 |
| radix_only | repeated_prefix_cold | 40.98 | 144.95 | 741 | 237.73 | 237.66 | 2109 |
| radix_only | repeated_prefix_suffix | 19.37 | 78.86 | 769 | 219.20 | 219.14 | 2109 |
| radix_only | repeated_prefix_full | 0.26 | 0.11 | 10 | 219.10 | 219.04 | 2109 |
| radix_only | unrelated_prompt_cold | 20.53 | 96.46 | 757 | 218.36 | 218.30 | 2109 |
| paged_radix | repeated_prefix_cold | 60.16 | 163.08 | 1515 | 247.16 | 247.09 | 3399 |
| paged_radix | repeated_prefix_suffix | 23.47 | 79.57 | 1537 | 222.64 | 222.59 | 3543 |
| paged_radix | repeated_prefix_full | 0.22 | 0.09 | 10 | 222.41 | 222.37 | 3543 |
| paged_radix | unrelated_prompt_cold | 26.49 | 98.96 | 1171 | 221.18 | 221.11 | 2823 |

| Mode | Nsys report | Launch API calls | Launch API CPU ms | Sync calls | Sync CPU ms | Memcpy calls | Memset calls | Kernel instances | Kernel GPU ms | Float32-named calls / ms | Top CUDA APIs | Kernel categories | Top kernels |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| off_off | nsys/lfm25/off_off/report.nsys-rep | 12766 | 67.23 | 91 | 1354.40 | 114 | 48 | 12766 | 1650.81 | 6948 / 833.79 | cudaDeviceSynchronize (31 calls, 687.55 ms); cudaStreamSynchronize (60 calls, 666.85 ms); cudaLaunchKernel (11492 calls, 56.55 ms) | gemm_matmul (1906 calls, 1469.92 ms); elementwise (6810 calls, 131.88 ms); conv (1962 calls, 23.54 ms); copy_cat_index (1146 calls, 11.50 ms); reduction (828 calls, 7.87 ms) | void cutlass::Kernel2<cutlass_80_wmma_tensorop_f16_s161616ge (384 calls, 352.15 ms); void gemv2T_kernel_val<int, int, __half, __half, __half, flo (138 calls, 310.92 ms); sm80_xmma_gemm_f16f16_f16f32_f32_tn_n_tilesize192x128x32_sta (210 calls, 234.38 ms) |
| paged_only | nsys/lfm25/paged_only/report.nsys-rep | 21646 | 184.06 | 91 | 1282.27 | 504 | 156 | 21646 | 1742.69 | 10206 / 900.05 | cudaStreamSynchronize (60 calls, 677.77 ms); cudaDeviceSynchronize (31 calls, 604.50 ms); cudaLaunchKernel (20126 calls, 175.02 ms) | gemm_matmul (3550 calls, 1480.22 ms); elementwise (9126 calls, 182.51 ms); conv (3930 calls, 41.48 ms); copy_cat_index (4098 calls, 25.33 ms); reduction (828 calls, 7.89 ms) | void cutlass::Kernel2<cutlass_80_wmma_tensorop_f16_s161616ge (384 calls, 352.25 ms); void gemv2T_kernel_val<int, int, __half, __half, __half, flo (138 calls, 310.69 ms); sm80_xmma_gemm_f16f16_f16f32_f32_tn_n_tilesize192x128x32_sta (210 calls, 233.78 ms) |
| radix_only | nsys/lfm25/radix_only/report.nsys-rep | 12044 | 40.87 | 91 | 1230.56 | 183 | 32 | 12044 | 1432.90 | 6516 / 687.75 | cudaStreamSynchronize (60 calls, 735.00 ms); cudaDeviceSynchronize (31 calls, 495.57 ms); cudaLaunchKernel (10844 calls, 34.28 ms) | gemm_matmul (1801 calls, 1311.48 ms); elementwise (6407 calls, 86.65 ms); conv (1854 calls, 14.86 ms); copy_cat_index (1093 calls, 9.93 ms); reduction (783 calls, 6.44 ms) | void cutlass::Kernel2<cutlass_80_wmma_tensorop_f16_s161616ge (426 calls, 389.92 ms); void gemv2T_kernel_val<int, int, __half, __half, __half, flo (137 calls, 297.52 ms); std::enable_if<!T7, void>::type internal::gemvx::kernel<int, (192 calls, 175.85 ms) |
| paged_radix | nsys/lfm25/paged_radix/report.nsys-rep | 20018 | 120.52 | 91 | 1112.53 | 573 | 134 | 20018 | 1491.26 | 9594 / 727.57 | cudaStreamSynchronize (60 calls, 674.57 ms); cudaDeviceSynchronize (31 calls, 437.96 ms); cudaLaunchKernel (18620 calls, 111.90 ms) | gemm_matmul (3337 calls, 1318.09 ms); elementwise (8501 calls, 116.81 ms); conv (3696 calls, 26.82 ms); copy_cat_index (3595 calls, 20.11 ms); reduction (783 calls, 6.38 ms) | void cutlass::Kernel2<cutlass_80_wmma_tensorop_f16_s161616ge (426 calls, 389.84 ms); void gemv2T_kernel_val<int, int, __half, __half, __half, flo (137 calls, 297.44 ms); std::enable_if<!T7, void>::type internal::gemvx::kernel<int, (192 calls, 175.82 ms) |

#### GPU telemetry by mode (timing-phase worker where available)

| Mode | P-states | Throttle reasons | SM clock MHz mean (min–max) | Mem clock MHz mean (min–max) | Power W mean | Temp °C mean | GPU util % mean | Samples |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| off_off | {'P5': 77, 'P8': 4} | {'SW_POWER_CAP': 81, 'SW_THERMAL_SLOWDOWN': 34, 'UNKNOWN_0x400': 69} | 1657 (210–1747) | 760 (375–780) | 17.40 | 58.8 | 92.0 | 81 |
| paged_only | {'P5': 82} | {'SW_POWER_CAP': 82, 'UNKNOWN_0x400': 80, 'SW_THERMAL_SLOWDOWN': 24} | 1747 (1747–1747) | 780 (780–780) | 17.98 | 58.9 | 92.6 | 82 |
| radix_only | {'P5': 76} | {'SW_POWER_CAP': 76, 'UNKNOWN_0x400': 74} | 1747 (1747–1747) | 780 (780–780) | 17.98 | 58.9 | 95.5 | 76 |
| paged_radix | {'P5': 82} | {'SW_POWER_CAP': 82, 'UNKNOWN_0x400': 80} | 1747 (1747–1747) | 780 (780–780) | 17.78 | 58.8 | 93.6 | 82 |

#### Top three bottlenecks (ranked by measured evidence)

Ranking method: Candidates ranked by measured CPU/GPU attributable milliseconds for a full 32-token request where available; allocation churn is reported as event counts/bytes context only (not scored), and GPU memcpy/memset time is scaled from trace decode steps to timing decode steps.

| Rank | Bottleneck | Score ms | Score basis |
| --- | --- | --- | --- |
| 1 | PagedKVCache.attend per-block Python/operator dispatch loop | 423.70 | mean PagedKVCache.attend inclusive CPU time per target request across scenarios (instrumented 32-output-token runs; self excludes only nested instrumented ranges); trace launch/annotation deltas are corroborating evidence |
| 2 | Per-block attention GPU kernels, casts and FP32 accumulation | 52.33 | trace GPU-kernel delta (paged_only - off_off) for cold scenarios, decode delta scaled from trace output-token count to timing output-token count plus unscaled prefill delta |
| 3 | Paged KV append/_append_layer block-slice writes and block-table management | 12.52 | mean PagedKVCache._append_layer inclusive CPU time per target request across scenarios (instrumented run) |

**#1 — PagedKVCache.attend per-block Python/operator dispatch loop** (score: 423.70 ms)

- PagedKVCache.attend consumes 423.70 ms mean CPU time per target request across the four scenarios (self 362.52 ms; 192 calls mean).
- paged._expand_kv_heads adds 47.76 ms mean CPU self time; it is called inside every per-block attend iteration.
- In repeated_prefix_cold trace, decode launches 3339 CUDA launch events vs 2097 for contiguous (delta 1242).

<details><summary>Candidate evidence JSON</summary>

```json
{
  "attend_calls_in_decode": 186,
  "attend_calls_per_decode_step": 6.0,
  "attend_mean_calls": 192,
  "attend_mean_inclusive_ms": 423.702,
  "attend_mean_self_ms": 362.52,
  "attend_per_scenario": {
    "repeated_prefix_cold": {
      "calls": 192,
      "dense_attention_calls": 0,
      "dense_attention_ms": 0.0,
      "expand_calls": 3888,
      "expand_self_ms": 38.938,
      "inclusive_ms": 749.216,
      "self_ms": 698.538
    },
    "repeated_prefix_full": {
      "calls": 192,
      "dense_attention_calls": 0,
      "dense_attention_ms": 0.0,
      "expand_calls": 4224,
      "expand_self_ms": 61.376,
      "inclusive_ms": 357.686,
      "self_ms": 282.28
    },
    "repeated_prefix_suffix": {
      "calls": 192,
      "dense_attention_calls": 0,
      "dense_attention_ms": 0.0,
      "expand_calls": 4224,
      "expand_self_ms": 43.269,
      "inclusive_ms": 285.13,
      "self_ms": 231.673
    },
    "unrelated_prompt_cold": {
      "calls": 192,
      "dense_attention_calls": 0,
      "dense_attention_ms": 0.0,
      "expand_calls": 2160,
      "expand_self_ms": 47.443,
      "inclusive_ms": 302.775,
      "self_ms": 237.59
    }
  },
  "attend_repeated_prefix_cold_method": {
    "calls": 192,
    "inclusive_ms": 749.216,
    "self_ms": 698.538
  },
  "cold_trace_cpu_and_launch_deltas": {
    "repeated_prefix_cold": {
      "decode_host_annotation_delta_ms": 8.205,
      "decode_host_annotation_ms_contiguous": 233.454,
      "decode_host_annotation_ms_paged": 241.659,
      "decode_launch_event_delta": 1242,
      "decode_launch_events_contiguous": 2097,
      "decode_launch_events_paged": 3339,
      "decode_runtime_cpu_ms_contiguous": 197.428,
      "decode_runtime_cpu_ms_paged": 176.035,
      "prefill_launch_events_contiguous": 724,
      "prefill_launch_events_paged": 1438
    },
    "unrelated_prompt_cold": {
      "decode_host_annotation_delta_ms": 2.59,
      "decode_host_annotation_ms_contiguous": 218.263,
      "decode_host_annotation_ms_paged": 220.853,
      "decode_launch_event_delta": 666,
      "decode_launch_events_contiguous": 2097,
      "decode_launch_events_paged": 2763,
      "decode_runtime_cpu_ms_contiguous": 187.891,
      "decode_runtime_cpu_ms_paged": 172.211,
      "prefill_launch_events_contiguous": 740,
      "prefill_launch_events_paged": 1118
    }
  },
  "decode_steps": 31.0,
  "expand_kv_heads_mean_self_ms": 47.756
}
```
</details>

**#2 — Per-block attention GPU kernels, casts and FP32 accumulation** (score: 52.33 ms)

- Repeated-prefix-cold trace decode GPU kernel time is 217.689 ms for paged_only vs 215.776 ms for off_off over 3 decode steps (3339 vs 2097 kernels).
- Scaled full-request GPU-kernel delta across cold scenarios totals 52.33 ms (heuristic projection). Prefill delta is 144.14 - 129.332 ms for repeated_prefix_cold.
- Trace method GPU attribution (innermost annotated method; `(model kernels outside instrumented methods)` covers model ops outside instrumented cache methods) for paged_only decode highlights [{'label': '(model kernels outside instrumented methods)', 'gpu_kernels': 2596, 'gpu_kernel_ms': 339.454, 'cpu_calls': 0, 'cpu_self_ms': None}, {'label': 'PagedKVCache.attend', 'gpu_kernels': 1608, 'gpu_kernel_ms': 19.272, 'cpu_calls': 24, 'cpu_self_ms': 58.421}, {'label': 'paged._expand_kv_heads', 'gpu_kernels': 432, 'gpu_kernel_ms': 2.528, 'cpu_calls': 432, 'cpu_self_ms': 11.137}].

<details><summary>Candidate evidence JSON</summary>

```json
{
  "cold_trace_kernel_deltas": {
    "repeated_prefix_cold": {
      "decode_kernel_count_contiguous": 2097,
      "decode_kernel_count_paged": 3339,
      "decode_kernel_gpu_delta_ms": 1.913,
      "decode_kernel_gpu_ms_contiguous": 215.776,
      "decode_kernel_gpu_ms_paged": 217.689,
      "prefill_kernel_gpu_delta_ms": 14.808,
      "prefill_kernel_gpu_ms_contiguous": 129.332,
      "prefill_kernel_gpu_ms_paged": 144.14,
      "scaled_full_request_delta_ms": 34.576,
      "timing_decode_steps": 31.0,
      "trace_decode_steps": 3.0
    },
    "unrelated_prompt_cold": {
      "decode_kernel_count_contiguous": 2097,
      "decode_kernel_count_paged": 2763,
      "decode_kernel_gpu_delta_ms": 1.523,
      "decode_kernel_gpu_ms_contiguous": 214.595,
      "decode_kernel_gpu_ms_paged": 216.118,
      "prefill_kernel_gpu_delta_ms": 2.018,
      "prefill_kernel_gpu_ms_contiguous": 90.026,
      "prefill_kernel_gpu_ms_paged": 92.044,
      "scaled_full_request_delta_ms": 17.756,
      "timing_decode_steps": 31.0,
      "trace_decode_steps": 3.0
    }
  },
  "nsys_decode_kernel_gpu_comparison": {
    "repeated_prefix_cold": {
      "decode_nvtx_kernel_gpu_ms_contiguous": 215.746,
      "decode_nvtx_kernel_gpu_ms_paged": 217.771,
      "decode_nvtx_kernel_instances_contiguous": 2097,
      "decode_nvtx_kernel_instances_paged": 3339
    },
    "unrelated_prompt_cold": {
      "decode_nvtx_kernel_gpu_ms_contiguous": 214.512,
      "decode_nvtx_kernel_gpu_ms_paged": 215.84,
      "decode_nvtx_kernel_instances_contiguous": 2097,
      "decode_nvtx_kernel_instances_paged": 2763
    }
  },
  "paged_only_repeated_prefix_cold_decode_method_gpu": [
    {
      "cpu_calls": 0,
      "cpu_self_ms": null,
      "gpu_kernel_ms": 339.454,
      "gpu_kernels": 2596,
      "label": "(model kernels outside instrumented methods)"
    },
    {
      "cpu_calls": 24,
      "cpu_self_ms": 58.421,
      "gpu_kernel_ms": 19.272,
      "gpu_kernels": 1608,
      "label": "PagedKVCache.attend"
    },
    {
      "cpu_calls": 432,
      "cpu_self_ms": 11.137,
      "gpu_kernel_ms": 2.528,
      "gpu_kernels": 432,
      "label": "paged._expand_kv_heads"
    },
    {
      "cpu_calls": 24,
      "cpu_self_ms": 3.724,
      "gpu_kernel_ms": 0.605,
      "gpu_kernels": 144,
      "label": "PagedKVCache._append_layer"
    }
  ],
  "paged_only_repeated_prefix_cold_whole_trace_float32_named": {
    "calls": 2326,
    "gpu_ms": 193.475
  },
  "paged_only_repeated_prefix_cold_whole_trace_kernel_categories": [
    {
      "avg_ms": 0.3906,
      "calls": 804,
      "max_ms": 13.09,
      "name": "gemm_matmul",
      "total_ms": 314.022
    },
    {
      "avg_ms": 0.0164,
      "calls": 2010,
      "max_ms": 0.364,
      "name": "elementwise",
      "total_ms": 32.98
    },
    {
      "avg_ms": 0.008,
      "calls": 892,
      "max_ms": 0.185,
      "name": "conv",
      "total_ms": 7.106
    },
    {
      "avg_ms": 0.0061,
      "calls": 865,
      "max_ms": 0.148,
      "name": "copy_cat_index",
      "total_ms": 5.272
    },
    {
      "avg_ms": 0.0087,
      "calls": 184,
      "max_ms": 0.028,
      "name": "reduction",
      "total_ms": 1.6
    },
    {
      "avg_ms": 0.0346,
      "calls": 24,
      "max_ms": 0.14,
      "name": "softmax",
      "total_ms": 0.831
    },
    {
      "avg_ms": 0.0475,
      "calls": 1,
      "max_ms": 0.047,
      "name": "other",
      "total_ms": 0.047
    }
  ],
  "paged_only_repeated_prefix_cold_whole_trace_top_kernels": [
    {
      "avg_ms": 0.9163,
      "calls": 96,
      "max_ms": 0.928,
      "name": "void cutlass::Kernel2<cutlass_80_wmma_tensorop_f16_s161616gemm_f16_16x16_128x2_tn_align8>(cutlass_80_wmma_tensorop_f16_s161616gemm_f16_16x16_128x2_tn_align8::Params)",
      "total_ms": 87.96
    },
    {
      "avg_ms": 2.0895,
      "calls": 34,
      "max_ms": 13.09,
      "name": "void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 16, 4, 4, false, false, cublasGemvParamsEx<int, cublasGemvTensorStridedBatched<__half const>, cublasGemvTensorStridedBatched<__half const>, cublasGemvTensorStridedBatched<__half>, float> >(cublasGemvParamsEx<int, cublasGemvTensorStridedBatched<__half const>, cublasGemvTensorStridedBatched<__half const>, cublasGemvTensorStridedBatched<__half>, float>, float, float)",
      "total_ms": 71.042
    },
    {
      "avg_ms": 1.1018,
      "calls": 42,
      "max_ms": 1.218,
      "name": "sm80_xmma_gemm_f16f16_f16f32_f32_tn_n_tilesize192x128x32_stage3_warpsize4x2x1_tensor16x8x16_execute_kernel__5x_cublas",
      "total_ms": 46.275
    },
    {
      "avg_ms": 0.9164,
      "calls": 48,
      "max_ms": 0.966,
      "name": "std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, __half, __half, __half, float, false, true, true, false, 7, false, cublasGemvParamsEx<int, cublasGemvTensorStridedBatched<__half const>, cublasGemvTensorStridedBatched<__half const>, cublasGemvTensorStridedBatched<__half>, float> >(cublasGemvParamsEx<int, cublasGemvTensorStridedBatched<__half const>, cublasGemvTensorStridedBatched<__half const>, cublasGemvTensorStridedBatched<__half>, float>)",
      "total_ms": 43.986
    },
    {
      "avg_ms": 2.1079,
      "calls": 16,
      "max_ms": 2.195,
      "name": "ampere_fp16_s16816gemm_fp16_128x64_ldg8_f2f_stages_32x6_tn",
      "total_ms": 33.727
    },
    {
      "avg_ms": 0.2241,
      "calls": 66,
      "max_ms": 0.262,
      "name": "void cutlass::Kernel2<cutlass_80_wmma_tensorop_f16_s161616gemm_f16_16x16_128x1_tn_align8>(cutlass_80_wmma_tensorop_f16_s161616gemm_f16_16x16_128x1_tn_align8::Params)",
      "total_ms": 14.788
    },
    {
      "avg_ms": 0.042,
      "calls": 216,
      "max_ms": 0.176,
      "name": "void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<float>, std::array<char*, 3ul>, false>(int, at::native::CUDAFunctor_add<float>, std::array<char*, 3ul>)",
      "total_ms": 9.082
    },
    {
      "avg_ms": 0.2924,
      "calls": 22,
      "max_ms": 0.303,
      "name": "ampere_fp16_s1688gemm_fp16_256x64_ldg8_f2f_stages_32x1_tn",
      "total_ms": 6.432
    }
  ]
}
```
</details>

**#3 — Paged KV append/_append_layer block-slice writes and block-table management** (score: 12.52 ms)

- PagedKVCache._append_layer consumes 12.52 ms mean CPU time per request (self 10.73 ms), including block allocation/COW checks and slice writes.
- In repeated_prefix_cold it is called 192 times and takes 11.04 ms.

<details><summary>Candidate evidence JSON</summary>

```json
{
  "append_mean_inclusive_ms": 12.515,
  "append_mean_self_ms": 10.735,
  "append_per_scenario": {
    "repeated_prefix_cold": {
      "calls": 192,
      "inclusive_ms": 11.044,
      "self_ms": 9.763
    },
    "repeated_prefix_full": {
      "calls": 192,
      "inclusive_ms": 12.757,
      "self_ms": 10.898
    },
    "repeated_prefix_suffix": {
      "calls": 192,
      "inclusive_ms": 9.356,
      "self_ms": 8.006
    },
    "unrelated_prompt_cold": {
      "calls": 192,
      "inclusive_ms": 16.903,
      "self_ms": 14.271
    }
  },
  "trace_method_attribution_repeated_prefix_cold": {
    "PagedBlockManager.allocate": {
      "by_phase": {},
      "cpu_calls": 9,
      "cpu_inclusive_ms": 0.095,
      "cpu_max_ms": 0.047,
      "cpu_self_ms": 0.095,
      "gpu_annotation_count": 0,
      "gpu_annotation_sum_ms": null,
      "gpu_kernel_ms": null,
      "gpu_kernels": 0
    },
    "PagedBlockManager.get": {
      "by_phase": {},
      "cpu_calls": 351,
      "cpu_inclusive_ms": 2.002,
      "cpu_max_ms": 0.017,
      "cpu_self_ms": 2.002,
      "gpu_annotation_count": 0,
      "gpu_annotation_sum_ms": null,
      "gpu_kernel_ms": null,
      "gpu_kernels": 0
    },
    "PagedBlockManager.record_append": {
      "by_phase": {},
      "cpu_calls": 24,
      "cpu_inclusive_ms": 0.126,
      "cpu_max_ms": 0.007,
      "cpu_self_ms": 0.126,
      "gpu_annotation_count": 0,
      "gpu_annotation_sum_ms": null,
      "gpu_kernel_ms": null,
      "gpu_kernels": 0
    },
    "PagedBlockManager.refcount": {
      "by_phase": {},
      "cpu_calls": 63,
      "cpu_inclusive_ms": 0.918,
      "cpu_max_ms": 0.031,
      "cpu_self_ms": 0.503,
      "gpu_annotation_count": 0,
      "gpu_annotation_sum_ms": null,
      "gpu_kernel_ms": null,
      "gpu_kernels": 0
    },
    "PagedBlockManager.release": {
      "by_phase": {},
      "cpu_calls": 9,
      "cpu_inclusive_ms": 0.146,
      "cpu_max_ms": 0.031,
      "cpu_self_ms": 0.146,
      "gpu_annotation_count": 0,
      "gpu_annotation_sum_ms": null,
      "gpu_kernel_ms": null,
      "gpu_kernels": 0
    },
    "PagedKVCache._append_layer": {
      "by_phase": {
        "DECODE": {
          "gpu_kernel_ms": 0.089,
          "gpu_kernels": 36
        },
        "PREFILL": {
          "gpu_kernel_ms": 0.516,
          "gpu_kernels": 108
        }
      },
      "cpu_calls": 24,
      "cpu_inclusive_ms": 5.114,
      "cpu_max_ms": 0.635,
      "cpu_self_ms": 3.724,
      "gpu_annotation_count": 24,
      "gpu_annotation_sum_ms": 0.694,
      "gpu_kernel_ms": 0.605,
      "gpu_kernels": 144
    }
  }
}
```
</details>

| Rank | Other measured candidate | Score ms |
| --- | --- | --- |
| 4 | Radix state snapshot/restore and copy-on-write block overhead | 0.69 |
| 5 | Device memcpy/memset overhead; allocator churn reported separately | 0.67 |
| 6 | Host synchronization / wall overhead outside CUDA stream events | -0.07 |

#### Radix suffix/full-hit and copy-on-write observations

Radix/state snapshot-restore-COW score: 0.69 ms mean CPU self-time per target request in `paged_radix` (ranking position #4).

- Radix/state/COW-attributed CPU self time in paged_radix averages 0.69 ms per target request across scenarios.
- Largest state/radix contributors in repeated_prefix_suffix: [{'label': 'PagedKVCache._cow_block', 'calls': 2, 'inclusive_ms': 0.187, 'self_ms': 0.174}, {'label': 'state.restore_state', 'calls': 1, 'inclusive_ms': 0.151, 'self_ms': 0.132}, {'label': 'runtime.snapshot_state', 'calls': 1, 'inclusive_ms': 0.11, 'self_ms': 0.086}].

`paged_radix` / `repeated_prefix_suffix` selected instrumentation: PagedKVCache._cow_block (2 calls; incl 0.19 ms; self 0.17 ms); CacheRuntime.insert_prefix (1 calls; incl 0.16 ms; self 0.01 ms); state.restore_state (1 calls; incl 0.15 ms; self 0.13 ms); runtime.snapshot_state (1 calls; incl 0.11 ms; self 0.09 ms); CacheRuntime.lookup_prefix (1 calls; incl 0.07 ms; self 0.00 ms); RadixPrefixCache.lookup (1 calls; incl 0.06 ms; self 0.05 ms); RadixPrefixCache.insert (1 calls; incl 0.04 ms; self 0.04 ms); PagedKVCache.snapshot (1 calls; incl 0.02 ms; self 0.02 ms); PagedCacheSnapshot.restore (1 calls; incl 0.02 ms; self 0.01 ms); RadixPrefixCache._touch_path (1 calls; incl 0.01 ms; self 0.01 ms)

`paged_radix` / `repeated_prefix_full` selected instrumentation: state.restore_state (1 calls; incl 0.43 ms; self 0.38 ms); CacheRuntime.lookup_prefix (1 calls; incl 0.12 ms; self 0.01 ms); PagedKVCache._cow_block (1 calls; incl 0.12 ms; self 0.11 ms); RadixPrefixCache.lookup (1 calls; incl 0.11 ms; self 0.10 ms); PagedCacheSnapshot.restore (1 calls; incl 0.04 ms; self 0.03 ms); RadixPrefixCache._touch_path (1 calls; incl 0.01 ms; self 0.01 ms); RadixPrefixCache.release (1 calls; incl 0.01 ms; self 0.01 ms)

### 3.3 Model `huihui-moe` (huihui-ai/Huihui-MoE-0.8B-2E)

Architecture context: 28 full-attention decoder layers with Qwen3-MoE feed-forward blocks; every layer uses the injected KV cache.

Instrumentation-derived cached-attention layer activity: `repeated_prefix_cold`: 868 `PagedKVCache.attend` calls in 31 decode steps (≈28.00 calls/decode step); `repeated_prefix_suffix`: 868 `PagedKVCache.attend` calls in 31 decode steps (≈28.00 calls/decode step).

Validation against `generate` / deterministic repeats: `off_off` 4/4 scenarios matched reference; `paged_only` 4/4 scenarios matched reference; `radix_only` 4/4 scenarios matched reference; `paged_radix` 4/4 scenarios matched reference.

#### Timing (full 32-token requests; median of repeats where available)

| Scenario | Mode | Total ms | Total CV% | Prefill ms | Decode ms | ITL ms | TTFT ms | CUDA-event total ms | CUDA-event decode ms | Decode steps | Repeats |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| repeated_prefix_cold | off_off | 5066.24 | 15.2 | 362.85 | 4702.37 | 151.689 | 363.76 | 5065.41 | 4702.26 | 31 | 2 |
| repeated_prefix_suffix | off_off | 5147.39 | 14.8 | 362.55 | 4784.19 | 154.329 | 363.08 | 5146.95 | 4784.07 | 31 | 2 |
| repeated_prefix_full | off_off | 5125.10 | 14.0 | 360.99 | 4763.54 | 153.662 | 361.45 | 5124.71 | 4763.42 | 31 | 2 |
| unrelated_prompt_cold | off_off | 4374.79 | 0.1 | 236.77 | 4137.50 | 133.468 | 237.19 | 4374.44 | 4137.40 | 31 | 2 |
| repeated_prefix_cold | paged_only | 4892.72 | 2.9 | 538.89 | 4351.23 | 140.362 | 540.92 | 4890.72 | 4351.11 | 31 | 2 |
| repeated_prefix_suffix | paged_only | 5046.43 | 4.0 | 519.61 | 4525.61 | 145.987 | 520.09 | 5046.01 | 4525.48 | 31 | 2 |
| repeated_prefix_full | paged_only | 5078.44 | 5.5 | 524.67 | 4552.73 | 146.862 | 525.12 | 5078.06 | 4552.61 | 31 | 2 |
| unrelated_prompt_cold | paged_only | 4910.07 | 18.6 | 269.47 | 4639.65 | 149.666 | 269.92 | 4909.66 | 4639.53 | 31 | 2 |
| repeated_prefix_cold | radix_only | 4690.87 | 0.9 | 345.47 | 4344.47 | 140.144 | 346.31 | 4690.10 | 4344.35 | 31 | 2 |
| repeated_prefix_suffix | radix_only | 4591.83 | 0.2 | 195.76 | 4395.57 | 141.792 | 196.16 | 4591.47 | 4395.44 | 31 | 2 |
| repeated_prefix_full | radix_only | 4402.32 | 0.2 | 0.15 | 4401.72 | 141.991 | 0.49 | 4401.98 | 4401.60 | 31 | 2 |
| unrelated_prompt_cold | radix_only | 4367.42 | 0.2 | 231.16 | 4135.60 | 133.406 | 231.70 | 4366.95 | 4135.47 | 31 | 2 |
| repeated_prefix_cold | paged_radix | 5255.92 | 0.8 | 516.36 | 4738.25 | 152.847 | 517.41 | 5254.93 | 4738.10 | 31 | 2 |
| repeated_prefix_suffix | paged_radix | 5194.64 | 15.3 | 221.76 | 4972.00 | 160.387 | 222.29 | 5194.13 | 4971.83 | 31 | 2 |
| repeated_prefix_full | paged_radix | 4385.75 | 0.2 | 0.14 | 4385.11 | 141.455 | 0.47 | 4385.43 | 4384.99 | 31 | 2 |
| unrelated_prompt_cold | paged_radix | 4468.00 | 0.7 | 268.08 | 4199.28 | 135.461 | 268.51 | 4467.60 | 4199.16 | 31 | 2 |

#### Mode comparison deltas (timing medians)

| Scenario | Comparison | Δ Total | Δ Prefill | Δ Decode | Δ ITL | Δ TTFT | Δ CUDA decode |
| --- | --- | --- | --- | --- | --- | --- | --- |
| repeated_prefix_cold | paged_only vs off_off | -173.53 ms (-3.4%) | +176.04 ms (+48.5%) | -351.15 ms (-7.5%) | -11.33 ms (-7.5%) | +177.16 ms (+48.7%) | -351.14 ms (-7.5%) |
| repeated_prefix_suffix | paged_only vs off_off | -100.96 ms (-2.0%) | +157.06 ms (+43.3%) | -258.58 ms (-5.4%) | -8.34 ms (-5.4%) | +157.01 ms (+43.2%) | -258.60 ms (-5.4%) |
| repeated_prefix_full | paged_only vs off_off | -46.65 ms (-0.9%) | +163.68 ms (+45.3%) | -210.81 ms (-4.4%) | -6.80 ms (-4.4%) | +163.68 ms (+45.3%) | -210.81 ms (-4.4%) |
| unrelated_prompt_cold | paged_only vs off_off | +535.28 ms (+12.2%) | +32.70 ms (+13.8%) | +502.15 ms (+12.1%) | +16.20 ms (+12.1%) | +32.73 ms (+13.8%) | +502.13 ms (+12.1%) |
| repeated_prefix_cold | paged_radix vs radix_only | +565.05 ms (+12.0%) | +170.88 ms (+49.5%) | +393.78 ms (+9.1%) | +12.70 ms (+9.1%) | +171.10 ms (+49.4%) | +393.76 ms (+9.1%) |
| repeated_prefix_suffix | paged_radix vs radix_only | +602.81 ms (+13.1%) | +26.00 ms (+13.3%) | +576.43 ms (+13.1%) | +18.59 ms (+13.1%) | +26.13 ms (+13.3%) | +576.39 ms (+13.1%) |
| repeated_prefix_full | paged_radix vs radix_only | -16.57 ms (-0.4%) | -0.01 ms (-8.7%) | -16.61 ms (-0.4%) | -0.54 ms (-0.4%) | -0.02 ms (-4.5%) | -16.61 ms (-0.4%) |
| unrelated_prompt_cold | paged_radix vs radix_only | +100.58 ms (+2.3%) | +36.92 ms (+16.0%) | +63.69 ms (+1.5%) | +2.06 ms (+1.5%) | +36.81 ms (+15.9%) | +63.69 ms (+1.5%) |
| repeated_prefix_cold | radix_only vs off_off | -375.37 ms (-7.4%) | -17.38 ms (-4.8%) | -357.91 ms (-7.6%) | -11.54 ms (-7.6%) | -17.45 ms (-4.8%) | -357.91 ms (-7.6%) |
| repeated_prefix_suffix | radix_only vs off_off | -555.56 ms (-10.8%) | -166.79 ms (-46.0%) | -388.63 ms (-8.1%) | -12.54 ms (-8.1%) | -166.92 ms (-46.0%) | -388.63 ms (-8.1%) |
| repeated_prefix_full | radix_only vs off_off | -722.78 ms (-14.1%) | -360.84 ms (-100.0%) | -361.82 ms (-7.6%) | -11.67 ms (-7.6%) | -360.95 ms (-99.9%) | -361.82 ms (-7.6%) |
| unrelated_prompt_cold | radix_only vs off_off | -7.37 ms (-0.2%) | -5.61 ms (-2.4%) | -1.90 ms (-0.0%) | -0.06 ms (-0.0%) | -5.49 ms (-2.3%) | -1.93 ms (-0.0%) |
| repeated_prefix_cold | paged_radix vs paged_only | +363.21 ms (+7.4%) | -22.54 ms (-4.2%) | +387.02 ms (+8.9%) | +12.48 ms (+8.9%) | -23.52 ms (-4.3%) | +386.99 ms (+8.9%) |
| repeated_prefix_suffix | paged_radix vs paged_only | +148.21 ms (+2.9%) | -297.84 ms (-57.3%) | +446.38 ms (+9.9%) | +14.40 ms (+9.9%) | -297.80 ms (-57.3%) | +446.35 ms (+9.9%) |
| repeated_prefix_full | paged_radix vs paged_only | -692.70 ms (-13.6%) | -524.54 ms (-100.0%) | -167.62 ms (-3.7%) | -5.41 ms (-3.7%) | -524.65 ms (-99.9%) | -167.62 ms (-3.7%) |
| unrelated_prompt_cold | paged_radix vs paged_only | -442.07 ms (-9.0%) | -1.39 ms (-0.5%) | -440.37 ms (-9.5%) | -14.21 ms (-9.5%) | -1.40 ms (-0.5%) | -440.37 ms (-9.5%) |
| repeated_prefix_cold | paged_radix vs off_off | +189.68 ms (+3.7%) | +153.50 ms (+42.3%) | +35.88 ms (+0.8%) | +1.16 ms (+0.8%) | +153.65 ms (+42.2%) | +35.85 ms (+0.8%) |
| repeated_prefix_suffix | paged_radix vs off_off | +47.25 ms (+0.9%) | -140.79 ms (-38.8%) | +187.80 ms (+3.9%) | +6.06 ms (+3.9%) | -140.79 ms (-38.8%) | +187.76 ms (+3.9%) |
| repeated_prefix_full | paged_radix vs off_off | -739.35 ms (-14.4%) | -360.86 ms (-100.0%) | -378.43 ms (-7.9%) | -12.21 ms (-7.9%) | -360.98 ms (-99.9%) | -378.44 ms (-7.9%) |
| unrelated_prompt_cold | paged_radix vs off_off | +93.21 ms (+2.1%) | +31.31 ms (+13.2%) | +61.78 ms (+1.5%) | +1.99 ms (+1.5%) | +31.32 ms (+13.2%) | +61.76 ms (+1.5%) |

#### Radix scenario/hit coverage

| Mode | Scenario | Prompt tokens | Output tokens | Lookup hit | Matched tokens | Suffix tokens | Full hit | Radix miss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| radix_only | repeated_prefix_cold | 132 | 32 | False | 0 | 132 | False | True |
| radix_only | repeated_prefix_suffix | 146 | 32 | True | 132 | 14 | False | False |
| radix_only | repeated_prefix_full | 146 | 32 | True | 146 | 0 | True | False |
| radix_only | unrelated_prompt_cold | 69 | 32 | False | 0 | 69 | False | True |
| paged_radix | repeated_prefix_cold | 132 | 32 | False | 0 | 132 | False | True |
| paged_radix | repeated_prefix_suffix | 146 | 32 | True | 132 | 14 | False | False |
| paged_radix | repeated_prefix_full | 146 | 32 | True | 146 | 0 | True | False |
| paged_radix | unrelated_prompt_cold | 69 | 32 | False | 0 | 69 | False | True |

#### Per-operation instrumentation (target 32-output-token request)

Monkeypatched Python method timers split inclusive and self time by phase. `self_ms` subtracts only time inside other instrumented cache/runtime method annotations, not ordinary PyTorch operator dispatch or Python work inside the method, so inclusive time is the method-cost measure and trace CPU-op tables provide the operator breakdown. Only target-request methods after seed execution are counted.

| Mode | Scenario | Top methods by inclusive CPU time |
| --- | --- | --- |
| off_off | repeated_prefix_cold | attention.cached_attention (896 calls; incl 198.12 ms; self 9.85 ms); attention.dense_causal_attention (896 calls; incl 173.90 ms; self 143.92 ms); attention._repeat_kv (1792 calls; incl 29.98 ms; self 29.98 ms); ContiguousKVCache.update (896 calls; incl 14.37 ms; self 14.37 ms); state.release_state (1 calls; incl 0.09 ms; self 0.02 ms); ContiguousKVCache.release (1 calls; incl 0.08 ms; self 0.08 ms) |
| off_off | repeated_prefix_suffix | attention.cached_attention (896 calls; incl 187.41 ms; self 11.31 ms); attention.dense_causal_attention (896 calls; incl 159.60 ms; self 124.96 ms); attention._repeat_kv (1792 calls; incl 34.63 ms; self 34.63 ms); ContiguousKVCache.update (896 calls; incl 16.50 ms; self 16.50 ms); state.release_state (1 calls; incl 0.10 ms; self 0.02 ms); ContiguousKVCache.release (1 calls; incl 0.08 ms; self 0.08 ms) |
| off_off | repeated_prefix_full | attention.cached_attention (896 calls; incl 200.86 ms; self 12.27 ms); attention.dense_causal_attention (896 calls; incl 170.49 ms; self 136.58 ms); attention._repeat_kv (1792 calls; incl 33.91 ms; self 33.91 ms); ContiguousKVCache.update (896 calls; incl 18.11 ms; self 18.11 ms); state.release_state (1 calls; incl 0.08 ms; self 0.01 ms); ContiguousKVCache.release (1 calls; incl 0.07 ms; self 0.07 ms) |
| off_off | unrelated_prompt_cold | attention.cached_attention (896 calls; incl 173.05 ms; self 10.43 ms); attention.dense_causal_attention (896 calls; incl 147.24 ms; self 118.46 ms); attention._repeat_kv (1792 calls; incl 28.78 ms; self 28.78 ms); ContiguousKVCache.update (896 calls; incl 15.38 ms; self 15.38 ms); state.release_state (1 calls; incl 0.08 ms; self 0.01 ms); ContiguousKVCache.release (1 calls; incl 0.07 ms; self 0.07 ms) |
| paged_only | repeated_prefix_cold | attention.cached_attention (896 calls; incl 1161.28 ms; self 6.22 ms); PagedKVCache.attend (896 calls; incl 1155.06 ms; self 924.63 ms); paged._expand_kv_heads (17360 calls; incl 182.92 ms; self 182.92 ms); PagedKVCache._append_layer (896 calls; incl 44.08 ms; self 37.45 ms); PagedBlockManager.refcount (1109 calls; incl 5.42 ms; self 4.43 ms); PagedBlockManager.get (10909 calls; incl 4.72 ms; self 4.72 ms); PagedBlockManager.record_append (896 calls; incl 0.88 ms; self 0.88 ms) |
| paged_only | repeated_prefix_suffix | attention.cached_attention (896 calls; incl 1308.44 ms; self 7.23 ms); PagedKVCache.attend (896 calls; incl 1301.21 ms; self 1017.59 ms); paged._expand_kv_heads (18928 calls; incl 229.35 ms; self 229.35 ms); PagedKVCache._append_layer (896 calls; incl 49.93 ms; self 42.44 ms); PagedBlockManager.refcount (1136 calls; incl 6.08 ms; self 4.95 ms); PagedBlockManager.get (11748 calls; incl 5.83 ms; self 5.83 ms); PagedBlockManager.record_append (896 calls; incl 1.01 ms; self 1.01 ms) |
| paged_only | repeated_prefix_full | attention.cached_attention (896 calls; incl 1061.78 ms; self 5.77 ms); PagedKVCache.attend (896 calls; incl 1056.01 ms; self 825.90 ms); paged._expand_kv_heads (18928 calls; incl 184.76 ms; self 184.76 ms); PagedKVCache._append_layer (896 calls; incl 41.95 ms; self 35.70 ms); PagedBlockManager.refcount (1136 calls; incl 5.09 ms; self 4.17 ms); PagedBlockManager.get (11748 calls; incl 4.62 ms; self 4.62 ms); PagedBlockManager.record_append (896 calls; incl 0.82 ms; self 0.82 ms) |
| paged_only | unrelated_prompt_cold | attention.cached_attention (896 calls; incl 697.13 ms; self 5.72 ms); PagedKVCache.attend (896 calls; incl 691.42 ms; self 541.44 ms); paged._expand_kv_heads (10304 calls; incl 109.01 ms; self 109.01 ms); PagedKVCache._append_layer (896 calls; incl 39.12 ms; self 33.15 ms); PagedBlockManager.refcount (1001 calls; incl 4.84 ms; self 4.02 ms); PagedBlockManager.get (7161 calls; incl 2.94 ms; self 2.94 ms); PagedBlockManager.record_append (896 calls; incl 0.83 ms; self 0.83 ms) |
| radix_only | repeated_prefix_cold | attention.cached_attention (896 calls; incl 355.12 ms; self 19.81 ms); attention.dense_causal_attention (896 calls; incl 307.02 ms; self 244.46 ms); attention._repeat_kv (1792 calls; incl 62.56 ms; self 62.56 ms); ContiguousKVCache.update (896 calls; incl 28.28 ms; self 28.28 ms); CacheRuntime.insert_prefix (1 calls; incl 0.14 ms; self 0.01 ms); state.release_state (1 calls; incl 0.08 ms; self 0.02 ms); runtime.snapshot_state (1 calls; incl 0.07 ms; self 0.06 ms) |
| radix_only | repeated_prefix_suffix | attention.cached_attention (896 calls; incl 196.14 ms; self 11.54 ms); attention.dense_causal_attention (896 calls; incl 167.25 ms; self 125.95 ms); attention._repeat_kv (1792 calls; incl 41.30 ms; self 41.30 ms); ContiguousKVCache.update (896 calls; incl 17.36 ms; self 17.36 ms); CacheRuntime.insert_prefix (1 calls; incl 0.14 ms; self 0.01 ms); state.release_state (1 calls; incl 0.08 ms; self 0.01 ms); CacheRuntime.lookup_prefix (1 calls; incl 0.07 ms; self 0.01 ms) |
| radix_only | repeated_prefix_full | attention.cached_attention (868 calls; incl 402.27 ms; self 25.04 ms); attention.dense_causal_attention (868 calls; incl 338.67 ms; self 267.52 ms); attention._repeat_kv (1736 calls; incl 71.14 ms; self 71.14 ms); ContiguousKVCache.update (868 calls; incl 38.56 ms; self 38.56 ms); state.release_state (1 calls; incl 0.09 ms; self 0.01 ms); ContiguousKVCache.release (2 calls; incl 0.08 ms; self 0.08 ms); CacheRuntime.lookup_prefix (1 calls; incl 0.07 ms; self 0.01 ms) |
| radix_only | unrelated_prompt_cold | attention.cached_attention (896 calls; incl 194.65 ms; self 12.19 ms); attention.dense_causal_attention (896 calls; incl 164.70 ms; self 131.40 ms); attention._repeat_kv (1792 calls; incl 33.30 ms; self 33.30 ms); ContiguousKVCache.update (896 calls; incl 17.76 ms; self 17.76 ms); state.release_state (1 calls; incl 0.64 ms; self 0.07 ms); ContiguousKVCache.release (1 calls; incl 0.57 ms; self 0.57 ms); CacheRuntime.insert_prefix (1 calls; incl 0.13 ms; self 0.01 ms) |
| paged_radix | repeated_prefix_cold | attention.cached_attention (896 calls; incl 1075.05 ms; self 5.71 ms); PagedKVCache.attend (896 calls; incl 1069.35 ms; self 861.20 ms); paged._expand_kv_heads (17360 calls; incl 164.41 ms; self 164.41 ms); PagedKVCache._append_layer (896 calls; incl 40.59 ms; self 34.29 ms); PagedBlockManager.refcount (1109 calls; incl 4.83 ms; self 3.94 ms); PagedBlockManager.get (10911 calls; incl 4.31 ms; self 4.31 ms); PagedBlockManager.record_append (896 calls; incl 0.77 ms; self 0.77 ms) |
| paged_radix | repeated_prefix_suffix | attention.cached_attention (896 calls; incl 1081.41 ms; self 5.90 ms); PagedKVCache.attend (896 calls; incl 1075.51 ms; self 846.92 ms); paged._expand_kv_heads (18928 calls; incl 187.17 ms; self 187.17 ms); PagedKVCache._append_layer (896 calls; incl 37.73 ms; self 31.20 ms); PagedBlockManager.refcount (921 calls; incl 4.84 ms; self 3.96 ms); PagedBlockManager.get (11313 calls; incl 4.83 ms; self 4.83 ms); PagedBlockManager.record_append (896 calls; incl 0.80 ms; self 0.80 ms) |
| paged_radix | repeated_prefix_full | attention.cached_attention (868 calls; incl 1091.25 ms; self 6.00 ms); PagedKVCache.attend (868 calls; incl 1085.25 ms; self 853.16 ms); paged._expand_kv_heads (18368 calls; incl 191.48 ms; self 191.48 ms); PagedKVCache._append_layer (868 calls; incl 37.17 ms; self 31.07 ms); PagedBlockManager.refcount (866 calls; incl 4.74 ms; self 3.91 ms); PagedBlockManager.get (10920 calls; incl 4.52 ms; self 4.52 ms); PagedBlockManager.record_append (868 calls; incl 0.80 ms; self 0.80 ms) |
| paged_radix | unrelated_prompt_cold | attention.cached_attention (896 calls; incl 870.06 ms; self 7.29 ms); PagedKVCache.attend (896 calls; incl 862.76 ms; self 676.09 ms); paged._expand_kv_heads (10304 calls; incl 134.26 ms; self 134.26 ms); PagedKVCache._append_layer (896 calls; incl 49.93 ms; self 42.14 ms); PagedBlockManager.refcount (1001 calls; incl 6.00 ms; self 4.91 ms); PagedBlockManager.get (7163 calls; incl 3.94 ms; self 3.94 ms); PagedBlockManager.record_append (896 calls; incl 0.97 ms; self 0.97 ms) |

**Phase-split top methods (PREFILL vs DECODE):**

| Mode | Scenario | PREFILL top methods (inclusive) | DECODE top methods (inclusive) |
| --- | --- | --- | --- |
| off_off | repeated_prefix_cold | attention.cached_attention (28 calls; incl 43.11 ms; self 0.45 ms); attention.dense_causal_attention (28 calls; incl 42.58 ms; self 41.66 ms); attention._repeat_kv (56 calls; incl 0.92 ms; self 0.92 ms); ContiguousKVCache.update (28 calls; incl 0.08 ms; self 0.08 ms) | attention.cached_attention (868 calls; incl 155.00 ms; self 9.40 ms); attention.dense_causal_attention (868 calls; incl 131.32 ms; self 102.26 ms); attention._repeat_kv (1736 calls; incl 29.05 ms; self 29.05 ms); ContiguousKVCache.update (868 calls; incl 14.29 ms; self 14.29 ms) |
| off_off | repeated_prefix_suffix | attention.cached_attention (28 calls; incl 8.15 ms; self 0.44 ms); attention.dense_causal_attention (28 calls; incl 7.60 ms; self 6.59 ms); attention._repeat_kv (56 calls; incl 1.01 ms; self 1.01 ms); ContiguousKVCache.update (28 calls; incl 0.10 ms; self 0.10 ms) | attention.cached_attention (868 calls; incl 179.26 ms; self 10.87 ms); attention.dense_causal_attention (868 calls; incl 151.99 ms; self 118.37 ms); attention._repeat_kv (1736 calls; incl 33.62 ms; self 33.62 ms); ContiguousKVCache.update (868 calls; incl 16.40 ms; self 16.40 ms) |
| off_off | repeated_prefix_full | attention.cached_attention (28 calls; incl 8.30 ms; self 0.44 ms); attention.dense_causal_attention (28 calls; incl 7.76 ms; self 6.72 ms); attention._repeat_kv (56 calls; incl 1.04 ms; self 1.04 ms); ContiguousKVCache.update (28 calls; incl 0.10 ms; self 0.10 ms) | attention.cached_attention (868 calls; incl 192.56 ms; self 11.82 ms); attention.dense_causal_attention (868 calls; incl 162.73 ms; self 129.86 ms); attention._repeat_kv (1736 calls; incl 32.87 ms; self 32.87 ms); ContiguousKVCache.update (868 calls; incl 18.01 ms; self 18.01 ms) |
| off_off | unrelated_prompt_cold | attention.cached_attention (28 calls; incl 9.22 ms; self 0.43 ms); attention.dense_causal_attention (28 calls; incl 8.69 ms; self 7.63 ms); attention._repeat_kv (56 calls; incl 1.06 ms; self 1.06 ms); ContiguousKVCache.update (28 calls; incl 0.10 ms; self 0.10 ms) | attention.cached_attention (868 calls; incl 163.83 ms; self 10.01 ms); attention.dense_causal_attention (868 calls; incl 138.54 ms; self 110.83 ms); attention._repeat_kv (1736 calls; incl 27.71 ms; self 27.71 ms); ContiguousKVCache.update (868 calls; incl 15.28 ms; self 15.28 ms) |
| paged_only | repeated_prefix_cold | attention.cached_attention (28 calls; incl 136.66 ms; self 0.25 ms); PagedKVCache.attend (28 calls; incl 136.41 ms; self 124.78 ms); PagedKVCache._append_layer (28 calls; incl 6.48 ms; self 5.88 ms); paged._expand_kv_heads (504 calls; incl 5.02 ms; self 5.02 ms); PagedBlockManager.refcount (243 calls; incl 0.50 ms; self 0.40 ms) | attention.cached_attention (868 calls; incl 1024.62 ms; self 5.97 ms); PagedKVCache.attend (868 calls; incl 1018.65 ms; self 799.85 ms); paged._expand_kv_heads (16856 calls; incl 177.90 ms; self 177.90 ms); PagedKVCache._append_layer (868 calls; incl 37.60 ms; self 31.56 ms); PagedBlockManager.refcount (866 calls; incl 4.92 ms; self 4.03 ms) |
| paged_only | repeated_prefix_suffix | attention.cached_attention (28 calls; incl 50.67 ms; self 0.23 ms); PagedKVCache.attend (28 calls; incl 50.43 ms; self 37.59 ms); PagedKVCache._append_layer (28 calls; incl 7.12 ms; self 6.47 ms); paged._expand_kv_heads (560 calls; incl 5.58 ms; self 5.58 ms); PagedBlockManager.refcount (270 calls; incl 0.54 ms; self 0.41 ms) | attention.cached_attention (868 calls; incl 1257.78 ms; self 7.00 ms); PagedKVCache.attend (868 calls; incl 1250.78 ms; self 980.00 ms); paged._expand_kv_heads (18368 calls; incl 223.77 ms; self 223.77 ms); PagedKVCache._append_layer (868 calls; incl 42.81 ms; self 35.97 ms); PagedBlockManager.refcount (866 calls; incl 5.54 ms; self 4.54 ms) |
| paged_only | repeated_prefix_full | attention.cached_attention (28 calls; incl 51.03 ms; self 0.23 ms); PagedKVCache.attend (28 calls; incl 50.80 ms; self 37.87 ms); PagedKVCache._append_layer (28 calls; incl 7.23 ms; self 6.58 ms); paged._expand_kv_heads (560 calls; incl 5.57 ms; self 5.57 ms); PagedBlockManager.refcount (270 calls; incl 0.55 ms; self 0.43 ms) | attention.cached_attention (868 calls; incl 1010.75 ms; self 5.54 ms); PagedKVCache.attend (868 calls; incl 1005.21 ms; self 788.03 ms); paged._expand_kv_heads (18368 calls; incl 179.19 ms; self 179.19 ms); PagedKVCache._append_layer (868 calls; incl 34.72 ms; self 29.13 ms); PagedBlockManager.refcount (866 calls; incl 4.54 ms; self 3.74 ms) |
| paged_only | unrelated_prompt_cold | attention.cached_attention (28 calls; incl 31.40 ms; self 0.21 ms); PagedKVCache.attend (28 calls; incl 31.19 ms; self 23.78 ms); PagedKVCache._append_layer (28 calls; incl 4.18 ms; self 3.78 ms); paged._expand_kv_heads (280 calls; incl 3.17 ms; self 3.17 ms); PagedBlockManager.refcount (135 calls; incl 0.32 ms; self 0.27 ms) | attention.cached_attention (868 calls; incl 665.73 ms; self 5.51 ms); PagedKVCache.attend (868 calls; incl 660.22 ms; self 517.67 ms); paged._expand_kv_heads (10024 calls; incl 105.84 ms; self 105.84 ms); PagedKVCache._append_layer (868 calls; incl 34.94 ms; self 29.37 ms); PagedBlockManager.refcount (866 calls; incl 4.51 ms; self 3.75 ms) |
| radix_only | repeated_prefix_cold | attention.cached_attention (28 calls; incl 42.69 ms; self 0.44 ms); attention.dense_causal_attention (28 calls; incl 42.15 ms; self 41.18 ms); attention._repeat_kv (56 calls; incl 0.98 ms; self 0.98 ms); CacheRuntime.insert_prefix (1 calls; incl 0.14 ms; self 0.01 ms); ContiguousKVCache.update (28 calls; incl 0.09 ms; self 0.09 ms) | attention.cached_attention (868 calls; incl 312.43 ms; self 19.37 ms); attention.dense_causal_attention (868 calls; incl 264.87 ms; self 203.28 ms); attention._repeat_kv (1736 calls; incl 61.58 ms; self 61.58 ms); ContiguousKVCache.update (868 calls; incl 28.19 ms; self 28.19 ms) |
| radix_only | repeated_prefix_suffix | attention.cached_attention (28 calls; incl 8.75 ms; self 0.45 ms); attention.dense_causal_attention (28 calls; incl 7.81 ms; self 6.73 ms); attention._repeat_kv (56 calls; incl 1.09 ms; self 1.09 ms); ContiguousKVCache.update (28 calls; incl 0.49 ms; self 0.49 ms); CacheRuntime.insert_prefix (1 calls; incl 0.14 ms; self 0.01 ms) | attention.cached_attention (868 calls; incl 187.39 ms; self 11.09 ms); attention.dense_causal_attention (868 calls; incl 159.43 ms; self 119.22 ms); attention._repeat_kv (1736 calls; incl 40.21 ms; self 40.21 ms); ContiguousKVCache.update (868 calls; incl 16.87 ms; self 16.87 ms) |
| radix_only | repeated_prefix_full | CacheRuntime.lookup_prefix (1 calls; incl 0.07 ms; self 0.01 ms); RadixPrefixCache.lookup (1 calls; incl 0.07 ms; self 0.06 ms); state.restore_state (1 calls; incl 0.02 ms; self 0.02 ms); RadixPrefixCache._touch_path (1 calls; incl 0.01 ms; self 0.01 ms); CacheRuntime.release_match (1 calls; incl 0.01 ms; self 0.00 ms) | attention.cached_attention (868 calls; incl 402.27 ms; self 25.04 ms); attention.dense_causal_attention (868 calls; incl 338.67 ms; self 267.52 ms); attention._repeat_kv (1736 calls; incl 71.14 ms; self 71.14 ms); ContiguousKVCache.update (868 calls; incl 38.56 ms; self 38.56 ms) |
| radix_only | unrelated_prompt_cold | attention.cached_attention (28 calls; incl 9.30 ms; self 0.45 ms); attention.dense_causal_attention (28 calls; incl 8.76 ms; self 7.72 ms); attention._repeat_kv (56 calls; incl 1.04 ms; self 1.04 ms); CacheRuntime.insert_prefix (1 calls; incl 0.13 ms; self 0.01 ms); ContiguousKVCache.update (28 calls; incl 0.09 ms; self 0.09 ms) | attention.cached_attention (868 calls; incl 185.35 ms; self 11.75 ms); attention.dense_causal_attention (868 calls; incl 155.94 ms; self 123.68 ms); attention._repeat_kv (1736 calls; incl 32.25 ms; self 32.25 ms); ContiguousKVCache.update (868 calls; incl 17.67 ms; self 17.67 ms) |
| paged_radix | repeated_prefix_cold | attention.cached_attention (28 calls; incl 145.48 ms; self 0.30 ms); PagedKVCache.attend (28 calls; incl 145.18 ms; self 133.27 ms); PagedKVCache._append_layer (28 calls; incl 6.51 ms; self 5.95 ms); paged._expand_kv_heads (504 calls; incl 5.26 ms; self 5.26 ms); PagedBlockManager.refcount (243 calls; incl 0.46 ms; self 0.36 ms) | attention.cached_attention (868 calls; incl 929.58 ms; self 5.41 ms); PagedKVCache.attend (868 calls; incl 924.17 ms; self 727.93 ms); paged._expand_kv_heads (16856 calls; incl 159.15 ms; self 159.15 ms); PagedKVCache._append_layer (868 calls; incl 34.08 ms; self 28.35 ms); PagedBlockManager.refcount (866 calls; incl 4.37 ms; self 3.58 ms) |
| paged_radix | repeated_prefix_suffix | attention.cached_attention (28 calls; incl 47.16 ms; self 0.19 ms); PagedKVCache.attend (28 calls; incl 46.97 ms; self 39.13 ms); paged._expand_kv_heads (560 calls; incl 5.42 ms; self 5.42 ms); PagedKVCache._append_layer (28 calls; incl 2.28 ms; self 1.71 ms); PagedKVCache._cow_block (1 calls; incl 0.32 ms; self 0.31 ms) | attention.cached_attention (868 calls; incl 1034.25 ms; self 5.71 ms); PagedKVCache.attend (868 calls; incl 1028.54 ms; self 807.79 ms); paged._expand_kv_heads (18368 calls; incl 181.75 ms; self 181.75 ms); PagedKVCache._append_layer (868 calls; incl 35.45 ms; self 29.50 ms); PagedBlockManager.get (10920 calls; incl 4.63 ms; self 4.63 ms) |
| paged_radix | repeated_prefix_full | CacheRuntime.lookup_prefix (1 calls; incl 0.06 ms; self 0.00 ms); RadixPrefixCache.lookup (1 calls; incl 0.06 ms; self 0.05 ms); state.restore_state (1 calls; incl 0.04 ms; self 0.02 ms); PagedCacheSnapshot.restore (1 calls; incl 0.02 ms; self 0.01 ms); RadixPrefixCache._touch_path (1 calls; incl 0.01 ms; self 0.01 ms) | attention.cached_attention (868 calls; incl 1091.25 ms; self 6.00 ms); PagedKVCache.attend (868 calls; incl 1085.25 ms; self 853.16 ms); paged._expand_kv_heads (18368 calls; incl 191.48 ms; self 191.48 ms); PagedKVCache._append_layer (868 calls; incl 37.17 ms; self 31.07 ms); PagedBlockManager.refcount (866 calls; incl 4.74 ms; self 3.91 ms) |
| paged_radix | unrelated_prompt_cold | attention.cached_attention (28 calls; incl 43.80 ms; self 0.29 ms); PagedKVCache.attend (28 calls; incl 43.51 ms; self 33.18 ms); PagedKVCache._append_layer (28 calls; incl 5.78 ms; self 5.25 ms); paged._expand_kv_heads (280 calls; incl 4.45 ms; self 4.45 ms); PagedBlockManager.refcount (135 calls; incl 0.43 ms; self 0.36 ms) | attention.cached_attention (868 calls; incl 826.26 ms; self 7.00 ms); PagedKVCache.attend (868 calls; incl 819.26 ms; self 642.91 ms); paged._expand_kv_heads (10024 calls; incl 129.82 ms; self 129.82 ms); PagedKVCache._append_layer (868 calls; incl 44.15 ms; self 36.90 ms); PagedBlockManager.refcount (866 calls; incl 5.57 ms; self 4.55 ms) |

#### PyTorch profiler traces (4 output tokens = 3 decode calls)

Host ms is the phase annotation CPU-dispatch interval (boundary synchronization is disabled in trace runs); GPU ms is the sum of CUDA kernel durations correlated through launch API correlation IDs; kernels/launches are counts inside the annotated phase. Trace process totals may include small unassigned setup/validation work. Device alloc/free columns count PyTorch profiler `[memory]` allocator events (positive/negative device-size changes), not raw `cudaMalloc`/`cudaFree` API calls; alloc MiB sums positive event sizes and process peak is the allocator's peak allocated bytes.

| Mode | Scenario | PREFILL host ms | PREFILL GPU ms | PREFILL kernels | PREFILL launches | DECODE host ms | DECODE GPU ms | DECODE kernels | DECODE launches |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| off_off | repeated_prefix_cold | 347.49 | 324.35 | 2728 | 2728 | 424.02 | 398.99 | 6717 | 6717 |
| off_off | repeated_prefix_suffix | 331.04 | 351.71 | 2727 | 2727 | 427.46 | 403.04 | 6717 | 6717 |
| off_off | repeated_prefix_full | 332.35 | 351.57 | 2727 | 2727 | 432.60 | 403.17 | 6717 | 6717 |
| off_off | unrelated_prompt_cold | 217.01 | 223.39 | 2789 | 2789 | 408.23 | 380.48 | 6717 | 6717 |
| paged_only | repeated_prefix_cold | 523.85 | 450.83 | 6060 | 6060 | 478.48 | 396.30 | 12513 | 12513 |
| paged_only | repeated_prefix_suffix | 491.02 | 504.99 | 6451 | 6451 | 512.74 | 400.61 | 13185 | 13185 |
| paged_only | repeated_prefix_full | 490.56 | 505.73 | 6451 | 6451 | 490.28 | 400.60 | 13185 | 13185 |
| paged_only | unrelated_prompt_cold | 243.79 | 258.02 | 4553 | 4553 | 451.89 | 383.21 | 9825 | 9825 |
| radix_only | repeated_prefix_cold | 346.39 | 324.99 | 2728 | 2728 | 435.36 | 397.86 | 6717 | 6717 |
| radix_only | repeated_prefix_suffix | 172.28 | 188.03 | 2731 | 2731 | 437.00 | 402.81 | 6717 | 6717 |
| radix_only | repeated_prefix_full | 0.30 | 0.00 | 0 | 0 | 434.37 | 403.79 | 6717 | 6717 |
| radix_only | unrelated_prompt_cold | 204.37 | 223.64 | 2789 | 2789 | 409.29 | 379.46 | 6717 | 6717 |
| paged_radix | repeated_prefix_cold | 515.05 | 450.83 | 6060 | 6060 | 472.67 | 396.36 | 12513 | 12513 |
| paged_radix | repeated_prefix_suffix | 197.95 | 188.37 | 5951 | 5951 | 510.75 | 399.52 | 13185 | 13185 |
| paged_radix | repeated_prefix_full | 0.34 | 0.00 | 0 | 0 | 520.46 | 399.90 | 13185 | 13185 |
| paged_radix | unrelated_prompt_cold | 243.57 | 258.02 | 4553 | 4553 | 497.50 | 383.60 | 9825 | 9825 |

| Mode | Scenario | DECODE CUDA runtime CPU ms | DECODE launch API CPU ms | DECODE sync calls | DECODE sync CPU ms | DECODE memcpy calls | DECODE GPU memcpy ms | DECODE memset calls | DECODE GPU memset ms | DECODE PyTorch allocator alloc events | DECODE alloc MiB | DECODE PyTorch allocator free events | Process peak allocated MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| off_off | repeated_prefix_cold | 321.55 | 19.82 | 261 | 295.67 | 432 | 0.63 | 87 | 0.06 | 7740 | 7000.72 | 7739 | 1666.76 |
| off_off | repeated_prefix_suffix | 323.74 | 20.55 | 261 | 299.54 | 432 | 0.64 | 87 | 0.06 | 7740 | 7014.70 | 7739 | 1668.69 |
| off_off | repeated_prefix_full | 312.43 | 23.94 | 261 | 284.65 | 432 | 0.64 | 87 | 0.06 | 7740 | 7014.70 | 7739 | 1668.69 |
| off_off | unrelated_prompt_cold | 285.51 | 23.59 | 261 | 257.89 | 432 | 0.64 | 87 | 0.06 | 7740 | 6937.88 | 7739 | 1658.21 |
| paged_only | repeated_prefix_cold | 218.72 | 42.45 | 261 | 163.82 | 516 | 0.76 | 171 | 0.19 | 14880 | 17978.55 | 14879 | 1671.15 |
| paged_only | repeated_prefix_suffix | 224.33 | 46.64 | 261 | 172.05 | 516 | 0.77 | 171 | 0.20 | 15720 | 19363.57 | 15719 | 1673.60 |
| paged_only | repeated_prefix_full | 232.66 | 41.86 | 261 | 185.72 | 516 | 0.77 | 171 | 0.19 | 15720 | 19363.57 | 15719 | 1673.60 |
| paged_only | unrelated_prompt_cold | 250.28 | 34.62 | 261 | 210.40 | 516 | 0.78 | 171 | 0.19 | 11520 | 12429.30 | 11519 | 1660.72 |
| radix_only | repeated_prefix_cold | 296.74 | 27.74 | 261 | 257.74 | 432 | 0.63 | 87 | 0.06 | 7740 | 7000.72 | 7683 | 1679.98 |
| radix_only | repeated_prefix_suffix | 300.64 | 26.92 | 261 | 261.35 | 432 | 0.64 | 87 | 0.06 | 7740 | 7014.70 | 7683 | 1697.88 |
| radix_only | repeated_prefix_full | 297.51 | 27.10 | 261 | 266.13 | 432 | 0.69 | 87 | 0.06 | 7740 | 7014.70 | 7682 | 1683.16 |
| radix_only | unrelated_prompt_cold | 276.08 | 26.23 | 261 | 245.61 | 432 | 0.67 | 87 | 0.06 | 7740 | 6937.88 | 7683 | 1665.71 |
| paged_radix | repeated_prefix_cold | 225.76 | 38.55 | 261 | 175.46 | 572 | 1.13 | 171 | 0.20 | 14936 | 17980.30 | 14879 | 1671.15 |
| paged_radix | repeated_prefix_suffix | 227.42 | 46.00 | 261 | 175.90 | 572 | 1.15 | 171 | 0.19 | 15776 | 19365.32 | 15719 | 1671.77 |
| paged_radix | repeated_prefix_full | 225.99 | 48.40 | 261 | 171.70 | 572 | 1.17 | 171 | 0.19 | 15776 | 19365.32 | 15718 | 1669.73 |
| paged_radix | unrelated_prompt_cold | 250.40 | 34.79 | 261 | 209.98 | 572 | 1.14 | 171 | 0.19 | 11576 | 12431.05 | 11519 | 1660.72 |

**Whole-trace kernel attribution (all phases/unassigned included; top rows by GPU time):**

| Mode | Scenario | Top kernels (GPU ms) | Kernel categories (calls / ms) | Float32-named kernels (calls / ms) |
| --- | --- | --- | --- | --- |
| off_off | repeated_prefix_cold | void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (256 calls, 260.80 ms); std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, (84 calls, 51.39 ms); ampere_fp16_s16816gemm_fp16_64x128_ldg8_f2f_stages_32x6_tn (56 calls, 43.76 ms); void cutlass::Kernel2<cutlass_80_tensorop_f16_s16816gemm_relu_f16_256x (28 calls, 38.79 ms); void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (84 calls, 36.91 ms) | gemm_matmul (1308 calls, 601.09 ms); elementwise (4336 calls, 60.48 ms); copy_cat_index (1227 calls, 32.04 ms); conv (1140 calls, 15.28 ms); reduction (764 calls, 8.25 ms); softmax (224 calls, 4.08 ms) | 4920 / 426.43 |
| off_off | repeated_prefix_suffix | void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (256 calls, 260.48 ms); std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, (84 calls, 51.34 ms); ampere_fp16_s1688gemm_fp16_256x64_ldg8_f2f_stages_32x1_tn (100 calls, 47.48 ms); void cutlass::Kernel2<cutlass_80_tensorop_f16_s16816gemm_relu_f16_256x (29 calls, 42.28 ms); ampere_fp16_s16816gemm_fp16_64x128_ldg8_f2f_stages_32x6_tn (50 calls, 39.13 ms) | gemm_matmul (1307 calls, 608.67 ms); elementwise (4336 calls, 72.28 ms); copy_cat_index (1227 calls, 36.57 ms); conv (1140 calls, 20.45 ms); reduction (764 calls, 9.17 ms); softmax (224 calls, 5.41 ms) | 4935 / 452.57 |
| off_off | repeated_prefix_full | void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (256 calls, 260.43 ms); std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, (84 calls, 51.37 ms); ampere_fp16_s1688gemm_fp16_256x64_ldg8_f2f_stages_32x1_tn (100 calls, 47.42 ms); void cutlass::Kernel2<cutlass_80_tensorop_f16_s16816gemm_relu_f16_256x (29 calls, 42.27 ms); ampere_fp16_s16816gemm_fp16_64x128_ldg8_f2f_stages_32x6_tn (50 calls, 39.16 ms) | gemm_matmul (1307 calls, 608.45 ms); elementwise (4336 calls, 72.36 ms); copy_cat_index (1227 calls, 36.75 ms); conv (1140 calls, 20.46 ms); reduction (764 calls, 9.10 ms); softmax (224 calls, 5.40 ms) | 4935 / 452.50 |
| off_off | unrelated_prompt_cold | void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (256 calls, 260.67 ms); std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, (84 calls, 51.38 ms); void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (84 calls, 39.00 ms); void cutlass::Kernel2<cutlass_80_wmma_tensorop_f16_s161616gemm_f16_16x (168 calls, 35.21 ms); ampere_fp16_s1688gemm_fp16_256x64_ldg8_f2f_stages_32x1_tn (46 calls, 31.34 ms) | gemm_matmul (1369 calls, 553.72 ms); elementwise (4336 calls, 26.46 ms); copy_cat_index (1227 calls, 12.69 ms); reduction (764 calls, 4.69 ms); conv (1140 calls, 3.66 ms); other (449 calls, 1.86 ms) | 4963 / 389.89 |
| paged_only | repeated_prefix_cold | void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (256 calls, 259.96 ms); void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunc (1008 calls, 84.81 ms); std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, (84 calls, 51.34 ms); ampere_fp16_s16816gemm_fp16_64x128_ldg8_f2f_stages_32x6_tn (54 calls, 42.31 ms); void cutlass::Kernel2<cutlass_80_tensorop_f16_s16816gemm_relu_f16_256x (28 calls, 38.71 ms) | gemm_matmul (3100 calls, 615.48 ms); elementwise (6688 calls, 145.36 ms); conv (3268 calls, 38.07 ms); copy_cat_index (4083 calls, 34.21 ms); reduction (764 calls, 8.25 ms); softmax (224 calls, 3.60 ms) | 8532 / 534.11 |
| paged_only | repeated_prefix_suffix | void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (256 calls, 260.25 ms); void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunc (1120 calls, 101.96 ms); std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, (84 calls, 51.34 ms); ampere_fp16_s1688gemm_fp16_256x64_ldg8_f2f_stages_32x1_tn (100 calls, 47.39 ms); void cutlass::Kernel2<cutlass_80_tensorop_f16_s16816gemm_relu_f16_256x (29 calls, 42.27 ms) | gemm_matmul (3323 calls, 628.50 ms); elementwise (6968 calls, 172.95 ms); conv (3492 calls, 49.01 ms); copy_cat_index (4419 calls, 38.96 ms); reduction (764 calls, 9.16 ms); softmax (224 calls, 4.75 ms) | 8967 / 583.28 |
| paged_only | repeated_prefix_full | void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (256 calls, 260.24 ms); void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunc (1120 calls, 101.94 ms); std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, (84 calls, 51.34 ms); ampere_fp16_s1688gemm_fp16_256x64_ldg8_f2f_stages_32x1_tn (100 calls, 47.51 ms); void cutlass::Kernel2<cutlass_80_tensorop_f16_s16816gemm_relu_f16_256x (29 calls, 42.24 ms) | gemm_matmul (3323 calls, 628.99 ms); elementwise (6968 calls, 173.03 ms); conv (3492 calls, 49.12 ms); copy_cat_index (4419 calls, 38.97 ms); reduction (764 calls, 9.18 ms); softmax (224 calls, 4.76 ms) | 8967 / 583.54 |
| paged_only | unrelated_prompt_cold | void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (256 calls, 260.07 ms); std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, (84 calls, 51.32 ms); void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (84 calls, 38.90 ms); void cutlass::Kernel2<cutlass_80_wmma_tensorop_f16_s161616gemm_f16_16x (280 calls, 36.44 ms); ampere_fp16_s1688gemm_fp16_256x64_ldg8_f2f_stages_32x1_tn (46 calls, 31.37 ms) | gemm_matmul (2265 calls, 557.89 ms); elementwise (5568 calls, 48.77 ms); copy_cat_index (2739 calls, 16.72 ms); conv (2372 calls, 10.60 ms); reduction (764 calls, 4.70 ms); other (449 calls, 1.90 ms) | 6923 / 419.47 |
| radix_only | repeated_prefix_cold | void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (256 calls, 260.18 ms); std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, (84 calls, 51.37 ms); ampere_fp16_s16816gemm_fp16_64x128_ldg8_f2f_stages_32x6_tn (56 calls, 43.84 ms); void cutlass::Kernel2<cutlass_80_tensorop_f16_s16816gemm_relu_f16_256x (28 calls, 38.67 ms); void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (84 calls, 36.86 ms) | gemm_matmul (1308 calls, 600.58 ms); elementwise (4336 calls, 60.70 ms); copy_cat_index (1227 calls, 31.81 ms); conv (1140 calls, 15.33 ms); reduction (764 calls, 8.25 ms); softmax (224 calls, 4.08 ms) | 4920 / 425.83 |
| radix_only | repeated_prefix_suffix | void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (266 calls, 266.31 ms); void cutlass::Kernel2<cutlass_80_wmma_tensorop_f16_s161616gemm_f16_16x (120 calls, 71.11 ms); ampere_fp16_s16816gemm_fp16_64x64_sliced1x2_ldg8_f2f_stages_64x6_tn (130 calls, 55.32 ms); std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, (89 calls, 54.41 ms); void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (84 calls, 36.89 ms) | gemm_matmul (1305 calls, 536.45 ms); copy_cat_index (1274 calls, 32.42 ms); elementwise (4321 calls, 13.79 ms); reduction (759 calls, 3.53 ms); conv (1140 calls, 2.66 ms); other (428 calls, 1.59 ms) | 4929 / 383.01 |
| radix_only | repeated_prefix_full | void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (255 calls, 230.23 ms); std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, (84 calls, 51.39 ms); void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (84 calls, 36.89 ms); void cutlass::Kernel2<cutlass_80_wmma_tensorop_f16_s161616gemm_f16_16x (168 calls, 35.27 ms); void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_imp (168 calls, 13.97 ms) | gemm_matmul (927 calls, 365.65 ms); copy_cat_index (859 calls, 23.80 ms); elementwise (3147 calls, 8.87 ms); reduction (511 calls, 2.33 ms); conv (856 calls, 1.90 ms); other (252 calls, 0.97 ms) | 3820 / 339.64 |
| radix_only | unrelated_prompt_cold | void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (256 calls, 260.12 ms); std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, (84 calls, 51.35 ms); void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (84 calls, 39.01 ms); void cutlass::Kernel2<cutlass_80_wmma_tensorop_f16_s161616gemm_f16_16x (168 calls, 35.06 ms); ampere_fp16_s1688gemm_fp16_256x64_ldg8_f2f_stages_32x1_tn (46 calls, 31.39 ms) | gemm_matmul (1369 calls, 553.04 ms); elementwise (4336 calls, 26.48 ms); copy_cat_index (1227 calls, 12.68 ms); reduction (764 calls, 4.64 ms); conv (1140 calls, 3.67 ms); other (449 calls, 1.85 ms) | 4963 / 389.28 |
| paged_radix | repeated_prefix_cold | void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (256 calls, 260.17 ms); void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunc (1008 calls, 84.88 ms); std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, (84 calls, 51.37 ms); ampere_fp16_s16816gemm_fp16_64x128_ldg8_f2f_stages_32x6_tn (54 calls, 42.28 ms); void cutlass::Kernel2<cutlass_80_tensorop_f16_s16816gemm_relu_f16_256x (28 calls, 38.69 ms) | gemm_matmul (3100 calls, 615.72 ms); elementwise (6688 calls, 145.61 ms); conv (3268 calls, 37.70 ms); copy_cat_index (4083 calls, 34.17 ms); reduction (764 calls, 8.26 ms); softmax (224 calls, 3.58 ms) | 8532 / 534.59 |
| paged_radix | repeated_prefix_suffix | void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (266 calls, 266.38 ms); void cutlass::Kernel2<cutlass_80_wmma_tensorop_f16_s161616gemm_f16_16x (120 calls, 71.11 ms); ampere_fp16_s16816gemm_fp16_64x64_sliced1x2_ldg8_f2f_stages_64x6_tn (130 calls, 55.44 ms); std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, (89 calls, 54.39 ms); void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (84 calls, 38.43 ms) | gemm_matmul (3321 calls, 527.25 ms); copy_cat_index (3962 calls, 23.09 ms); elementwise (6953 calls, 17.11 ms); conv (3492 calls, 14.81 ms); reduction (759 calls, 3.60 ms); other (428 calls, 1.64 ms) | 8961 / 381.06 |
| paged_radix | repeated_prefix_full | void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (255 calls, 229.59 ms); std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, (84 calls, 51.32 ms); void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (84 calls, 38.30 ms); void cutlass::Kernel2<cutlass_80_wmma_tensorop_f16_s161616gemm_f16_16x (168 calls, 35.26 ms); void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_imp (1848 calls, 12.77 ms) | gemm_matmul (2439 calls, 358.75 ms); copy_cat_index (2455 calls, 16.50 ms); elementwise (4743 calls, 10.70 ms); conv (2620 calls, 10.36 ms); reduction (511 calls, 2.35 ms); other (252 calls, 1.00 ms) | 7012 / 334.72 |
| paged_radix | unrelated_prompt_cold | void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (256 calls, 260.15 ms); std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, (84 calls, 51.34 ms); void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 1 (84 calls, 38.93 ms); void cutlass::Kernel2<cutlass_80_wmma_tensorop_f16_s161616gemm_f16_16x (280 calls, 36.48 ms); ampere_fp16_s1688gemm_fp16_256x64_ldg8_f2f_stages_32x1_tn (46 calls, 31.40 ms) | gemm_matmul (2265 calls, 558.11 ms); elementwise (5568 calls, 48.84 ms); copy_cat_index (2739 calls, 16.77 ms); conv (2372 calls, 10.66 ms); reduction (764 calls, 4.75 ms); other (449 calls, 1.91 ms) | 6923 / 419.66 |

**Method-level CPU self time vs correlated GPU kernel time (whole trace):**

GPU attribution assigns each CUDA kernel to the innermost containing instrumented-method launch annotation; nested methods own their direct launches (for example, kernels launched inside `attention.dense_causal_attention` are not double-counted on an outer `attention.cached_attention`), and `(none)` holds model kernels launched outside instrumented cache methods.

| Mode | Scenario | Methods (CPU self / GPU kernels / GPU ms) |
| --- | --- | --- |
| off_off | repeated_prefix_cold | (model kernels outside instrumented methods) (CPU self — ms, GPU 673.92 ms/8384 kernels); attention.dense_causal_attention (CPU self 42.35 ms, GPU 28.60 ms/672 kernels); attention._repeat_kv (CPU self 7.68 ms, GPU 15.23 ms/224 kernels); ContiguousKVCache.update (CPU self 3.63 ms, GPU 5.63 ms/168 kernels); ContiguousKVCache.release (CPU self 0.07 ms, GPU — ms/0 kernels); attention.cached_attention (CPU self 3.31 ms, GPU — ms/0 kernels); state.release_state (CPU self 0.02 ms, GPU — ms/0 kernels) |
| off_off | unrelated_prompt_cold | (model kernels outside instrumented methods) (CPU self — ms, GPU 590.14 ms/8445 kernels); attention.dense_causal_attention (CPU self 29.90 ms, GPU 7.18 ms/672 kernels); attention._repeat_kv (CPU self 9.23 ms, GPU 3.76 ms/224 kernels); ContiguousKVCache.update (CPU self 4.17 ms, GPU 2.85 ms/168 kernels); ContiguousKVCache.release (CPU self 0.07 ms, GPU — ms/0 kernels); attention.cached_attention (CPU self 3.82 ms, GPU — ms/0 kernels); state.release_state (CPU self 0.01 ms, GPU — ms/0 kernels) |
| paged_only | repeated_prefix_cold | (model kernels outside instrumented methods) (CPU self — ms, GPU 674.47 ms/8384 kernels); PagedKVCache.attend (CPU self 285.03 ms, GPU 154.16 ms/7504 kernels); paged._expand_kv_heads (CPU self 55.76 ms, GPU 14.94 ms/2016 kernels); PagedKVCache._append_layer (CPU self 18.82 ms, GPU 3.62 ms/672 kernels); PagedBlockManager.allocate (CPU self 0.10 ms, GPU — ms/0 kernels); PagedBlockManager.get (CPU self 10.37 ms, GPU — ms/0 kernels); PagedBlockManager.record_append (CPU self 0.64 ms, GPU — ms/0 kernels); PagedBlockManager.refcount (CPU self 2.87 ms, GPU — ms/0 kernels) |
| paged_only | unrelated_prompt_cold | (model kernels outside instrumented methods) (CPU self — ms, GPU 589.57 ms/8445 kernels); PagedKVCache.attend (CPU self 134.51 ms, GPU 42.59 ms/4368 kernels); paged._expand_kv_heads (CPU self 35.17 ms, GPU 7.07 ms/1120 kernels); PagedKVCache._append_layer (CPU self 14.03 ms, GPU 2.04 ms/448 kernels); PagedBlockManager.allocate (CPU self 0.06 ms, GPU — ms/0 kernels); PagedBlockManager.get (CPU self 6.68 ms, GPU — ms/0 kernels); PagedBlockManager.record_append (CPU self 0.65 ms, GPU — ms/0 kernels); PagedBlockManager.refcount (CPU self 2.06 ms, GPU — ms/0 kernels) |
| radix_only | repeated_prefix_cold | (model kernels outside instrumented methods) (CPU self — ms, GPU 673.67 ms/8384 kernels); attention.dense_causal_attention (CPU self 53.98 ms, GPU 28.62 ms/672 kernels); attention._repeat_kv (CPU self 16.29 ms, GPU 15.05 ms/224 kernels); ContiguousKVCache.update (CPU self 4.77 ms, GPU 5.60 ms/168 kernels); CacheRuntime.insert_prefix (CPU self 0.04 ms, GPU — ms/0 kernels); CacheRuntime.lookup_prefix (CPU self 0.03 ms, GPU — ms/0 kernels); ContiguousKVCache.release (CPU self 0.09 ms, GPU — ms/0 kernels); ContiguousKVCache.snapshot (CPU self 0.04 ms, GPU — ms/0 kernels) |
| radix_only | repeated_prefix_suffix | (model kernels outside instrumented methods) (CPU self — ms, GPU 545.71 ms/8331 kernels); attention._repeat_kv (CPU self 18.52 ms, GPU 18.31 ms/224 kernels); attention.dense_causal_attention (CPU self 31.97 ms, GPU 17.74 ms/672 kernels); ContiguousKVCache.update (CPU self 5.50 ms, GPU 9.16 ms/224 kernels); CacheRuntime.insert_prefix (CPU self 0.04 ms, GPU — ms/0 kernels); CacheRuntime.lookup_prefix (CPU self 0.02 ms, GPU — ms/0 kernels); CacheRuntime.release_match (CPU self 0.01 ms, GPU — ms/0 kernels); ContiguousCacheSnapshot.restore (CPU self 0.01 ms, GPU — ms/0 kernels) |
| radix_only | repeated_prefix_full | (model kernels outside instrumented methods) (CPU self — ms, GPU 371.44 ms/5964 kernels); attention._repeat_kv (CPU self 7.17 ms, GPU 13.97 ms/168 kernels); attention.dense_causal_attention (CPU self 19.17 ms, GPU 11.96 ms/420 kernels); ContiguousKVCache.update (CPU self 4.11 ms, GPU 6.50 ms/168 kernels); CacheRuntime.lookup_prefix (CPU self 0.02 ms, GPU — ms/0 kernels); CacheRuntime.release_match (CPU self 0.01 ms, GPU — ms/0 kernels); ContiguousCacheSnapshot.restore (CPU self 0.01 ms, GPU — ms/0 kernels); ContiguousKVCache.release (CPU self 0.10 ms, GPU — ms/0 kernels) |
| radix_only | unrelated_prompt_cold | (model kernels outside instrumented methods) (CPU self — ms, GPU 589.53 ms/8445 kernels); attention.dense_causal_attention (CPU self 31.47 ms, GPU 7.04 ms/672 kernels); attention._repeat_kv (CPU self 9.88 ms, GPU 3.76 ms/224 kernels); ContiguousKVCache.update (CPU self 4.39 ms, GPU 2.84 ms/168 kernels); CacheRuntime.insert_prefix (CPU self 0.04 ms, GPU — ms/0 kernels); CacheRuntime.lookup_prefix (CPU self 0.02 ms, GPU — ms/0 kernels); ContiguousKVCache.release (CPU self 0.08 ms, GPU — ms/0 kernels); ContiguousKVCache.snapshot (CPU self 0.03 ms, GPU — ms/0 kernels) |
| paged_radix | repeated_prefix_cold | (model kernels outside instrumented methods) (CPU self — ms, GPU 674.81 ms/8384 kernels); PagedKVCache.attend (CPU self 286.27 ms, GPU 153.90 ms/7504 kernels); paged._expand_kv_heads (CPU self 53.16 ms, GPU 14.90 ms/2016 kernels); PagedKVCache._append_layer (CPU self 18.56 ms, GPU 3.65 ms/672 kernels); CacheRuntime.insert_prefix (CPU self 0.04 ms, GPU — ms/0 kernels); CacheRuntime.lookup_prefix (CPU self 0.02 ms, GPU — ms/0 kernels); PagedBlockManager.allocate (CPU self 0.07 ms, GPU — ms/0 kernels); PagedBlockManager.get (CPU self 10.31 ms, GPU — ms/0 kernels) |
| paged_radix | repeated_prefix_suffix | (model kernels outside instrumented methods) (CPU self — ms, GPU 547.14 ms/8331 kernels); PagedKVCache.attend (CPU self 231.48 ms, GPU 23.72 ms/8288 kernels); paged._expand_kv_heads (CPU self 62.61 ms, GPU 16.39 ms/2240 kernels); PagedKVCache._append_layer (CPU self 9.36 ms, GPU 0.71 ms/280 kernels); CacheRuntime.insert_prefix (CPU self 0.03 ms, GPU — ms/0 kernels); CacheRuntime.lookup_prefix (CPU self 0.01 ms, GPU — ms/0 kernels); CacheRuntime.release_match (CPU self 0.01 ms, GPU — ms/0 kernels); PagedBlockManager.allocate (CPU self 0.02 ms, GPU — ms/0 kernels) |
| paged_radix | repeated_prefix_full | (model kernels outside instrumented methods) (CPU self — ms, GPU 372.06 ms/5964 kernels); PagedKVCache.attend (CPU self 160.02 ms, GPU 15.15 ms/5376 kernels); paged._expand_kv_heads (CPU self 49.28 ms, GPU 12.37 ms/1680 kernels); PagedKVCache._append_layer (CPU self 6.23 ms, GPU 0.40 ms/168 kernels); CacheRuntime.lookup_prefix (CPU self 0.01 ms, GPU — ms/0 kernels); CacheRuntime.release_match (CPU self 0.01 ms, GPU — ms/0 kernels); PagedBlockManager.allocate (CPU self 0.01 ms, GPU — ms/0 kernels); PagedBlockManager.get (CPU self 7.18 ms, GPU — ms/0 kernels) |
| paged_radix | unrelated_prompt_cold | (model kernels outside instrumented methods) (CPU self — ms, GPU 589.81 ms/8445 kernels); PagedKVCache.attend (CPU self 137.32 ms, GPU 42.75 ms/4368 kernels); paged._expand_kv_heads (CPU self 33.55 ms, GPU 7.08 ms/1120 kernels); PagedKVCache._append_layer (CPU self 14.64 ms, GPU 2.07 ms/448 kernels); CacheRuntime.insert_prefix (CPU self 0.03 ms, GPU — ms/0 kernels); CacheRuntime.lookup_prefix (CPU self 0.02 ms, GPU — ms/0 kernels); PagedBlockManager.allocate (CPU self 0.05 ms, GPU — ms/0 kernels); PagedBlockManager.get (CPU self 7.05 ms, GPU — ms/0 kernels) |

**Top PyTorch CPU operators in `repeated_prefix_cold` (whole trace):**

| Mode | Top CPU operators |
| --- | --- |
| off_off | aten::is_nonzero (224 calls, 428.86 ms); aten::item (228 calls, 428.81 ms); aten::_local_scalar_dense (228 calls, 428.56 ms); aten::to (1918 calls, 143.61 ms); aten::_to_copy (1153 calls, 142.74 ms); aten::copy_ (1605 calls, 141.39 ms); aten::matmul (1208 calls, 59.67 ms); aten::linear (984 calls, 45.50 ms) |
| paged_only | aten::is_nonzero (224 calls, 327.61 ms); aten::item (228 calls, 327.50 ms); aten::_local_scalar_dense (228 calls, 327.16 ms); aten::matmul (3000 calls, 177.71 ms); aten::copy_ (6421 calls, 174.44 ms); aten::to (4046 calls, 167.58 ms); aten::_to_copy (3281 calls, 165.61 ms); aten::bmm (2016 calls, 119.13 ms) |

#### Nsight Systems captures (4 output tokens = 3 decode calls)

Target-scenario NVTX ranges: `host range` is the CPU NVTX annotation interval (synchronization happens after range pop in the harness, so GPU execution can extend beyond host range); `projected GPU` and `GPU ops` come from `nvtx_gpu_proj_sum` / `nvtx_kern_sum` and represent GPU kernel time attributed to each range. Whole-process API/kernel tables cover warmup, seeds, and target runs in that nsys cell.

| Mode | Scenario | PREFILL host range ms | PREFILL projected GPU ms | PREFILL GPU ops | DECODE host range ms | DECODE projected GPU ms | DECODE GPU ops |
| --- | --- | --- | --- | --- | --- | --- | --- |
| off_off | repeated_prefix_cold | 365.72 | 397.38 | 2932 | 436.25 | 436.17 | 7236 |
| off_off | repeated_prefix_suffix | 331.20 | 364.29 | 2952 | 430.65 | 430.59 | 7236 |
| off_off | repeated_prefix_full | 331.89 | 364.67 | 2952 | 436.01 | 435.96 | 7236 |
| off_off | unrelated_prompt_cold | 217.02 | 249.19 | 2965 | 404.28 | 404.22 | 7236 |
| paged_only | repeated_prefix_cold | 588.20 | 620.39 | 6544 | 482.18 | 482.08 | 13200 |
| paged_only | repeated_prefix_suffix | 499.59 | 532.23 | 6984 | 566.42 | 566.34 | 13872 |
| paged_only | repeated_prefix_full | 491.51 | 524.41 | 6984 | 473.60 | 473.54 | 13872 |
| paged_only | unrelated_prompt_cold | 263.76 | 295.81 | 4897 | 453.50 | 453.42 | 10512 |
| radix_only | repeated_prefix_cold | 374.67 | 405.89 | 2933 | 447.67 | 447.57 | 7236 |
| radix_only | repeated_prefix_suffix | 176.19 | 207.64 | 2895 | 481.86 | 481.78 | 7236 |
| radix_only | repeated_prefix_full | — | — | — | 431.71 | 431.64 | 7236 |
| radix_only | unrelated_prompt_cold | 203.98 | 235.91 | 2966 | 406.61 | 406.54 | 7236 |
| paged_radix | repeated_prefix_cold | 514.78 | 546.79 | 6545 | 636.89 | 636.82 | 13256 |
| paged_radix | repeated_prefix_suffix | 177.86 | 209.53 | 6479 | 459.73 | 459.67 | 13928 |
| paged_radix | repeated_prefix_full | — | — | — | 453.80 | 453.75 | 13928 |
| paged_radix | unrelated_prompt_cold | 239.92 | 271.95 | 4898 | 414.94 | 414.88 | 10568 |

| Mode | Nsys report | Launch API calls | Launch API CPU ms | Sync calls | Sync CPU ms | Memcpy calls | Memset calls | Kernel instances | Kernel GPU ms | Float32-named calls / ms | Top CUDA APIs | Kernel categories | Top kernels |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| off_off | nsys/huihui-moe/off_off/report.nsys-rep | 43312 | 168.60 | 1771 | 2832.20 | 2598 | 773 | 43312 | 3512.80 | 21816 / 1920.28 | cudaStreamSynchronize (1740 calls, 2634.85 ms); cudaDeviceSynchronize (31 calls, 197.35 ms); cudaLaunchKernel (41430 calls, 157.28 ms) | gemm_matmul (6052 calls, 2852.00 ms); elementwise (19722 calls, 346.67 ms); copy_cat_index (5646 calls, 142.54 ms); conv (5130 calls, 92.28 ms); reduction (3564 calls, 43.75 ms) | void gemv2T_kernel_val<int, int, __half, __half, __half, flo (1026 calls, 1102.00 ms); ampere_fp16_s1688gemm_fp16_256x64_ldg8_f2f_stages_32x1_tn (502 calls, 238.90 ms); ampere_fp16_s16816gemm_fp16_64x128_ldg8_f2f_stages_32x6_tn (294 calls, 222.73 ms) |
| paged_only | nsys/huihui-moe/paged_only/report.nsys-rep | 84752 | 409.07 | 1771 | 2581.57 | 4418 | 1277 | 84752 | 4262.50 | 37048 / 2568.86 | cudaStreamSynchronize (1740 calls, 2384.80 ms); cudaLaunchKernel (81750 calls, 386.73 ms); cudaDeviceSynchronize (31 calls, 196.77 ms) | gemm_matmul (13724 calls, 2961.19 ms); elementwise (30530 calls, 838.00 ms); conv (14314 calls, 214.96 ms); copy_cat_index (19422 calls, 171.31 ms); reduction (3564 calls, 44.27 ms) | void gemv2T_kernel_val<int, int, __half, __half, __half, flo (1026 calls, 1100.88 ms); void at::native::vectorized_elementwise_kernel<(int)4, at::n (4340 calls, 495.06 ms); ampere_fp16_s1688gemm_fp16_256x64_ldg8_f2f_stages_32x1_tn (506 calls, 241.78 ms) |
| radix_only | nsys/huihui-moe/radix_only/report.nsys-rep | 40589 | 205.57 | 1654 | 2190.94 | 2458 | 631 | 40589 | 2999.10 | 20697 / 1738.48 | cudaStreamSynchronize (1623 calls, 2028.93 ms); cudaLaunchKernel (38851 calls, 192.64 ms); cudaDeviceSynchronize (31 calls, 162.00 ms) | gemm_matmul (5670 calls, 2537.23 ms); elementwise (18518 calls, 225.41 ms); copy_cat_index (5325 calls, 125.37 ms); conv (4846 calls, 55.90 ms); reduction (3306 calls, 31.39 ms) | void gemv2T_kernel_val<int, int, __half, __half, __half, flo (1035 calls, 1077.84 ms); std::enable_if<!T7, void>::type internal::gemvx::kernel<int, (341 calls, 208.49 ms); void gemv2T_kernel_val<int, int, __half, __half, __half, flo (336 calls, 149.66 ms) |
| paged_radix | nsys/huihui-moe/paged_radix/report.nsys-rep | 77801 | 285.04 | 1654 | 2327.28 | 4278 | 1107 | 77801 | 3439.08 | 35089 / 2120.13 | cudaStreamSynchronize (1623 calls, 2164.31 ms); cudaLaunchKernel (75167 calls, 272.14 ms); cudaDeviceSynchronize (31 calls, 162.97 ms) | gemm_matmul (12838 calls, 2588.93 ms); elementwise (28290 calls, 520.71 ms); conv (13442 calls, 142.47 ms); copy_cat_index (17001 calls, 133.28 ms); reduction (3306 calls, 31.73 ms) | void gemv2T_kernel_val<int, int, __half, __half, __half, flo (1035 calls, 1077.55 ms); void at::native::vectorized_elementwise_kernel<(int)4, at::n (4060 calls, 294.02 ms); std::enable_if<!T7, void>::type internal::gemvx::kernel<int, (341 calls, 208.61 ms) |

#### GPU telemetry by mode (timing-phase worker where available)

| Mode | P-states | Throttle reasons | SM clock MHz mean (min–max) | Mem clock MHz mean (min–max) | Power W mean | Temp °C mean | GPU util % mean | Samples |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| off_off | {'P5': 166, 'P8': 13} | {'SW_POWER_CAP': 179, 'SW_THERMAL_SLOWDOWN': 177, 'UNKNOWN_0x400': 154} | 1621 (210–1747) | 751 (375–780) | 17.42 | 58.7 | 91.5 | 179 |
| paged_only | {'P5': 183, 'P8': 4} | {'SW_POWER_CAP': 187, 'SW_THERMAL_SLOWDOWN': 155, 'UNKNOWN_0x400': 182} | 1714 (210–1747) | 771 (375–780) | 18.16 | 59.7 | 91.8 | 187 |
| radix_only | {'P5': 160} | {'SW_POWER_CAP': 160, 'UNKNOWN_0x400': 160, 'SW_THERMAL_SLOWDOWN': 43} | 1747 (1747–1747) | 780 (780–780) | 18.61 | 59.9 | 94.2 | 160 |
| paged_radix | {'P5': 177} | {'SW_POWER_CAP': 177, 'UNKNOWN_0x400': 177, 'SW_THERMAL_SLOWDOWN': 132} | 1747 (1747–1747) | 780 (780–780) | 18.29 | 59.6 | 89.2 | 177 |

#### Top three bottlenecks (ranked by measured evidence)

Ranking method: Candidates ranked by measured CPU/GPU attributable milliseconds for a full 32-token request where available; allocation churn is reported as event counts/bytes context only (not scored), and GPU memcpy/memset time is scaled from trace decode steps to timing decode steps.

| Rank | Bottleneck | Score ms | Score basis |
| --- | --- | --- | --- |
| 1 | PagedKVCache.attend per-block Python/operator dispatch loop | 1050.92 | mean PagedKVCache.attend inclusive CPU time per target request across scenarios (instrumented 32-output-token runs; self excludes only nested instrumented ranges); trace launch/annotation deltas are corroborating evidence |
| 2 | Per-block attention GPU kernels, casts and FP32 accumulation | 161.50 | trace GPU-kernel delta (paged_only - off_off) for cold scenarios, decode delta scaled from trace output-token count to timing output-token count plus unscaled prefill delta |
| 3 | Paged KV append/_append_layer block-slice writes and block-table management | 43.77 | mean PagedKVCache._append_layer inclusive CPU time per target request across scenarios (instrumented run) |

**#1 — PagedKVCache.attend per-block Python/operator dispatch loop** (score: 1050.92 ms)

- PagedKVCache.attend consumes 1050.92 ms mean CPU time per target request across the four scenarios (self 827.39 ms; 896 calls mean).
- paged._expand_kv_heads adds 176.51 ms mean CPU self time; it is called inside every per-block attend iteration.
- In repeated_prefix_cold trace, decode launches 12513 CUDA launch events vs 6717 for contiguous (delta 5796).

<details><summary>Candidate evidence JSON</summary>

```json
{
  "attend_calls_in_decode": 868,
  "attend_calls_per_decode_step": 28.0,
  "attend_mean_calls": 896,
  "attend_mean_inclusive_ms": 1050.925,
  "attend_mean_self_ms": 827.392,
  "attend_per_scenario": {
    "repeated_prefix_cold": {
      "calls": 896,
      "dense_attention_calls": 0,
      "dense_attention_ms": 0.0,
      "expand_calls": 17360,
      "expand_self_ms": 182.921,
      "inclusive_ms": 1155.061,
      "self_ms": 924.63
    },
    "repeated_prefix_full": {
      "calls": 896,
      "dense_attention_calls": 0,
      "dense_attention_ms": 0.0,
      "expand_calls": 18928,
      "expand_self_ms": 184.764,
      "inclusive_ms": 1056.008,
      "self_ms": 825.901
    },
    "repeated_prefix_suffix": {
      "calls": 896,
      "dense_attention_calls": 0,
      "dense_attention_ms": 0.0,
      "expand_calls": 18928,
      "expand_self_ms": 229.35,
      "inclusive_ms": 1301.214,
      "self_ms": 1017.592
    },
    "unrelated_prompt_cold": {
      "calls": 896,
      "dense_attention_calls": 0,
      "dense_attention_ms": 0.0,
      "expand_calls": 10304,
      "expand_self_ms": 109.012,
      "inclusive_ms": 691.416,
      "self_ms": 541.444
    }
  },
  "attend_repeated_prefix_cold_method": {
    "calls": 896,
    "inclusive_ms": 1155.061,
    "self_ms": 924.63
  },
  "cold_trace_cpu_and_launch_deltas": {
    "repeated_prefix_cold": {
      "decode_host_annotation_delta_ms": 54.465,
      "decode_host_annotation_ms_contiguous": 424.016,
      "decode_host_annotation_ms_paged": 478.481,
      "decode_launch_event_delta": 5796,
      "decode_launch_events_contiguous": 6717,
      "decode_launch_events_paged": 12513,
      "decode_runtime_cpu_ms_contiguous": 321.551,
      "decode_runtime_cpu_ms_paged": 218.724,
      "prefill_launch_events_contiguous": 2728,
      "prefill_launch_events_paged": 6060
    },
    "unrelated_prompt_cold": {
      "decode_host_annotation_delta_ms": 43.657,
      "decode_host_annotation_ms_contiguous": 408.234,
      "decode_host_annotation_ms_paged": 451.891,
      "decode_launch_event_delta": 3108,
      "decode_launch_events_contiguous": 6717,
      "decode_launch_events_paged": 9825,
      "decode_runtime_cpu_ms_contiguous": 285.512,
      "decode_runtime_cpu_ms_paged": 250.276,
      "prefill_launch_events_contiguous": 2789,
      "prefill_launch_events_paged": 4553
    }
  },
  "decode_steps": 31.0,
  "expand_kv_heads_mean_self_ms": 176.512
}
```
</details>

**#2 — Per-block attention GPU kernels, casts and FP32 accumulation** (score: 161.50 ms)

- Repeated-prefix-cold trace decode GPU kernel time is 396.3 ms for paged_only vs 398.987 ms for off_off over 3 decode steps (12513 vs 6717 kernels).
- Scaled full-request GPU-kernel delta across cold scenarios totals 161.50 ms (heuristic projection). Prefill delta is 450.833 - 324.351 ms for repeated_prefix_cold.
- Trace method GPU attribution (innermost annotated method; `(model kernels outside instrumented methods)` covers model ops outside instrumented cache methods) for paged_only decode highlights [{'label': '(model kernels outside instrumented methods)', 'gpu_kernels': 8384, 'gpu_kernel_ms': 674.469, 'cpu_calls': 0, 'cpu_self_ms': None}, {'label': 'PagedKVCache.attend', 'gpu_kernels': 7504, 'gpu_kernel_ms': 154.157, 'cpu_calls': 112, 'cpu_self_ms': 285.032}, {'label': 'paged._expand_kv_heads', 'gpu_kernels': 2016, 'gpu_kernel_ms': 14.937, 'cpu_calls': 2016, 'cpu_self_ms': 55.763}].

<details><summary>Candidate evidence JSON</summary>

```json
{
  "cold_trace_kernel_deltas": {
    "repeated_prefix_cold": {
      "decode_kernel_count_contiguous": 6717,
      "decode_kernel_count_paged": 12513,
      "decode_kernel_gpu_delta_ms": -2.687,
      "decode_kernel_gpu_ms_contiguous": 398.987,
      "decode_kernel_gpu_ms_paged": 396.3,
      "prefill_kernel_gpu_delta_ms": 126.482,
      "prefill_kernel_gpu_ms_contiguous": 324.351,
      "prefill_kernel_gpu_ms_paged": 450.833,
      "scaled_full_request_delta_ms": 98.716,
      "timing_decode_steps": 31.0,
      "trace_decode_steps": 3.0
    },
    "unrelated_prompt_cold": {
      "decode_kernel_count_contiguous": 6717,
      "decode_kernel_count_paged": 9825,
      "decode_kernel_gpu_delta_ms": 2.725,
      "decode_kernel_gpu_ms_contiguous": 380.482,
      "decode_kernel_gpu_ms_paged": 383.207,
      "prefill_kernel_gpu_delta_ms": 34.624,
      "prefill_kernel_gpu_ms_contiguous": 223.394,
      "prefill_kernel_gpu_ms_paged": 258.018,
      "scaled_full_request_delta_ms": 62.782,
      "timing_decode_steps": 31.0,
      "trace_decode_steps": 3.0
    }
  },
  "nsys_decode_kernel_gpu_comparison": {
    "repeated_prefix_cold": {
      "decode_nvtx_kernel_gpu_ms_contiguous": 398.465,
      "decode_nvtx_kernel_gpu_ms_paged": 396.37,
      "decode_nvtx_kernel_instances_contiguous": 6717,
      "decode_nvtx_kernel_instances_paged": 12513
    },
    "unrelated_prompt_cold": {
      "decode_nvtx_kernel_gpu_ms_contiguous": 379.956,
      "decode_nvtx_kernel_gpu_ms_paged": 383.272,
      "decode_nvtx_kernel_instances_contiguous": 6717,
      "decode_nvtx_kernel_instances_paged": 9825
    }
  },
  "paged_only_repeated_prefix_cold_decode_method_gpu": [
    {
      "cpu_calls": 0,
      "cpu_self_ms": null,
      "gpu_kernel_ms": 674.469,
      "gpu_kernels": 8384,
      "label": "(model kernels outside instrumented methods)"
    },
    {
      "cpu_calls": 112,
      "cpu_self_ms": 285.032,
      "gpu_kernel_ms": 154.157,
      "gpu_kernels": 7504,
      "label": "PagedKVCache.attend"
    },
    {
      "cpu_calls": 2016,
      "cpu_self_ms": 55.763,
      "gpu_kernel_ms": 14.937,
      "gpu_kernels": 2016,
      "label": "paged._expand_kv_heads"
    },
    {
      "cpu_calls": 112,
      "cpu_self_ms": 18.821,
      "gpu_kernel_ms": 3.617,
      "gpu_kernels": 672,
      "label": "PagedKVCache._append_layer"
    }
  ],
  "paged_only_repeated_prefix_cold_whole_trace_float32_named": {
    "calls": 8532,
    "gpu_ms": 534.112
  },
  "paged_only_repeated_prefix_cold_whole_trace_kernel_categories": [
    {
      "avg_ms": 0.1985,
      "calls": 3100,
      "max_ms": 30.366,
      "name": "gemm_matmul",
      "total_ms": 615.481
    },
    {
      "avg_ms": 0.0217,
      "calls": 6688,
      "max_ms": 0.348,
      "name": "elementwise",
      "total_ms": 145.356
    },
    {
      "avg_ms": 0.0116,
      "calls": 3268,
      "max_ms": 0.149,
      "name": "conv",
      "total_ms": 38.067
    },
    {
      "avg_ms": 0.0084,
      "calls": 4083,
      "max_ms": 0.13,
      "name": "copy_cat_index",
      "total_ms": 34.209
    },
    {
      "avg_ms": 0.0108,
      "calls": 764,
      "max_ms": 0.128,
      "name": "reduction",
      "total_ms": 8.249
    },
    {
      "avg_ms": 0.0161,
      "calls": 224,
      "max_ms": 0.12,
      "name": "softmax",
      "total_ms": 3.597
    },
    {
      "avg_ms": 0.005,
      "calls": 449,
      "max_ms": 0.045,
      "name": "other",
      "total_ms": 2.223
    }
  ],
  "paged_only_repeated_prefix_cold_whole_trace_top_kernels": [
    {
      "avg_ms": 1.0155,
      "calls": 256,
      "max_ms": 30.366,
      "name": "void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 16, 4, 4, false, false, cublasGemvParamsEx<int, cublasGemvTensorStridedBatched<__half const>, cublasGemvTensorStridedBatched<__half const>, cublasGemvTensorStridedBatched<__half>, float> >(cublasGemvParamsEx<int, cublasGemvTensorStridedBatched<__half const>, cublasGemvTensorStridedBatched<__half const>, cublasGemvTensorStridedBatched<__half>, float>, float, float)",
      "total_ms": 259.958
    },
    {
      "avg_ms": 0.0841,
      "calls": 1008,
      "max_ms": 0.348,
      "name": "void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<float>, std::array<char*, 3ul>, false>(int, at::native::CUDAFunctor_add<float>, std::array<char*, 3ul>)",
      "total_ms": 84.808
    },
    {
      "avg_ms": 0.6112,
      "calls": 84,
      "max_ms": 0.615,
      "name": "std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, __half, __half, __half, float, false, true, true, false, 7, false, cublasGemvParamsEx<int, cublasGemvTensorStridedBatched<__half const>, cublasGemvTensorStridedBatched<__half const>, cublasGemvTensorStridedBatched<__half>, float> >(cublasGemvParamsEx<int, cublasGemvTensorStridedBatched<__half const>, cublasGemvTensorStridedBatched<__half const>, cublasGemvTensorStridedBatched<__half>, float>)",
      "total_ms": 51.339
    },
    {
      "avg_ms": 0.7835,
      "calls": 54,
      "max_ms": 0.831,
      "name": "ampere_fp16_s16816gemm_fp16_64x128_ldg8_f2f_stages_32x6_tn",
      "total_ms": 42.311
    },
    {
      "avg_ms": 1.3824,
      "calls": 28,
      "max_ms": 1.419,
      "name": "void cutlass::Kernel2<cutlass_80_tensorop_f16_s16816gemm_relu_f16_256x64_32x4_tn_align8>(cutlass_80_tensorop_f16_s16816gemm_relu_f16_256x64_32x4_tn_align8::Params)",
      "total_ms": 38.707
    },
    {
      "avg_ms": 0.4585,
      "calls": 84,
      "max_ms": 0.468,
      "name": "void gemv2T_kernel_val<int, int, __half, __half, __half, float, 128, 16, 2, 4, false, false, cublasGemvParamsEx<int, cublasGemvTensorStridedBatched<__half const>, cublasGemvTensorStridedBatched<__half const>, cublasGemvTensorStridedBatched<__half>, float> >(cublasGemvParamsEx<int, cublasGemvTensorStridedBatched<__half const>, cublasGemvTensorStridedBatched<__half const>, cublasGemvTensorStridedBatched<__half>, float>, float, float)",
      "total_ms": 38.515
    },
    {
      "avg_ms": 0.0979,
      "calls": 392,
      "max_ms": 0.222,
      "name": "void cutlass::Kernel2<cutlass_80_wmma_tensorop_f16_s161616gemm_f16_16x16_128x1_tn_align8>(cutlass_80_wmma_tensorop_f16_s161616gemm_f16_16x16_128x1_tn_align8::Params)",
      "total_ms": 38.362
    },
    {
      "avg_ms": 0.693,
      "calls": 49,
      "max_ms": 1.092,
      "name": "ampere_fp16_s16816gemm_fp16_128x64_ldg8_f2f_stages_32x6_tn",
      "total_ms": 33.956
    }
  ]
}
```
</details>

**#3 — Paged KV append/_append_layer block-slice writes and block-table management** (score: 43.77 ms)

- PagedKVCache._append_layer consumes 43.77 ms mean CPU time per request (self 37.18 ms), including block allocation/COW checks and slice writes.
- In repeated_prefix_cold it is called 896 times and takes 44.08 ms.

<details><summary>Candidate evidence JSON</summary>

```json
{
  "append_mean_inclusive_ms": 43.771,
  "append_mean_self_ms": 37.185,
  "append_per_scenario": {
    "repeated_prefix_cold": {
      "calls": 896,
      "inclusive_ms": 44.083,
      "self_ms": 37.446
    },
    "repeated_prefix_full": {
      "calls": 896,
      "inclusive_ms": 41.954,
      "self_ms": 35.704
    },
    "repeated_prefix_suffix": {
      "calls": 896,
      "inclusive_ms": 49.928,
      "self_ms": 42.438
    },
    "unrelated_prompt_cold": {
      "calls": 896,
      "inclusive_ms": 39.12,
      "self_ms": 33.152
    }
  },
  "trace_method_attribution_repeated_prefix_cold": {
    "PagedBlockManager.allocate": {
      "by_phase": {},
      "cpu_calls": 9,
      "cpu_inclusive_ms": 0.097,
      "cpu_max_ms": 0.045,
      "cpu_self_ms": 0.097,
      "gpu_annotation_count": 0,
      "gpu_annotation_sum_ms": null,
      "gpu_kernel_ms": null,
      "gpu_kernels": 0
    },
    "PagedBlockManager.get": {
      "by_phase": {},
      "cpu_calls": 1671,
      "cpu_inclusive_ms": 10.368,
      "cpu_max_ms": 0.041,
      "cpu_self_ms": 10.368,
      "gpu_annotation_count": 0,
      "gpu_annotation_sum_ms": null,
      "gpu_kernel_ms": null,
      "gpu_kernels": 0
    },
    "PagedBlockManager.record_append": {
      "by_phase": {},
      "cpu_calls": 112,
      "cpu_inclusive_ms": 0.638,
      "cpu_max_ms": 0.014,
      "cpu_self_ms": 0.638,
      "gpu_annotation_count": 0,
      "gpu_annotation_sum_ms": null,
      "gpu_kernel_ms": null,
      "gpu_kernels": 0
    },
    "PagedBlockManager.refcount": {
      "by_phase": {},
      "cpu_calls": 327,
      "cpu_inclusive_ms": 5.135,
      "cpu_max_ms": 0.055,
      "cpu_self_ms": 2.869,
      "gpu_annotation_count": 0,
      "gpu_annotation_sum_ms": null,
      "gpu_kernel_ms": null,
      "gpu_kernels": 0
    },
    "PagedBlockManager.release": {
      "by_phase": {},
      "cpu_calls": 9,
      "cpu_inclusive_ms": 0.628,
      "cpu_max_ms": 0.119,
      "cpu_self_ms": 0.628,
      "gpu_annotation_count": 0,
      "gpu_annotation_sum_ms": null,
      "gpu_kernel_ms": null,
      "gpu_kernels": 0
    },
    "PagedKVCache._append_layer": {
      "by_phase": {
        "DECODE": {
          "gpu_kernel_ms": 0.394,
          "gpu_kernels": 168
        },
        "PREFILL": {
          "gpu_kernel_ms": 3.223,
          "gpu_kernels": 504
        }
      },
      "cpu_calls": 112,
      "cpu_inclusive_ms": 25.845,
      "cpu_max_ms": 0.98,
      "cpu_self_ms": 18.821,
      "gpu_annotation_count": 112,
      "gpu_annotation_sum_ms": 4.001,
      "gpu_kernel_ms": 3.617,
      "gpu_kernels": 672
    }
  }
}
```
</details>

| Rank | Other measured candidate | Score ms |
| --- | --- | --- |
| 4 | Device memcpy/memset overhead; allocator churn reported separately | 5.76 |
| 5 | Radix state snapshot/restore and copy-on-write block overhead | 0.75 |
| 6 | Host synchronization / wall overhead outside CUDA stream events | 0.30 |

#### Radix suffix/full-hit and copy-on-write observations

Radix/state snapshot-restore-COW score: 0.75 ms mean CPU self-time per target request in `paged_radix` (ranking position #5).

- Radix/state/COW-attributed CPU self time in paged_radix averages 0.75 ms per target request across scenarios.
- Largest state/radix contributors in repeated_prefix_suffix: [{'label': 'PagedKVCache._cow_block', 'calls': 2, 'inclusive_ms': 0.623, 'self_ms': 0.609}, {'label': 'PagedBlockManager.release', 'calls': 14, 'inclusive_ms': 0.116, 'self_ms': 0.116}, {'label': 'RadixPrefixCache.lookup', 'calls': 1, 'inclusive_ms': 0.091, 'self_ms': 0.082}].

`paged_radix` / `repeated_prefix_suffix` selected instrumentation: PagedKVCache._cow_block (2 calls; incl 0.62 ms; self 0.61 ms); CacheRuntime.insert_prefix (1 calls; incl 0.13 ms; self 0.02 ms); CacheRuntime.lookup_prefix (1 calls; incl 0.10 ms; self 0.01 ms); RadixPrefixCache.lookup (1 calls; incl 0.09 ms; self 0.08 ms); runtime.snapshot_state (1 calls; incl 0.06 ms; self 0.04 ms); RadixPrefixCache.insert (1 calls; incl 0.05 ms; self 0.05 ms); state.restore_state (1 calls; incl 0.04 ms; self 0.02 ms); PagedKVCache.snapshot (1 calls; incl 0.03 ms; self 0.02 ms); PagedCacheSnapshot.restore (1 calls; incl 0.02 ms; self 0.01 ms); RadixPrefixCache._touch_path (1 calls; incl 0.01 ms; self 0.01 ms)

`paged_radix` / `repeated_prefix_full` selected instrumentation: PagedKVCache._cow_block (1 calls; incl 0.29 ms; self 0.29 ms); CacheRuntime.lookup_prefix (1 calls; incl 0.06 ms; self 0.00 ms); RadixPrefixCache.lookup (1 calls; incl 0.06 ms; self 0.05 ms); state.restore_state (1 calls; incl 0.04 ms; self 0.02 ms); PagedCacheSnapshot.restore (1 calls; incl 0.02 ms; self 0.01 ms); RadixPrefixCache._touch_path (1 calls; incl 0.01 ms; self 0.01 ms); RadixPrefixCache.release (1 calls; incl 0.00 ms; self 0.00 ms)

## 4. Evidence-backed explanation for the PagedAttention regression

### 4.1 Cross-model timing and trace summary

Timing medians for the full 32-token requests (negative deltas mean paged is faster; positive mean regression):

| Model | Scenario | paged_only Δ Total | paged_only Δ Prefill | paged_only Δ Decode | paged_only Δ ITL | paged_radix Δ Total | paged_radix Δ Prefill | paged_radix Δ Decode | paged_radix Δ ITL |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qwen35 | repeated_prefix_cold | +5.0% | +11.8% | +0.8% | +0.8% | -3.5% | -9.1% | +0.2% | +0.2% |
| qwen35 | repeated_prefix_suffix | -34.7% | -42.3% | -29.6% | -29.6% | -16.3% | -37.1% | -13.7% | -13.7% |
| qwen35 | repeated_prefix_full | -33.4% | -42.6% | -27.4% | -27.4% | +54.3% | +0.3% | +54.3% | +54.3% |
| qwen35 | unrelated_prompt_cold | +0.6% | +0.3% | +0.7% | +0.7% | +5.8% | +23.2% | +0.5% | +0.5% |
| lfm25 | repeated_prefix_cold | -2.6% | +9.9% | -3.2% | -3.2% | +12.3% | +12.2% | +12.3% | +12.3% |
| lfm25 | repeated_prefix_suffix | +1.7% | +11.9% | +1.0% | +1.0% | +1.5% | +1.9% | +1.5% | +1.5% |
| lfm25 | repeated_prefix_full | +1.9% | +12.0% | +1.3% | +1.3% | +1.4% | -0.2% | +1.4% | +1.4% |
| lfm25 | unrelated_prompt_cold | +1.0% | +3.7% | +0.8% | +0.8% | +1.0% | +3.1% | +0.9% | +0.9% |
| huihui-moe | repeated_prefix_cold | -3.4% | +48.5% | -7.5% | -7.5% | +12.0% | +49.5% | +9.1% | +9.1% |
| huihui-moe | repeated_prefix_suffix | -2.0% | +43.3% | -5.4% | -5.4% | +13.1% | +13.3% | +13.1% | +13.1% |
| huihui-moe | repeated_prefix_full | -0.9% | +45.3% | -4.4% | -4.4% | -0.4% | -8.7% | -0.4% | -0.4% |
| huihui-moe | unrelated_prompt_cold | +12.2% | +13.8% | +12.1% | +12.1% | +2.3% | +16.0% | +1.5% | +1.5% |

Trace/loop evidence (values shown as `off_off / paged_only`; trace uses 3 decode calls, while prompt blocks and attend calls/decode step come from the 32-token timing/instrumentation runs):

| Model | Scenario | Prompt tokens | Blocks (~ceil(P/16)) | Attend calls/decode step (~KV layers) | Approx block-loop iterations/decode step | DECODE kernels off/paged | DECODE launch events off/paged | DECODE GPU ms off/paged | DECODE host annotation ms off/paged | PREFILL kernels off/paged | PREFILL launch events off/paged | PREFILL GPU ms off/paged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qwen35 | repeated_prefix_cold | 132 | 9 | 6.00 | 54.0 | 5814 / 7056 | 5814 / 7056 | 527.932 / 529.204 | 534.83 / 537.94 | 27981 / 28695 | 27981 / 28695 | 3303.059 / 3329.925 |
| qwen35 | repeated_prefix_suffix | 146 | 10 | 6.00 | 60.0 | 5814 / 7200 | 5814 / 7200 | 529.022 / 530.011 | 536.00 / 558.24 | 30753 / 31551 | 30753 / 31551 | 3637.934 / 3674.638 |
| qwen35 | repeated_prefix_full | 146 | 10 | 6.00 | 60.0 | 5814 / 7200 | 5814 / 7200 | 528.794 / 530.401 | 535.44 / 543.48 | 30753 / 31551 | 30753 / 31551 | 3637.664 / 3673.753 |
| qwen35 | unrelated_prompt_cold | 69 | 5 | 6.00 | 30.0 | 5814 / 6480 | 5814 / 6480 | 524.712 / 526.475 | 532.10 / 534.03 | 15519 / 15897 | 15519 / 15897 | 1734.603 / 1742.189 |
| lfm25 | repeated_prefix_cold | 139 | 9 | 6.00 | 54.0 | 2097 / 3339 | 2097 / 3339 | 215.776 / 217.689 | 233.45 / 241.66 | 724 / 1438 | 724 / 1438 | 129.332 / 144.140 |
| lfm25 | repeated_prefix_suffix | 153 | 10 | 6.00 | 60.0 | 2097 / 3483 | 2097 / 3483 | 216.056 / 218.163 | 219.72 / 222.77 | 724 / 1522 | 724 / 1522 | 147.107 / 164.481 |
| lfm25 | repeated_prefix_full | 153 | 10 | 6.00 | 60.0 | 2097 / 3483 | 2097 / 3483 | 215.821 / 218.161 | 219.62 / 222.78 | 724 / 1522 | 724 / 1522 | 147.497 / 165.060 |
| lfm25 | unrelated_prompt_cold | 67 | 5 | 6.00 | 30.0 | 2097 / 2763 | 2097 / 2763 | 214.595 / 216.118 | 218.26 / 220.85 | 740 / 1118 | 740 / 1118 | 90.026 / 92.044 |
| huihui-moe | repeated_prefix_cold | 132 | 9 | 28.00 | 252.0 | 6717 / 12513 | 6717 / 12513 | 398.987 / 396.300 | 424.02 / 478.48 | 2728 / 6060 | 2728 / 6060 | 324.351 / 450.833 |
| huihui-moe | repeated_prefix_suffix | 146 | 10 | 28.00 | 280.0 | 6717 / 13185 | 6717 / 13185 | 403.038 / 400.612 | 427.46 / 512.74 | 2727 / 6451 | 2727 / 6451 | 351.712 / 504.988 |
| huihui-moe | repeated_prefix_full | 146 | 10 | 28.00 | 280.0 | 6717 / 13185 | 6717 / 13185 | 403.171 / 400.601 | 432.60 / 490.28 | 2727 / 6451 | 2727 / 6451 | 351.569 / 505.732 |
| huihui-moe | unrelated_prompt_cold | 69 | 5 | 28.00 | 140.0 | 6717 / 9825 | 6717 / 9825 | 380.482 / 383.207 | 408.23 / 451.89 | 2789 / 4553 | 2789 / 4553 | 223.394 / 258.018 |

### 4.2 Mechanism-by-mechanism findings

The paged backend replaces dense attention over materialized K/V tensors with a per-lane, per-block Python loop in `PagedKVCache.attend` (`engine/cache/paged.py`): for each layer it appends K/V, iterates over every logical block in the table, expands grouped-query heads per block (`_expand_kv_heads` via `expand(...).reshape`), computes a per-block score matmul and scaling, builds causal position/mask tensors per block during prefill, concatenates block scores with `torch.cat`, applies FP32 softmax, then iterates over blocks again casting each probability slice and value block to float32, multiplying in float32, and accumulating into a float32 output before casting back. The contiguous path performs a `torch.cat` update of the full layer K/V, `_repeat_kv`, one score matmul, softmax (FP32) cast back to query dtype, and one value matmul per layer. The measurements below quantify each suspected mechanism.

**CPU cache-management / dispatch time.**

- `qwen35` (`repeated_prefix_cold`, instrumented 32-token request): `PagedKVCache.attend` 192 calls, 1019.53 ms inclusive (718.84 ms self) vs contiguous `attention.dense_causal_attention` 192 calls, 243.00 ms inclusive (176.68 ms self). `paged._expand_kv_heads`: 3720 calls / 248.68 ms self; `PagedKVCache._append_layer`: 50.52 ms inclusive; `PagedBlockManager.get` + `refcount`: 3.65 ms self; contiguous `ContiguousKVCache.update`: 65.14 ms.
- `lfm25` (`repeated_prefix_cold`, instrumented 32-token request): `PagedKVCache.attend` 192 calls, 749.22 ms inclusive (698.54 ms self) vs contiguous `attention.dense_causal_attention` 192 calls, 41.91 ms inclusive (36.42 ms self). `paged._expand_kv_heads`: 3888 calls / 38.94 ms self; `PagedKVCache._append_layer`: 11.04 ms inclusive; `PagedBlockManager.get` + `refcount`: 1.77 ms self; contiguous `ContiguousKVCache.update`: 2.86 ms.
- `huihui-moe` (`repeated_prefix_cold`, instrumented 32-token request): `PagedKVCache.attend` 896 calls, 1155.06 ms inclusive (924.63 ms self) vs contiguous `attention.dense_causal_attention` 896 calls, 173.90 ms inclusive (143.92 ms self). `paged._expand_kv_heads`: 17360 calls / 182.92 ms self; `PagedKVCache._append_layer`: 44.08 ms inclusive; `PagedBlockManager.get` + `refcount`: 9.16 ms self; contiguous `ContiguousKVCache.update`: 14.37 ms.

**Per-block attention loop and kernel launch counts/overhead.**

- `qwen35`: in the 4-token trace, `DECODE` has 7056 kernels / 7056 launch events / 529.20 ms GPU for paged_only vs 5814 / 5814 / 527.93 ms for off_off; `PREFILL` has 28695 / 28695 / 3329.93 ms vs 27981 / 27981 / 3303.06 ms. Trace `PagedKVCache.attend` attribution: 280.36 ms CPU self, 30.49 ms GPU across 1608 kernels (24 calls).
- `lfm25`: in the 4-token trace, `DECODE` has 3339 kernels / 3339 launch events / 217.69 ms GPU for paged_only vs 2097 / 2097 / 215.78 ms for off_off; `PREFILL` has 1438 / 1438 / 144.14 ms vs 724 / 724 / 129.33 ms. Trace `PagedKVCache.attend` attribution: 58.42 ms CPU self, 19.27 ms GPU across 1608 kernels (24 calls).
- `huihui-moe`: in the 4-token trace, `DECODE` has 12513 kernels / 12513 launch events / 396.30 ms GPU for paged_only vs 6717 / 6717 / 398.99 ms for off_off; `PREFILL` has 6060 / 6060 / 450.83 ms vs 2728 / 2728 / 324.35 ms. Trace `PagedKVCache.attend` attribution: 285.03 ms CPU self, 154.16 ms GPU across 7504 kernels (112 calls).

These counts are multiplicative: every decode step calls `attend` once per full-attention KV layer and each call loops over every sequence lane and every logical block. Instrumentation-derived factors: `qwen35`: 132 prompt tokens ≈ 9 blocks; ~6.00 `attend` calls/decode step (full-attention layers) × ~9 blocks ≈ 54.0 per-block iterations/decode step; `lfm25`: 139 prompt tokens ≈ 9 blocks; ~6.00 `attend` calls/decode step (full-attention layers) × ~9 blocks ≈ 54.0 per-block iterations/decode step; `huihui-moe`: 132 prompt tokens ≈ 9 blocks; ~28.00 `attend` calls/decode step (full-attention layers) × ~9 blocks ≈ 252.0 per-block iterations/decode step. With `block_size=16`, each layer/step therefore produces many small kernels instead of roughly one dense attention matmul chain per layer/step. Each additional kernel also pays host launch/allocator overhead (see trace CUDA runtime API time and the GPU microbenchmark's per-launch cost), and can leave stream gaps when the host dispatch loop cannot enqueue faster than the throttled GPU executes.

Trace method attribution assigns each kernel to the innermost containing instrumented-method annotation at launch time: `PagedKVCache.attend` figures count kernels launched directly by `attend`, while nested instrumented methods (`paged._expand_kv_heads`, `PagedKVCache._append_layer`, `attention.dense_causal_attention`, etc.) own their direct launches, and `(none)` holds model kernels launched outside instrumented cache methods. Likewise, instrumentation `self_ms` subtracts only nested instrumented method ranges, not ordinary PyTorch op dispatch.

Architecture changes how visible the paged overhead is in whole-request totals: Qwen3.5-0.8B's 18 linear-attention layers execute `_recurrent_gated_delta_rule` as a Python loop over sequence length with per-token elementwise, reduction, and FP32 state ops, which dominates its prefill/decode kernel and CPU-op counts in both modes; paged attention's extra per-block work on its 6 full-attention layers is therefore a small fraction of total kernels even though per-layer kernel/launch deltas remain measurable. LFM2.5-350M mixes 10 short-convolution layers (no KV cache) with 6 full-attention layers, and Huihui-MoE-0.8B-2E applies KV-cached full attention in all 28 layers, so paged attention accounts for a larger share of model work there; per-model timing and method-share tables above show the resulting differences.

**GPU execution, per-block casts/reshapes, and FP32 accumulation.**

- `qwen35`: trace DECODE GPU kernel time 529.20 ms paged_only vs 527.93 ms off_off (whole-trace float32-named kernels: 26702 calls / 3578.35 ms paged_only vs 25928 calls / 3553.54 ms off_off). `PagedKVCache.attend` trace GPU attribution: 1608 kernels / 30.49 ms. Nsight target DECODE projection: 538.37 ms paged_only vs 535.61 ms off_off (7215 vs 5937 GPU ops).
- `lfm25`: trace DECODE GPU kernel time 217.69 ms paged_only vs 215.78 ms off_off (whole-trace float32-named kernels: 2326 calls / 193.47 ms paged_only vs 1552 calls / 181.90 ms off_off). `PagedKVCache.attend` trace GPU attribution: 1608 kernels / 19.27 ms. Nsight target DECODE projection: 245.76 ms paged_only vs 247.12 ms off_off (3387 vs 2109 GPU ops).
- `huihui-moe`: trace DECODE GPU kernel time 396.30 ms paged_only vs 398.99 ms off_off (whole-trace float32-named kernels: 8532 calls / 534.11 ms paged_only vs 4920 calls / 426.43 ms off_off). `PagedKVCache.attend` trace GPU attribution: 7504 kernels / 154.16 ms. Nsight target DECODE projection: 482.08 ms paged_only vs 436.17 ms off_off (13200 vs 7236 GPU ops).

The trace float32-named kernel count is a conservative proxy: PyTorch names many elementwise/cast kernels generically, so actual float32 work is larger than the name indicates. Source inspection directly confirms the paged path casts each block's probabilities and values to float32 and accumulates in float32 output, whereas dense attention keeps the final value matmul in the input dtype after a single FP32 softmax cast. Per-block `_expand_kv_heads` reshape calls, scaling multiplies, causal mask construction during prefill, and `torch.cat` concatenation add extra small kernels and memory traffic.

**Synchronization, transfers, and allocation/deallocation.**

- `qwen35` (`repeated_prefix_cold`): trace DECODE sync calls 9 (306.35 ms CPU), memcpy calls 84 / GPU memcpy 0.38 ms, memset calls 75 / GPU memset 0.12 ms, PyTorch allocator alloc events 8007 (7531.38 MiB) vs off_off 6477 events. Nsight whole-process API totals for paged_only: launch 195894 calls / 15994.43 ms, sync 91 calls / 2120.28 ms.
- `lfm25` (`repeated_prefix_cold`): trace DECODE sync calls 9 (146.82 ms CPU), memcpy calls 30 / GPU memcpy 0.09 ms, memset calls 18 / GPU memset 0.03 ms, PyTorch allocator alloc events 3948 (4927.95 MiB) vs off_off 2418 events. Nsight whole-process API totals for paged_only: launch 21646 calls / 184.06 ms, sync 91 calls / 1282.27 ms.
- `huihui-moe` (`repeated_prefix_cold`): trace DECODE sync calls 261 (163.82 ms CPU), memcpy calls 516 / GPU memcpy 0.76 ms, memset calls 171 / GPU memset 0.19 ms, PyTorch allocator alloc events 14880 (17978.55 MiB) vs off_off 7740 events. Nsight whole-process API totals for paged_only: launch 84752 calls / 409.07 ms, sync 1771 calls / 2581.57 ms.

Trace runs disable boundary synchronizations, so small sync counts inside DECODE reflect internal PyTorch operations rather than phase timing; timing-phase wall totals include boundary syncs. Nsight API totals are whole-process (warmup + seeds + targets) and are used as API-mix context, while trace launch counts provide the per-scenario comparison.

**Radix suffix hits, full hits, state snapshots, and copy-on-write.**

- `qwen35`: repeated_prefix_suffix: paged_radix vs radix_only ΔTotal -16.29 ms (-16.3%); repeated_prefix_full: paged_radix vs radix_only ΔTotal +54.26 ms (+54.3%); unrelated_prompt_cold: paged_radix vs radix_only ΔTotal +5.84 ms (+5.8%). Radix/state/COW candidate score 18.44 ms mean CPU self time. Hit status: radix_only/repeated_prefix_suffix: hit=True, matched=132, suffix=14, full=False, miss=False; radix_only/repeated_prefix_full: hit=True, matched=146, suffix=0, full=True, miss=False; radix_only/unrelated_prompt_cold: hit=False, matched=0, suffix=69, full=False, miss=True; paged_radix/repeated_prefix_suffix: hit=True, matched=132, suffix=14, full=False, miss=False; paged_radix/repeated_prefix_full: hit=True, matched=146, suffix=0, full=True, miss=False; paged_radix/unrelated_prompt_cold: hit=False, matched=0, suffix=69, full=False, miss=True.
- `lfm25`: repeated_prefix_suffix: paged_radix vs radix_only ΔTotal +1.53 ms (+1.5%); repeated_prefix_full: paged_radix vs radix_only ΔTotal +1.40 ms (+1.4%); unrelated_prompt_cold: paged_radix vs radix_only ΔTotal +1.02 ms (+1.0%). Radix/state/COW candidate score 0.69 ms mean CPU self time. Hit status: radix_only/repeated_prefix_suffix: hit=True, matched=139, suffix=14, full=False, miss=False; radix_only/repeated_prefix_full: hit=True, matched=153, suffix=0, full=True, miss=False; radix_only/unrelated_prompt_cold: hit=False, matched=0, suffix=67, full=False, miss=True; paged_radix/repeated_prefix_suffix: hit=True, matched=139, suffix=14, full=False, miss=False; paged_radix/repeated_prefix_full: hit=True, matched=153, suffix=0, full=True, miss=False; paged_radix/unrelated_prompt_cold: hit=False, matched=0, suffix=67, full=False, miss=True.
- `huihui-moe`: repeated_prefix_suffix: paged_radix vs radix_only ΔTotal +13.13 ms (+13.1%); repeated_prefix_full: paged_radix vs radix_only ΔTotal -0.38 ms (-0.4%); unrelated_prompt_cold: paged_radix vs radix_only ΔTotal +2.30 ms (+2.3%). Radix/state/COW candidate score 0.75 ms mean CPU self time. Hit status: radix_only/repeated_prefix_suffix: hit=True, matched=132, suffix=14, full=False, miss=False; radix_only/repeated_prefix_full: hit=True, matched=146, suffix=0, full=True, miss=False; radix_only/unrelated_prompt_cold: hit=False, matched=0, suffix=69, full=False, miss=True; paged_radix/repeated_prefix_suffix: hit=True, matched=132, suffix=14, full=False, miss=False; paged_radix/repeated_prefix_full: hit=True, matched=146, suffix=0, full=True, miss=False; paged_radix/unrelated_prompt_cold: hit=False, matched=0, suffix=69, full=False, miss=True.

`radix_only` and `paged_radix` both share `StateSnapshot` cloning of auxiliary hybrid-model state and last logits (`engine/cache/state.py`), so that cost is common to both. The paged backend's snapshot is metadata-only (retaining block references), but restoring a snapshot for a suffix hit creates shared block tables; subsequent `_append_layer` writes trigger `_cow_block` clones of every touched block's per-layer K/V tensors, and full hits still run decode through the same paged `attend` loop. The contiguous backend's snapshot simply retains tensor references and its next `update` allocates new concatenated full-history tensors. The timing table and radix/COW instrumentation quantify how much of the radix-mode gap is due to these copy-on-write/state operations versus paged attention itself on each model.

**KV block lookup/indexing and memory bandwidth/utilization.**

Block lookup/indexing work appears as Python-side `PagedBlockManager.get` / `refcount` calls inside every `attend` block iteration and `_append_layer` loop, and as `copy`/`index`/`select`/`elementwise` GPU kernels in the trace breakdown. The host cannot lock clocks and hardware performance counters are unavailable (`ncu ERR_NVGPUCTRPERM`, nsys GPU metrics unsupported), so memory-bandwidth attribution is indirect: the GPU microbenchmark measured copy bandwidth 9.8 GB/s before profiling (9.8 GB/s after) at current P-state/memory clock, and tiny-kernel launch overhead 2.99 µs/call (stream 3.40 µs). Telemetry shows load P5 / SW_POWER_CAP and low/fluctuating SM and memory clocks; absolute throughput and GPU utilization are therefore lower than Phase 1, and all paged-vs-contiguous claims rely on within-run, matched-mode comparisons and measured kernel/method counts.

## 5. Optimization recommendations (evidence-gated; not implemented)

1. ("Eliminate the per-block Python loop and tiny-kernel fan-out in `PagedKVCache.attend`: gather/stack the sequence's KV blocks once per layer (or per decode step across layers) and run one grouped-query attention computation (or a fused block-sparse/FlashAttention-style kernel) instead of per-lane/per-block Python `matmul`, scale, `cat`, softmax, and accumulation calls. Evidence: `PagedKVCache.attend` inclusive/self times, per-decode-step attend calls, trace DECODE kernel/launch counts vs contiguous, and trace/nsys GPU-kernel attribution.",)
2. ('Remove per-block FP32 casts and FP32 value matmul/accumulation and avoid per-block reshape/expand copies: use a single softmax in FP32 over concatenated block scores, cast probabilities back to query dtype, and compute value multiplication/accumulation in the input dtype (or fused kernel) while avoiding `_expand_kv_heads` reshape materialization per block and per-block causal mask creation during prefill. Evidence: trace float32-named kernels, `paged._expand_kv_heads` call/time, kernel-category mix, and PREFILL/DECODE GPU-time deltas.',)
3. ('Reduce launch and allocator overhead: vectorize `_append_layer` block-slice writes, reuse preallocated block/workspace buffers and temporary outputs, and avoid per-block small tensor allocations/cats/masks. Evidence: trace PyTorch allocator device allocation/free event counts and bytes, GPU memcpy/memset time, CUDA runtime API CPU time, launch-event deltas, and microbenchmark per-launch overhead.',)
4. ("Optimize radix/COW state handling only after re-measuring its share: make copy-on-write copy at slot granularity rather than cloning a full block's all-layer tensors when refcount > 1, and lazily clone auxiliary state/last logits only when mutated. Evidence: radix/state candidate score, `_cow_block` calls, `state.snapshot_state`/`restore_state` times, and `paged_radix` vs `radix_only` timing deltas on suffix/full-hit scenarios.",)
5. ('Improve measurement confidence while implementing changes: run A/B paged-vs-contiguous cells interleaved under identical telemetry, keep the 32-token timing repeats and token-parity validation, and re-run the Phase 1 100-request matrix plus this Phase 2 trace/nsys suite to verify gains on both cold and radix-hit workloads. Treat current absolute numbers as clock-throttled relative evidence, not Phase 1 parity.',)

## 6. Artifact index and verification

Per-cell artifacts are organized under the artifact root as `timing/<slug>/<mode>.json`, `instrument/<slug>/<mode>.json`, `traces/<slug>/<mode>/{worker.json,worker.log,<scenario>.json.gz}`, and `nsys/<slug>/<mode>/{report.nsys-rep,worker.json,nsys_profile.log,nsys_stats.log,exports/report_*.csv}`; microbenchmarks are `gpu_microbench_before.json` / `gpu_microbench_after.json`; orchestration manifest is `manifest.json`. The machine-readable full analysis is `analysis.json`, and the tidy per-cell table is `summary.csv`.

| Model | Mode | Timing | Instrument | Trace files | Nsight report | Nsight CSV exports |
| --- | --- | --- | --- | --- | --- | --- |
| qwen35 | off_off | present | present | 4 (repeated_prefix_cold, repeated_prefix_full, repeated_prefix_suffix, unrelated_prompt_cold) | nsys/qwen35/off_off/report.nsys-rep | present |
| qwen35 | paged_only | present | present | 4 (repeated_prefix_cold, repeated_prefix_full, repeated_prefix_suffix, unrelated_prompt_cold) | nsys/qwen35/paged_only/report.nsys-rep | present |
| qwen35 | radix_only | present | present | 4 (repeated_prefix_cold, repeated_prefix_full, repeated_prefix_suffix, unrelated_prompt_cold) | nsys/qwen35/radix_only/report.nsys-rep | present |
| qwen35 | paged_radix | present | present | 4 (repeated_prefix_cold, repeated_prefix_full, repeated_prefix_suffix, unrelated_prompt_cold) | nsys/qwen35/paged_radix/report.nsys-rep | present |
| lfm25 | off_off | present | present | 4 (repeated_prefix_cold, repeated_prefix_full, repeated_prefix_suffix, unrelated_prompt_cold) | nsys/lfm25/off_off/report.nsys-rep | present |
| lfm25 | paged_only | present | present | 4 (repeated_prefix_cold, repeated_prefix_full, repeated_prefix_suffix, unrelated_prompt_cold) | nsys/lfm25/paged_only/report.nsys-rep | present |
| lfm25 | radix_only | present | present | 4 (repeated_prefix_cold, repeated_prefix_full, repeated_prefix_suffix, unrelated_prompt_cold) | nsys/lfm25/radix_only/report.nsys-rep | present |
| lfm25 | paged_radix | present | present | 4 (repeated_prefix_cold, repeated_prefix_full, repeated_prefix_suffix, unrelated_prompt_cold) | nsys/lfm25/paged_radix/report.nsys-rep | present |
| huihui-moe | off_off | present | present | 4 (repeated_prefix_cold, repeated_prefix_full, repeated_prefix_suffix, unrelated_prompt_cold) | nsys/huihui-moe/off_off/report.nsys-rep | present |
| huihui-moe | paged_only | present | present | 4 (repeated_prefix_cold, repeated_prefix_full, repeated_prefix_suffix, unrelated_prompt_cold) | nsys/huihui-moe/paged_only/report.nsys-rep | present |
| huihui-moe | radix_only | present | present | 4 (repeated_prefix_cold, repeated_prefix_full, repeated_prefix_suffix, unrelated_prompt_cold) | nsys/huihui-moe/radix_only/report.nsys-rep | present |
| huihui-moe | paged_radix | present | present | 4 (repeated_prefix_cold, repeated_prefix_full, repeated_prefix_suffix, unrelated_prompt_cold) | nsys/huihui-moe/paged_radix/report.nsys-rep | present |

Verification: Phase 2 profiling and analysis scripts are benchmark-only and passed Python compilation, Ruff checks, and `git diff --check`; inference implementation files were not edited for Phase 2, and the existing `artifacts/aiperf_cache/validation_100/` artifacts were preserved. Reference `generate` token validation and repeat-token determinism results are recorded in each timing JSON.
