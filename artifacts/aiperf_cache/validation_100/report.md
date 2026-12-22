# Nerona cache benchmark validation report (100 profiling requests)

Source artifact root: `artifacts/aiperf_cache/validation_100`

## Execution and cache-state methodology

Exact matrix command:

```bash
TRITON_DEFAULT_FP_FUSION=1 PYTHONUNBUFFERED=1 .venv/bin/python \
  benchmarks/run_aiperf_cache_matrix.py \
  --config benchmarks/configs/cache_modes.json \
  --request-count 100 \
  --warmup-request-count 10 \
  --concurrency 1 \
  --artifact-root artifacts/aiperf_cache/validation_100
```

- Models: Qwen3.5-0.8B, LFM2.5-350M, Huihui-MoE-0.8B-2E.
- Modes: `off_off`, `paged_only`, `radix_only`, `paged_radix`.
- Workloads: `repeated_prefix` (`/v1/completions`) and `unrelated_prompts` (`/v1/chat/completions`).
- Unchanged cache settings: `block_size=16`, `radix_cache_capacity=4096`, LRU.
- Unchanged request settings: streaming, 32 output tokens, `min_new_tokens=32`, concurrency 1, CUDA fp16, 80% GPU memory utilization.
- Per cell: fresh server process, pre-run `/diagnostics`, 10 warmup requests, 100 profiling requests, then post-run `/diagnostics`.
- AIPerf latency/throughput metrics are profiling-only. Server `/diagnostics` cache counters are cumulative over warmup + profiling requests (no other traffic touches the server).
- Every cell starts with a cold cache: server starts unloaded, `diagnostics_before.runtime` is `null`, and `diagnostics_before.loaded_model` is `null`; warmup requests then populate radix state.
- Both existing datasets contain 12 JSONL records; AIPerf sequential sampling wraps after exhaustion. With 110 total requests/cell, the final 98 profiling requests are dataset repetitions.
- Radix hit rate is `radix.hits / radix.lookups` from post-run diagnostics (cumulative including warmup). Reused prefix tokens are `generation.reused_prefix_tokens`.
- Paged counters: `allocated_blocks` is total physical blocks ever created, `active_blocks`/`free_blocks` are current active/reusable counts, `reused_blocks` counts allocations satisfied from the free pool, `freed_blocks` counts releases that return blocks to the free pool, and `retains`/`cow_copies` count shared-block retains and copy-on-write copies. The pool has `max_blocks=null` and no block-capacity eviction counter, so no capacity-driven eviction is exercised. Utilization percentages use created blocks as denominator because no finite capacity is configured.
- Radix counters report cumulative lookups/hits/misses, cached tokens/entries, insert rejections, evictions, reused prefix tokens, and active leases. The configured radix capacity is 4096 tokens; fill percentage is cached tokens / 4096.
- GPU memory telemetry is the server `/diagnostics.gpu_memory` snapshot from PyTorch CUDA (`allocated`, `reserved`, peak allocated, peak reserved).

Observed execution checks:

- Cold-start diagnostics validated in 24/24 cells.
- Completed profiling requests per cell: [100].
- Completed warmup requests per cell: [10].
- Request error rates observed: [0.0].
- Validation failures: 0.
- GPU telemetry missing: 0 cells.
- AIPerf-native telemetry endpoints were unconfigured in 24/24 cells; GPU metrics are therefore sourced from validated server `/diagnostics.gpu_memory`, not AIPerf's native telemetry endpoint.

## Telemetry availability

| Metric | Source | Available cells |
|---|---|---|
| TTFT / ITL / request latency avg+p50+p95 | AIPerf export | 24/24 |
| Output token throughput + error rate | AIPerf export | 24/24 |
| Radix hit/reuse counters | Server /diagnostics | 24/24 (12/12 radix cells) |
| Paged allocation/reuse/free/utilization | Server /diagnostics | 24/24 (12/12 paged cells) |
| Peak GPU allocated/reserved memory | Server /diagnostics gpu_memory | 24/24 (peak allocated range 688.9-1782.5 MiB) |
| Warmup/profiling completion counts | AIPerf phase manifests/exports + diagnostics | 24/24 |

## Complete 24-cell results: latency, throughput, errors

| Model | Workload | Mode | Completed/err | TTFT avg/p50/p95 ms | TTFT Δ% | ITL avg/p50/p95 ms | Out tok/s | Tput Δ% | Latency avg/p50/p95 ms | Lat Δ% | Lat std ms | Lat max ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| huihui-moe-0-8b-2e | repeated_prefix | off_off | 100/0.00% | 56.58/53.91/64.29 | +0.0% | 33.96/32.41/39.69 | 28.80 | +0.0% | 1109.25/1059.07/1291.18 | +0.0% | 197.64 | 2265.41 |
| huihui-moe-0-8b-2e | repeated_prefix | paged_only | 100/0.00% | 102.62/100.73/114.81 | +81.4% | 66.44/65.76/75.23 | 14.78 | -48.7% | 2162.32/2141.10/2440.15 | +94.9% | 144.12 | 2776.20 |
| huihui-moe-0-8b-2e | repeated_prefix | radix_only | 100/0.00% | 3.00/2.43/3.52 | -94.7% | 34.14/33.71/38.16 | 30.09 | +4.5% | 1061.39/1048.02/1185.40 | -4.3% | 89.18 | 1573.32 |
| huihui-moe-0-8b-2e | repeated_prefix | paged_radix | 100/0.00% | 3.36/2.31/3.09 | -94.1% | 65.44/64.55/72.82 | 15.73 | -45.4% | 2032.00/2004.49/2259.67 | +83.2% | 142.07 | 2724.32 |
| huihui-moe-0-8b-2e | unrelated_prompts | off_off | 100/0.00% | 50.36/43.23/62.41 | +0.0% | 31.35/30.04/40.12 | 31.24 | +0.0% | 1022.20/970.57/1317.13 | +0.0% | 156.22 | 1784.40 |
| huihui-moe-0-8b-2e | unrelated_prompts | paged_only | 100/0.00% | 66.80/64.50/84.79 | +32.7% | 48.65/46.25/61.98 | 20.29 | -35.1% | 1575.08/1504.03/1984.18 | +54.1% | 205.94 | 2366.57 |
| huihui-moe-0-8b-2e | unrelated_prompts | radix_only | 100/0.00% | 3.94/2.23/3.37 | -92.2% | 32.76/31.10/40.70 | 31.33 | +0.3% | 1019.59/966.69/1264.32 | -0.3% | 219.83 | 2758.98 |
| huihui-moe-0-8b-2e | unrelated_prompts | paged_radix | 100/0.00% | 3.81/2.16/3.21 | -92.4% | 46.80/44.70/55.58 | 21.97 | -29.7% | 1454.61/1387.73/1725.21 | +42.3% | 217.13 | 3009.80 |
| lfm2-5-350m | repeated_prefix | off_off | 100/0.00% | 23.98/23.14/24.29 | +0.0% | 10.50/10.16/11.98 | 91.07 | +0.0% | 349.53/338.29/394.86 | +0.0% | 53.51 | 712.75 |
| lfm2-5-350m | repeated_prefix | paged_only | 100/0.00% | 28.86/27.23/37.62 | +20.3% | 17.88/17.21/20.84 | 54.69 | -40.0% | 583.20/560.51/674.33 | +66.8% | 90.29 | 1133.20 |
| lfm2-5-350m | repeated_prefix | radix_only | 100/0.00% | 2.81/2.57/3.56 | -88.3% | 10.48/10.34/11.59 | 97.06 | +6.6% | 327.83/323.61/361.87 | -6.2% | 22.16 | 434.00 |
| lfm2-5-350m | repeated_prefix | paged_radix | 100/0.00% | 2.90/2.65/3.48 | -87.9% | 18.48/17.70/21.26 | 55.40 | -39.2% | 575.68/552.42/661.19 | +64.7% | 82.94 | 1076.56 |
| lfm2-5-350m | unrelated_prompts | off_off | 100/0.00% | 16.77/16.29/21.23 | +0.0% | 10.54/10.39/11.86 | 92.61 | +0.0% | 343.57/339.72/382.80 | +0.0% | 23.79 | 436.30 |
| lfm2-5-350m | unrelated_prompts | paged_only | 100/0.00% | 20.28/19.27/26.28 | +20.9% | 14.78/14.21/16.47 | 66.59 | -28.1% | 478.55/462.81/535.56 | +39.3% | 123.95 | 1522.85 |
| lfm2-5-350m | unrelated_prompts | radix_only | 100/0.00% | 2.97/2.68/3.71 | -82.3% | 10.86/10.58/11.76 | 93.72 | +1.2% | 339.53/331.21/367.91 | -1.2% | 58.49 | 874.09 |
| lfm2-5-350m | unrelated_prompts | paged_radix | 100/0.00% | 3.19/2.57/4.01 | -81.0% | 14.24/14.01/15.31 | 71.67 | -22.6% | 444.57/437.03/481.77 | +29.4% | 44.14 | 807.08 |
| qwen3-5-0-8b | repeated_prefix | off_off | 100/0.00% | 415.17/417.83/422.24 | +0.0% | 25.07/24.42/29.32 | 26.80 | +0.0% | 1192.41/1172.03/1329.26 | +0.0% | 72.81 | 1529.01 |
| qwen3-5-0-8b | repeated_prefix | paged_only | 100/0.00% | 428.05/423.77/441.69 | +3.1% | 32.77/32.16/38.15 | 22.13 | -17.4% | 1443.96/1427.61/1617.54 | +21.1% | 112.62 | 1771.81 |
| qwen3-5-0-8b | repeated_prefix | radix_only | 100/0.00% | 3.57/2.95/3.71 | -99.1% | 24.77/24.20/27.83 | 41.39 | +54.5% | 771.29/753.41/866.18 | -35.3% | 94.89 | 1597.46 |
| qwen3-5-0-8b | repeated_prefix | paged_radix | 100/0.00% | 3.59/2.93/4.18 | -99.1% | 33.77/32.58/42.20 | 30.40 | +13.4% | 1050.55/1012.86/1310.90 | -11.9% | 159.76 | 2003.76 |
| qwen3-5-0-8b | unrelated_prompts | off_off | 100/0.00% | 193.06/189.91/211.30 | +0.0% | 24.99/24.48/28.67 | 33.00 | +0.0% | 967.74/951.16/1090.79 | +0.0% | 76.87 | 1413.94 |
| qwen3-5-0-8b | unrelated_prompts | paged_only | 100/0.00% | 199.30/192.66/214.88 | +3.2% | 29.95/29.17/34.88 | 28.32 | -14.2% | 1127.67/1107.13/1290.47 | +16.5% | 107.13 | 1809.33 |
| qwen3-5-0-8b | unrelated_prompts | radix_only | 100/0.00% | 6.82/3.04/4.02 | -96.5% | 26.16/25.40/30.71 | 39.04 | +18.3% | 817.69/792.19/955.18 | -15.5% | 86.73 | 1342.64 |
| qwen3-5-0-8b | unrelated_prompts | paged_radix | 100/0.00% | 6.89/3.14/3.84 | -96.4% | 30.53/30.06/36.67 | 33.50 | +1.5% | 953.20/935.73/1155.20 | -1.5% | 100.59 | 1259.73 |

## Complete 24-cell results: cache efficiency, paged blocks, GPU memory

| Model | Workload | Mode | Radix hits/lookups (rate) full/suf/miss | Reused prefix tokens | Final radix cache | Paged peak/created/active/free/reused/released/retains/COW | Paged peak/final util / pool reuse rate | Peak GPU alloc/res MiB | Δ GPU alloc/res MiB |
|---|---|---|---|---|---|---|---|---|---|
| huihui-moe-0-8b-2e | repeated_prefix | off_off | - | - | - | - | - | 1670.3/1688.0 | 0.0/0.0 |
| huihui-moe-0-8b-2e | repeated_prefix | paged_only | - | - | - | peak=12/created=12/active=0/free=12/reused=1280/released=1292/retains=0/cow=0 | 100.0% / 0.0% / 99.1% | 1673.7/1682.0 | 3.4/-6.0 |
| huihui-moe-0-8b-2e | repeated_prefix | radix_only | 109/110 (99.1%) full=103 suf=6 miss=1 | 15687 (98.7% of prompt tok) | 1007 tok / 24.6% (7 entries; rej=0, evict=0, leases=0) | - | - | 1782.5/1804.0 | 112.2/116.0 |
| huihui-moe-0-8b-2e | repeated_prefix | paged_radix | 109/110 (99.1%) full=103 suf=6 miss=1 | 15687 (98.7% of prompt tok) | 1007 tok / 24.6% (7 entries; rej=0, evict=0, leases=0) | peak=23/created=23/active=20/free=3/reused=309/released=312/retains=1126/cow=98 | 100.0% / 87.0% / 93.1% | 1692.6/1704.0 | 22.3/16.0 |
| huihui-moe-0-8b-2e | unrelated_prompts | off_off | - | - | - | - | - | 1661.5/1674.0 | 0.0/0.0 |
| huihui-moe-0-8b-2e | unrelated_prompts | paged_only | - | - | - | peak=7/created=7/active=0/free=7/reused=691/released=698/retains=0/cow=0 | 100.0% / 0.0% / 99.0% | 1662.3/1674.0 | 0.8/0.0 |
| huihui-moe-0-8b-2e | unrelated_prompts | radix_only | 98/110 (89.1%) full=98 suf=0 miss=12 | 6377 (89.1% of prompt tok) | 780 tok / 19.0% (12 entries; rej=0, evict=0, leases=0) | - | - | 1750.3/1766.0 | 88.8/92.0 |
| huihui-moe-0-8b-2e | unrelated_prompts | paged_radix | 98/110 (89.1%) full=98 suf=0 miss=12 | 6377 (89.1% of prompt tok) | 780 tok / 19.0% (12 entries; rej=0, evict=0, leases=0) | peak=56/created=56/active=53/free=3/reused=291/released=294/retains=487/cow=83 | 100.0% / 94.6% / 83.9% | 1751.5/1768.0 | 90.0/94.0 |
| lfm2-5-350m | repeated_prefix | off_off | - | - | - | - | - | 692.7/746.0 | 0.0/0.0 |
| lfm2-5-350m | repeated_prefix | paged_only | - | - | - | peak=12/created=12/active=0/free=12/reused=1298/released=1310/retains=0/cow=0 | 100.0% / 0.0% / 99.1% | 693.3/750.0 | 0.6/4.0 |
| lfm2-5-350m | repeated_prefix | radix_only | 109/110 (99.1%) full=103 suf=6 miss=1 | 16450 (98.7% of prompt tok) | 1056 tok / 25.8% (7 entries; rej=0, evict=0, leases=0) | - | - | 702.9/760.0 | 10.2/14.0 |
| lfm2-5-350m | repeated_prefix | paged_radix | 109/110 (99.1%) full=103 suf=6 miss=1 | 16450 (98.7% of prompt tok) | 1056 tok / 25.8% (7 entries; rej=0, evict=0, leases=0) | peak=24/created=24/active=21/free=3/reused=327/released=330/retains=1144/cow=116 | 100.0% / 87.5% / 93.2% | 692.5/748.0 | -0.1/2.0 |
| lfm2-5-350m | unrelated_prompts | off_off | - | - | - | - | - | 688.9/744.0 | 0.0/0.0 |
| lfm2-5-350m | unrelated_prompts | paged_only | - | - | - | peak=7/created=7/active=0/free=7/reused=691/released=698/retains=0/cow=0 | 100.0% / 0.0% / 99.0% | 689.1/744.0 | 0.2/0.0 |
| lfm2-5-350m | unrelated_prompts | radix_only | 98/110 (89.1%) full=98 suf=0 miss=12 | 6175 (89.1% of prompt tok) | 755 tok / 18.4% (12 entries; rej=0, evict=0, leases=0) | - | - | 698.8/754.0 | 9.9/10.0 |
| lfm2-5-350m | unrelated_prompts | paged_radix | 98/110 (89.1%) full=98 suf=0 miss=12 | 6175 (89.1% of prompt tok) | 755 tok / 18.4% (12 entries; rej=0, evict=0, leases=0) | peak=56/created=56/active=53/free=3/reused=318/released=321/retains=487/cow=110 | 100.0% / 94.6% / 85.0% | 699.5/756.0 | 10.6/12.0 |
| qwen3-5-0-8b | repeated_prefix | off_off | - | - | - | - | - | 1489.0/1548.0 | 0.0/0.0 |
| qwen3-5-0-8b | repeated_prefix | paged_only | - | - | - | peak=12/created=12/active=0/free=12/reused=1280/released=1292/retains=0/cow=0 | 100.0% / 0.0% / 99.1% | 1489.6/1548.0 | 0.6/0.0 |
| qwen3-5-0-8b | repeated_prefix | radix_only | 109/110 (99.1%) full=103 suf=6 miss=1 | 15687 (98.7% of prompt tok) | 1007 tok / 24.6% (7 entries; rej=0, evict=0, leases=0) | - | - | 1629.4/1694.0 | 140.4/146.0 |
| qwen3-5-0-8b | repeated_prefix | paged_radix | 109/110 (99.1%) full=103 suf=6 miss=1 | 15687 (98.7% of prompt tok) | 1007 tok / 24.6% (7 entries; rej=0, evict=0, leases=0) | peak=23/created=23/active=20/free=3/reused=309/released=312/retains=1126/cow=98 | 100.0% / 87.0% / 93.1% | 1619.5/1682.0 | 130.5/134.0 |
| qwen3-5-0-8b | unrelated_prompts | off_off | - | - | - | - | - | 1483.3/1548.0 | 0.0/0.0 |
| qwen3-5-0-8b | unrelated_prompts | paged_only | - | - | - | peak=7/created=7/active=0/free=7/reused=691/released=698/retains=0/cow=0 | 100.0% / 0.0% / 99.0% | 1483.6/1550.0 | 0.3/2.0 |
| qwen3-5-0-8b | unrelated_prompts | radix_only | 98/110 (89.1%) full=98 suf=0 miss=12 | 6377 (89.1% of prompt tok) | 780 tok / 19.0% (12 entries; rej=0, evict=0, leases=0) | - | - | 1721.1/1786.0 | 237.8/238.0 |
| qwen3-5-0-8b | unrelated_prompts | paged_radix | 98/110 (89.1%) full=98 suf=0 miss=12 | 6377 (89.1% of prompt tok) | 780 tok / 19.0% (12 entries; rej=0, evict=0, leases=0) | peak=56/created=56/active=53/free=3/reused=291/released=294/retains=487/cow=83 | 100.0% / 94.6% / 83.9% | 1721.2/1784.0 | 237.9/236.0 |

## Baseline (`off_off`) versus each cache mode

| Model | Workload | Mode | TTFT avg Δ% | TTFT p95 Δ% | Latency avg Δ% | Latency p95 Δ% | Throughput Δ% | Radix hit % | Reused tok | Prompt token reuse % | GPU alloc/res Δ MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| huihui-moe-0-8b-2e | repeated_prefix | paged_only | +81.4% | +78.6% | +94.9% | +89.0% | -48.7% | - | - | - | 3.4/-6.0 |
| huihui-moe-0-8b-2e | repeated_prefix | radix_only | -94.7% | -94.5% | -4.3% | -8.2% | +4.5% | 99.1 | 15687 | 98.7 | 112.2/116.0 |
| huihui-moe-0-8b-2e | repeated_prefix | paged_radix | -94.1% | -95.2% | +83.2% | +75.0% | -45.4% | 99.1 | 15687 | 98.7 | 22.3/16.0 |
| huihui-moe-0-8b-2e | unrelated_prompts | paged_only | +32.7% | +35.9% | +54.1% | +50.6% | -35.1% | - | - | - | 0.8/0.0 |
| huihui-moe-0-8b-2e | unrelated_prompts | radix_only | -92.2% | -94.6% | -0.3% | -4.0% | +0.3% | 89.1 | 6377 | 89.1 | 88.8/92.0 |
| huihui-moe-0-8b-2e | unrelated_prompts | paged_radix | -92.4% | -94.8% | +42.3% | +31.0% | -29.7% | 89.1 | 6377 | 89.1 | 90.0/94.0 |
| lfm2-5-350m | repeated_prefix | paged_only | +20.3% | +54.8% | +66.8% | +70.8% | -40.0% | - | - | - | 0.6/4.0 |
| lfm2-5-350m | repeated_prefix | radix_only | -88.3% | -85.4% | -6.2% | -8.3% | +6.6% | 99.1 | 16450 | 98.7 | 10.2/14.0 |
| lfm2-5-350m | repeated_prefix | paged_radix | -87.9% | -85.7% | +64.7% | +67.5% | -39.2% | 99.1 | 16450 | 98.7 | -0.1/2.0 |
| lfm2-5-350m | unrelated_prompts | paged_only | +20.9% | +23.8% | +39.3% | +39.9% | -28.1% | - | - | - | 0.2/0.0 |
| lfm2-5-350m | unrelated_prompts | radix_only | -82.3% | -82.5% | -1.2% | -3.9% | +1.2% | 89.1 | 6175 | 89.1 | 9.9/10.0 |
| lfm2-5-350m | unrelated_prompts | paged_radix | -81.0% | -81.1% | +29.4% | +25.9% | -22.6% | 89.1 | 6175 | 89.1 | 10.6/12.0 |
| qwen3-5-0-8b | repeated_prefix | paged_only | +3.1% | +4.6% | +21.1% | +21.7% | -17.4% | - | - | - | 0.6/0.0 |
| qwen3-5-0-8b | repeated_prefix | radix_only | -99.1% | -99.1% | -35.3% | -34.8% | +54.5% | 99.1 | 15687 | 98.7 | 140.4/146.0 |
| qwen3-5-0-8b | repeated_prefix | paged_radix | -99.1% | -99.0% | -11.9% | -1.4% | +13.4% | 99.1 | 15687 | 98.7 | 130.5/134.0 |
| qwen3-5-0-8b | unrelated_prompts | paged_only | +3.2% | +1.7% | +16.5% | +18.3% | -14.2% | - | - | - | 0.3/2.0 |
| qwen3-5-0-8b | unrelated_prompts | radix_only | -96.5% | -98.1% | -15.5% | -12.4% | +18.3% | 89.1 | 6377 | 89.1 | 237.8/238.0 |
| qwen3-5-0-8b | unrelated_prompts | paged_radix | -96.4% | -98.2% | -1.5% | +5.9% | +1.5% | 89.1 | 6377 | 89.1 | 237.9/236.0 |

## Repeated-prefix versus unrelated-prompt workloads

| Model | Mode | Repeated latency Δ% | Unrelated latency Δ% | Repeated radix hit % | Unrelated radix hit % | Repeated prompt reuse % | Unrelated prompt reuse % | Repeated paged reuse % | Unrelated paged reuse % | Repeated/unrelated GPU alloc Δ MiB |
|---|---|---|---|---|---|---|---|---|---|---|
| huihui-moe-0-8b-2e | paged_only | +94.9% | +54.1% | - | - | - | - | 99.1 | 99.0 | 3.4/0.8 |
| huihui-moe-0-8b-2e | radix_only | -4.3% | -0.3% | 99.1 | 89.1 | 98.7 | 89.1 | - | - | 112.2/88.8 |
| huihui-moe-0-8b-2e | paged_radix | +83.2% | +42.3% | 99.1 | 89.1 | 98.7 | 89.1 | 93.1 | 83.9 | 22.3/90.0 |
| lfm2-5-350m | paged_only | +66.8% | +39.3% | - | - | - | - | 99.1 | 99.0 | 0.6/0.2 |
| lfm2-5-350m | radix_only | -6.2% | -1.2% | 99.1 | 89.1 | 98.7 | 89.1 | - | - | 10.2/9.9 |
| lfm2-5-350m | paged_radix | +64.7% | +29.4% | 99.1 | 89.1 | 98.7 | 89.1 | 93.2 | 85.0 | -0.1/10.6 |
| qwen3-5-0-8b | paged_only | +21.1% | +16.5% | - | - | - | - | 99.1 | 99.0 | 0.6/0.3 |
| qwen3-5-0-8b | radix_only | -35.3% | -15.5% | 99.1 | 89.1 | 98.7 | 89.1 | - | - | 140.4/237.8 |
| qwen3-5-0-8b | paged_radix | -11.9% | -1.5% | 99.1 | 89.1 | 98.7 | 89.1 | 93.1 | 83.9 | 130.5/237.9 |

Important workload caveat: because the existing unrelated dataset has only 12 records and AIPerf wraps sequentially, only the first 12 total requests (all 10 warmup requests plus the first 2 of 100 profiling requests) are unique misses in radix-enabled cells. The remaining 98 profiling requests repeat exact prompts and can hit the radix tree. Therefore, the 100-request unrelated workload does not measure pure no-reuse overhead for radix/combined modes; it measures repeated-prompt reuse after wrap-around. `off_off` and `paged_only` still recompute prompts because they have no radix prefix cache, but their prompts are also repeated identical rows.

Repeated-prefix workload caveat: the 10 warmup requests populate the shared prefix cache before profiling begins, and the same 12-row dataset wraps during profiling. Thus all 100 profiling requests exercise steady-state prefix reuse; the cold-cache miss occurs in warmup and is not reflected in profiling-only AIPerf timings.

## Per-model results

### huihui-moe-0-8b-2e

- **repeated_prefix** — baseline `off_off` latency 1109.25 ms, TTFT 56.58 ms, throughput 28.80 tok/s. `paged_only` latency 2162.32 ms (+94.9%), TTFT 102.62 ms (+81.4%), throughput 14.78 tok/s (-48.7%); `radix_only` latency 1061.39 ms (-4.3%), TTFT 3.00 ms (-94.7%), throughput 30.09 tok/s (+4.5%), radix hit 99.1%; `paged_radix` latency 2032.00 ms (+83.2%), TTFT 3.36 ms (-94.1%), throughput 15.73 tok/s (-45.4%), radix hit 99.1%.
- **unrelated_prompts** — baseline `off_off` latency 1022.20 ms, TTFT 50.36 ms, throughput 31.24 tok/s. `paged_only` latency 1575.08 ms (+54.1%), TTFT 66.80 ms (+32.7%), throughput 20.29 tok/s (-35.1%); `radix_only` latency 1019.59 ms (-0.3%), TTFT 3.94 ms (-92.2%), throughput 31.33 tok/s (+0.3%), radix hit 89.1%; `paged_radix` latency 1454.61 ms (+42.3%), TTFT 3.81 ms (-92.4%), throughput 21.97 tok/s (-29.7%), radix hit 89.1%.

### lfm2-5-350m

- **repeated_prefix** — baseline `off_off` latency 349.53 ms, TTFT 23.98 ms, throughput 91.07 tok/s. `paged_only` latency 583.20 ms (+66.8%), TTFT 28.86 ms (+20.3%), throughput 54.69 tok/s (-40.0%); `radix_only` latency 327.83 ms (-6.2%), TTFT 2.81 ms (-88.3%), throughput 97.06 tok/s (+6.6%), radix hit 99.1%; `paged_radix` latency 575.68 ms (+64.7%), TTFT 2.90 ms (-87.9%), throughput 55.40 tok/s (-39.2%), radix hit 99.1%.
- **unrelated_prompts** — baseline `off_off` latency 343.57 ms, TTFT 16.77 ms, throughput 92.61 tok/s. `paged_only` latency 478.55 ms (+39.3%), TTFT 20.28 ms (+20.9%), throughput 66.59 tok/s (-28.1%); `radix_only` latency 339.53 ms (-1.2%), TTFT 2.97 ms (-82.3%), throughput 93.72 tok/s (+1.2%), radix hit 89.1%; `paged_radix` latency 444.57 ms (+29.4%), TTFT 3.19 ms (-81.0%), throughput 71.67 tok/s (-22.6%), radix hit 89.1%.

### qwen3-5-0-8b

- **repeated_prefix** — baseline `off_off` latency 1192.41 ms, TTFT 415.17 ms, throughput 26.80 tok/s. `paged_only` latency 1443.96 ms (+21.1%), TTFT 428.05 ms (+3.1%), throughput 22.13 tok/s (-17.4%); `radix_only` latency 771.29 ms (-35.3%), TTFT 3.57 ms (-99.1%), throughput 41.39 tok/s (+54.5%), radix hit 99.1%; `paged_radix` latency 1050.55 ms (-11.9%), TTFT 3.59 ms (-99.1%), throughput 30.40 tok/s (+13.4%), radix hit 99.1%.
- **unrelated_prompts** — baseline `off_off` latency 967.74 ms, TTFT 193.06 ms, throughput 33.00 tok/s. `paged_only` latency 1127.67 ms (+16.5%), TTFT 199.30 ms (+3.2%), throughput 28.32 tok/s (-14.2%); `radix_only` latency 817.69 ms (-15.5%), TTFT 6.82 ms (-96.5%), throughput 39.04 tok/s (+18.3%), radix hit 89.1%; `paged_radix` latency 953.20 ms (-1.5%), TTFT 6.89 ms (-96.4%), throughput 33.50 tok/s (+1.5%), radix hit 89.1%.

## Measurement variability and anomalous cells

| Model | Workload | Mode | TTFT std/CV | ITL std/CV | Latency std/CV | Lat min/p50/p95/max ms | Max/P50 | Max req # | Flags |
|---|---|---|---|---|---|---|---|---|---|
| huihui-moe-0-8b-2e | repeated_prefix | off_off | 14.45/25.54% | 6.19/18.23% | 197.64/17.82% | 960.85/1059.07/1291.18/2265.41 | 2.14 | 62 | MAX>2xP50, 2 req>2x median |
| huihui-moe-0-8b-2e | repeated_prefix | paged_only | 13.11/12.77% | 4.48/6.74% | 144.12/6.67% | 1886.95/2141.10/2440.15/2776.20 | 1.30 | 93 | - |
| huihui-moe-0-8b-2e | repeated_prefix | radix_only | 4.47/149.28% | 2.87/8.39% | 89.18/8.40% | 925.81/1048.02/1185.40/1573.32 | 1.50 | 6 | TTFT_CV>50% |
| huihui-moe-0-8b-2e | repeated_prefix | paged_radix | 8.20/243.68% | 4.57/6.99% | 142.07/6.99% | 1798.74/2004.49/2259.67/2724.32 | 1.36 | 97 | TTFT_CV>50% |
| huihui-moe-0-8b-2e | unrelated_prompts | off_off | 39.18/77.81% | 4.66/14.85% | 156.22/15.28% | 837.12/970.57/1317.13/1784.40 | 1.84 | 39 | TTFT_CV>50% |
| huihui-moe-0-8b-2e | unrelated_prompts | paged_only | 8.78/13.15% | 6.50/13.36% | 205.94/13.08% | 1342.62/1504.03/1984.18/2366.57 | 1.57 | 60 | - |
| huihui-moe-0-8b-2e | unrelated_prompts | radix_only | 12.10/306.91% | 6.97/21.27% | 219.83/21.56% | 847.08/966.69/1264.32/2758.98 | 2.85 | 1 | TTFT_CV>50%, MAX>2xP50, 1 req>2x median |
| huihui-moe-0-8b-2e | unrelated_prompts | paged_radix | 10.13/265.90% | 6.98/14.91% | 217.13/14.93% | 1237.22/1387.73/1725.21/3009.80 | 2.17 | 69 | TTFT_CV>50%, MAX>2xP50, 1 req>2x median |
| lfm2-5-350m | repeated_prefix | off_off | 9.67/40.34% | 1.62/15.43% | 53.51/15.31% | 316.59/338.29/394.86/712.75 | 2.11 | 20 | MAX>2xP50, 1 req>2x median |
| lfm2-5-350m | repeated_prefix | paged_only | 3.83/13.27% | 2.90/16.22% | 90.29/15.48% | 495.21/560.51/674.33/1133.20 | 2.02 | 62 | MAX>2xP50, 1 req>2x median |
| lfm2-5-350m | repeated_prefix | radix_only | 1.36/48.44% | 0.72/6.83% | 22.16/6.76% | 294.77/323.61/361.87/434.00 | 1.34 | 60 | - |
| lfm2-5-350m | repeated_prefix | paged_radix | 2.21/76.00% | 2.67/14.47% | 82.94/14.41% | 491.25/552.42/661.19/1076.56 | 1.95 | 32 | TTFT_CV>50% |
| lfm2-5-350m | unrelated_prompts | off_off | 2.25/13.42% | 0.75/7.11% | 23.79/6.92% | 306.50/339.72/382.80/436.30 | 1.28 | 25 | - |
| lfm2-5-350m | unrelated_prompts | paged_only | 2.80/13.82% | 3.99/27.01% | 123.95/25.90% | 400.76/462.81/535.56/1522.85 | 3.29 | 66 | LAT_CV>25%, MAX>2xP50, 2 req>2x median |
| lfm2-5-350m | unrelated_prompts | radix_only | 1.82/61.11% | 1.89/17.38% | 58.49/17.23% | 303.14/331.21/367.91/874.09 | 2.64 | 32 | TTFT_CV>50%, MAX>2xP50, 1 req>2x median |
| lfm2-5-350m | unrelated_prompts | paged_radix | 3.62/113.40% | 1.42/9.98% | 44.14/9.93% | 392.10/437.03/481.77/807.08 | 1.85 | 66 | TTFT_CV>50% |
| qwen3-5-0-8b | repeated_prefix | off_off | 13.06/3.15% | 2.27/9.04% | 72.81/6.11% | 1086.95/1172.03/1329.26/1529.01 | 1.30 | 38 | - |
| qwen3-5-0-8b | repeated_prefix | paged_only | 47.17/11.02% | 3.38/10.31% | 112.62/7.80% | 1232.39/1427.61/1617.54/1771.81 | 1.24 | 11 | - |
| qwen3-5-0-8b | repeated_prefix | radix_only | 5.87/164.17% | 3.06/12.34% | 94.89/12.30% | 693.62/753.41/866.18/1597.46 | 2.12 | 78 | TTFT_CV>50%, MAX>2xP50, 1 req>2x median |
| qwen3-5-0-8b | repeated_prefix | paged_radix | 5.73/159.50% | 5.13/15.19% | 159.76/15.21% | 877.12/1012.86/1310.90/2003.76 | 1.98 | 32 | TTFT_CV>50% |
| qwen3-5-0-8b | unrelated_prompts | off_off | 10.14/5.25% | 2.45/9.80% | 76.87/7.94% | 884.73/951.16/1090.79/1413.94 | 1.49 | 5 | - |
| qwen3-5-0-8b | unrelated_prompts | paged_only | 30.07/15.09% | 3.39/11.33% | 107.13/9.50% | 987.48/1107.13/1290.47/1809.33 | 1.63 | 49 | - |
| qwen3-5-0-8b | unrelated_prompts | radix_only | 25.83/378.77% | 2.78/10.62% | 86.73/10.61% | 697.83/792.19/955.18/1342.64 | 1.69 | 13 | TTFT_CV>50% |
| qwen3-5-0-8b | unrelated_prompts | paged_radix | 26.10/379.03% | 3.13/10.26% | 100.59/10.55% | 792.15/935.73/1155.20/1259.73 | 1.35 | 40 | TTFT_CV>50% |

Top 5 cells by request-latency coefficient of variation:

- lfm2-5-350m / unrelated_prompts / paged_only: CV 25.90%, std 123.95 ms, min/p50/p95/max 400.76/462.81/535.56/1522.85 ms
- huihui-moe-0-8b-2e / unrelated_prompts / radix_only: CV 21.56%, std 219.83 ms, min/p50/p95/max 847.08/966.69/1264.32/2758.98 ms
- huihui-moe-0-8b-2e / repeated_prefix / off_off: CV 17.82%, std 197.64 ms, min/p50/p95/max 960.85/1059.07/1291.18/2265.41 ms
- lfm2-5-350m / unrelated_prompts / radix_only: CV 17.23%, std 58.49 ms, min/p50/p95/max 303.14/331.21/367.91/874.09 ms
- lfm2-5-350m / repeated_prefix / paged_only: CV 15.48%, std 90.29 ms, min/p50/p95/max 495.21/560.51/674.33/1133.20 ms

Anomaly flags:

- huihui-moe-0-8b-2e / repeated_prefix / off_off: MAX>2xP50, 2 req>2x median (latency mean=1109.25 ms, p50=1059.07 ms, p95=1291.18 ms, max=2265.41 ms at request #62)
- huihui-moe-0-8b-2e / repeated_prefix / radix_only: TTFT_CV>50% (latency mean=1061.39 ms, p50=1048.02 ms, p95=1185.40 ms, max=1573.32 ms at request #6)
- huihui-moe-0-8b-2e / repeated_prefix / paged_radix: TTFT_CV>50% (latency mean=2032.00 ms, p50=2004.49 ms, p95=2259.67 ms, max=2724.32 ms at request #97)
- huihui-moe-0-8b-2e / unrelated_prompts / off_off: TTFT_CV>50% (latency mean=1022.20 ms, p50=970.57 ms, p95=1317.13 ms, max=1784.40 ms at request #39)
- huihui-moe-0-8b-2e / unrelated_prompts / radix_only: TTFT_CV>50%, MAX>2xP50, 1 req>2x median (latency mean=1019.59 ms, p50=966.69 ms, p95=1264.32 ms, max=2758.98 ms at request #1)
- huihui-moe-0-8b-2e / unrelated_prompts / paged_radix: TTFT_CV>50%, MAX>2xP50, 1 req>2x median (latency mean=1454.61 ms, p50=1387.73 ms, p95=1725.21 ms, max=3009.80 ms at request #69)
- lfm2-5-350m / repeated_prefix / off_off: MAX>2xP50, 1 req>2x median (latency mean=349.53 ms, p50=338.29 ms, p95=394.86 ms, max=712.75 ms at request #20)
- lfm2-5-350m / repeated_prefix / paged_only: MAX>2xP50, 1 req>2x median (latency mean=583.20 ms, p50=560.51 ms, p95=674.33 ms, max=1133.20 ms at request #62)
- lfm2-5-350m / repeated_prefix / paged_radix: TTFT_CV>50% (latency mean=575.68 ms, p50=552.42 ms, p95=661.19 ms, max=1076.56 ms at request #32)
- lfm2-5-350m / unrelated_prompts / paged_only: LAT_CV>25%, MAX>2xP50, 2 req>2x median (latency mean=478.55 ms, p50=462.81 ms, p95=535.56 ms, max=1522.85 ms at request #66)
- lfm2-5-350m / unrelated_prompts / radix_only: TTFT_CV>50%, MAX>2xP50, 1 req>2x median (latency mean=339.53 ms, p50=331.21 ms, p95=367.91 ms, max=874.09 ms at request #32)
- lfm2-5-350m / unrelated_prompts / paged_radix: TTFT_CV>50% (latency mean=444.57 ms, p50=437.03 ms, p95=481.77 ms, max=807.08 ms at request #66)
- qwen3-5-0-8b / repeated_prefix / radix_only: TTFT_CV>50%, MAX>2xP50, 1 req>2x median (latency mean=771.29 ms, p50=753.41 ms, p95=866.18 ms, max=1597.46 ms at request #78)
- qwen3-5-0-8b / repeated_prefix / paged_radix: TTFT_CV>50% (latency mean=1050.55 ms, p50=1012.86 ms, p95=1310.90 ms, max=2003.76 ms at request #32)
- qwen3-5-0-8b / unrelated_prompts / radix_only: TTFT_CV>50% (latency mean=817.69 ms, p50=792.19 ms, p95=955.18 ms, max=1342.64 ms at request #13)
- qwen3-5-0-8b / unrelated_prompts / paged_radix: TTFT_CV>50% (latency mean=953.20 ms, p50=935.73 ms, p95=1155.20 ms, max=1259.73 ms at request #40)

## Comparison with the original 10-request run

The original run is retained under `artifacts/aiperf_cache/` and was not overwritten. Key differences below are expected from increasing request count from 10 to 100 with the 12-row datasets.

| Model | Workload | Mode | TTFT avg ms (10 -> 100) | Latency avg ms (10 -> 100) | Out tok/s (10 -> 100) | Original radix hit % (lookups) | Validation radix hit % (lookups) |
|---|---|---|---|---|---|---|---|
| huihui-moe-0-8b-2e | repeated_prefix | off_off | 53.09 -> 56.58 | 1009.77 -> 1109.25 | 31.63 -> 28.80 | - | - |
| huihui-moe-0-8b-2e | repeated_prefix | paged_only | 96.77 -> 102.62 | 2148.67 -> 2162.32 | 14.88 -> 14.78 | - | - |
| huihui-moe-0-8b-2e | repeated_prefix | radix_only | 21.87 -> 3.00 | 904.54 -> 1061.39 | 35.32 -> 30.09 | 91.7% (12 lookups) | 99.1% (110 lookups) |
| huihui-moe-0-8b-2e | repeated_prefix | paged_radix | 42.84 -> 3.36 | 2028.08 -> 2032.00 | 15.76 -> 15.73 | 91.7% (12 lookups) | 99.1% (110 lookups) |
| huihui-moe-0-8b-2e | unrelated_prompts | off_off | 40.90 -> 50.36 | 911.23 -> 1022.20 | 35.05 -> 31.24 | - | - |
| huihui-moe-0-8b-2e | unrelated_prompts | paged_only | 76.33 -> 66.80 | 1573.77 -> 1575.08 | 20.31 -> 20.29 | - | - |
| huihui-moe-0-8b-2e | unrelated_prompts | radix_only | 44.38 -> 3.94 | 958.27 -> 1019.59 | 33.33 -> 31.33 | 0.0% (12 lookups) | 89.1% (110 lookups) |
| huihui-moe-0-8b-2e | unrelated_prompts | paged_radix | 68.05 -> 3.81 | 1537.57 -> 1454.61 | 20.78 -> 21.97 | 0.0% (12 lookups) | 89.1% (110 lookups) |
| lfm2-5-350m | repeated_prefix | off_off | 22.51 -> 23.98 | 320.63 -> 349.53 | 99.28 -> 91.07 | - | - |
| lfm2-5-350m | repeated_prefix | paged_only | 26.94 -> 28.86 | 577.41 -> 583.20 | 55.23 -> 54.69 | - | - |
| lfm2-5-350m | repeated_prefix | radix_only | 8.08 -> 2.81 | 309.17 -> 327.83 | 102.94 -> 97.06 | 91.7% (12 lookups) | 99.1% (110 lookups) |
| lfm2-5-350m | repeated_prefix | paged_radix | 13.94 -> 2.90 | 508.41 -> 575.68 | 62.72 -> 55.40 | 91.7% (12 lookups) | 99.1% (110 lookups) |
| lfm2-5-350m | unrelated_prompts | off_off | 16.58 -> 16.77 | 331.83 -> 343.57 | 95.94 -> 92.61 | - | - |
| lfm2-5-350m | unrelated_prompts | paged_only | 28.02 -> 20.28 | 424.26 -> 478.55 | 75.13 -> 66.59 | - | - |
| lfm2-5-350m | unrelated_prompts | radix_only | 16.23 -> 2.97 | 339.05 -> 339.53 | 93.83 -> 93.72 | 0.0% (12 lookups) | 89.1% (110 lookups) |
| lfm2-5-350m | unrelated_prompts | paged_radix | 18.18 -> 3.19 | 401.50 -> 444.57 | 79.34 -> 71.67 | 0.0% (12 lookups) | 89.1% (110 lookups) |
| qwen3-5-0-8b | repeated_prefix | off_off | 416.76 -> 415.17 | 1137.41 -> 1192.41 | 28.09 -> 26.80 | - | - |
| qwen3-5-0-8b | repeated_prefix | paged_only | 496.04 -> 428.05 | 1449.73 -> 1443.96 | 22.04 -> 22.13 | - | - |
| qwen3-5-0-8b | repeated_prefix | radix_only | 32.18 -> 3.57 | 775.13 -> 771.29 | 41.19 -> 41.39 | 91.7% (12 lookups) | 99.1% (110 lookups) |
| qwen3-5-0-8b | repeated_prefix | paged_radix | 31.89 -> 3.59 | 991.09 -> 1050.55 | 32.23 -> 30.40 | 91.7% (12 lookups) | 99.1% (110 lookups) |
| qwen3-5-0-8b | unrelated_prompts | off_off | 190.43 -> 193.06 | 917.24 -> 967.74 | 34.82 -> 33.00 | - | - |
| qwen3-5-0-8b | unrelated_prompts | paged_only | 200.69 -> 199.30 | 1162.45 -> 1127.67 | 27.48 -> 28.32 | - | - |
| qwen3-5-0-8b | unrelated_prompts | radix_only | 191.59 -> 6.82 | 966.36 -> 817.69 | 33.05 -> 39.04 | 0.0% (12 lookups) | 89.1% (110 lookups) |
| qwen3-5-0-8b | unrelated_prompts | paged_radix | 193.65 -> 6.89 | 1067.12 -> 953.20 | 29.93 -> 33.50 | 0.0% (12 lookups) | 89.1% (110 lookups) |

Interpretation: the original 12 total requests consumed each 12-row dataset entry once, while the validation run consumes 110 total requests and cycles the 12-record dataset about 9.2 times. In particular, unrelated-prompt radix cells change from unique misses to repeated exact-prompt hits after wrap-around; repeated-prefix profiling was already served after warmup cache fill, and the new run mostly increases steady-state sample count.

## Interpretation guardrails

- All 24 cells completed with zero request errors, complete GPU telemetry, and validated cold starts; no execution failures occurred.
- Radix-enabled repeated-prefix measurements demonstrate steady-state prefix reuse after warmup; they do not measure cold first-token latency for the very first prompt in the profiling phase.
- Because both datasets contain only 12 entries, unrelated-prompt radix measurements after wrap-around are not a valid no-reuse/miss workload. Claims about radix overhead on unrelated prompts must be based on runs that prevent exact-prompt cycling or on a larger deterministic dataset.
- PagedAttention measurements cover the configured unbounded pool (`max_blocks=null`); no capacity-driven eviction was exercised. `freed_blocks` measures release-to-pool transitions, while `reused_blocks` measures pool reallocation.
- This is a single run per cell on one RTX 2050 with serialized concurrency 1; variability statistics are descriptive, not a significance test.
