# Nerona AIPerf cache matrix

Metrics collected from AIPerf `profile_export_aiperf.json` plus server
`/diagnostics` after each benchmark cell. GPU memory values are MiB.
Deltas are relative to the `off_off` baseline for the same model/workload.

| Model | Workload | Mode | TTFT avg ms | TTFT Δ% | ITL ms | Out tok/s | Latency ms | Lat Δ% | Radix hit % | Reused tok | Paged peak/alloc/reused/freed/COW | Peak GPU alloc/res MiB |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| lfm2-5-350m | repeated_prefix | off_off | 22.51 | 0.00 | 9.62 | 99.28 | 320.63 | 0.00 | - | - | - | 692.7/746.0 |
| lfm2-5-350m | repeated_prefix | paged_only | 26.94 | 19.66 | 17.76 | 55.23 | 577.41 | 80.09 | - | - | 12/12/131/143/0 | 693.3/750.0 |
| lfm2-5-350m | repeated_prefix | paged_radix | 13.94 | -38.08 | 15.95 | 62.72 | 508.41 | 58.56 | 91.7 | 1598 | 24/24/33/36/18 | 692.5/748.0 |
| lfm2-5-350m | repeated_prefix | radix_only | 8.08 | -64.10 | 9.71 | 102.94 | 309.17 | -3.57 | 91.7 | 1598 | - | 702.8/760.0 |
| lfm2-5-350m | unrelated_prompts | off_off | 16.58 | 0.00 | 10.17 | 95.94 | 331.83 | 0.00 | - | - | - | 688.9/744.0 |
| lfm2-5-350m | unrelated_prompts | paged_only | 28.02 | 68.95 | 12.78 | 75.13 | 424.26 | 27.85 | - | - | 7/7/69/76/0 | 689.1/744.0 |
| lfm2-5-350m | unrelated_prompts | paged_radix | 18.18 | 9.64 | 12.36 | 79.34 | 401.50 | 20.99 | 0.0 | 0 | 56/56/32/35/12 | 699.5/756.0 |
| lfm2-5-350m | unrelated_prompts | radix_only | 16.23 | -2.13 | 10.41 | 93.83 | 339.05 | 2.18 | 0.0 | 0 | - | 698.6/754.0 |
| qwen3-5-0-8b | repeated_prefix | off_off | 416.76 | 0.00 | 23.25 | 28.09 | 1137.41 | 0.00 | - | - | - | 1489.0/1548.0 |
| qwen3-5-0-8b | repeated_prefix | paged_only | 496.04 | 19.02 | 30.76 | 22.04 | 1449.73 | 27.46 | - | - | 12/12/129/141/0 | 1489.6/1548.0 |
| qwen3-5-0-8b | repeated_prefix | paged_radix | 31.89 | -92.35 | 30.94 | 32.23 | 991.09 | -12.86 | 91.7 | 1521 | 23/23/31/34/16 | 1619.5/1682.0 |
| qwen3-5-0-8b | repeated_prefix | radix_only | 32.18 | -92.28 | 23.97 | 41.19 | 775.13 | -31.85 | 91.7 | 1521 | - | 1629.3/1694.0 |
| qwen3-5-0-8b | unrelated_prompts | off_off | 190.43 | 0.00 | 23.45 | 34.82 | 917.24 | 0.00 | - | - | - | 1483.3/1548.0 |
| qwen3-5-0-8b | unrelated_prompts | paged_only | 200.69 | 5.39 | 31.02 | 27.48 | 1162.45 | 26.73 | - | - | 7/7/69/76/0 | 1483.6/1550.0 |
| qwen3-5-0-8b | unrelated_prompts | paged_radix | 193.65 | 1.69 | 28.18 | 29.93 | 1067.12 | 16.34 | 0.0 | 0 | 56/56/29/32/9 | 1721.2/1784.0 |
| qwen3-5-0-8b | unrelated_prompts | radix_only | 191.59 | 0.61 | 24.99 | 33.05 | 966.36 | 5.36 | 0.0 | 0 | - | 1720.9/1784.0 |
| huihui-moe-0-8b-2e | repeated_prefix | off_off | 53.09 | 0.00 | 30.86 | 31.63 | 1009.77 | 0.00 | - | - | - | 1670.3/1688.0 |
| huihui-moe-0-8b-2e | repeated_prefix | paged_only | 96.77 | 82.28 | 66.19 | 14.88 | 2148.67 | 112.79 | - | - | 12/12/129/141/0 | 1673.7/1682.0 |
| huihui-moe-0-8b-2e | repeated_prefix | paged_radix | 42.84 | -19.30 | 64.04 | 15.76 | 2028.08 | 100.85 | 91.7 | 1521 | 23/23/31/34/16 | 1692.6/1704.0 |
| huihui-moe-0-8b-2e | repeated_prefix | radix_only | 21.87 | -58.81 | 28.47 | 35.32 | 904.54 | -10.42 | 91.7 | 1521 | - | 1782.3/1804.0 |
| huihui-moe-0-8b-2e | unrelated_prompts | off_off | 40.90 | 0.00 | 28.08 | 35.05 | 911.23 | 0.00 | - | - | - | 1661.5/1674.0 |
| huihui-moe-0-8b-2e | unrelated_prompts | paged_only | 76.33 | 86.62 | 48.30 | 20.31 | 1573.77 | 72.71 | - | - | 7/7/69/76/0 | 1662.3/1674.0 |
| huihui-moe-0-8b-2e | unrelated_prompts | paged_radix | 68.05 | 66.37 | 47.40 | 20.78 | 1537.57 | 68.73 | 0.0 | 0 | 56/56/29/32/9 | 1751.5/1768.0 |
| huihui-moe-0-8b-2e | unrelated_prompts | radix_only | 44.38 | 8.50 | 29.48 | 33.33 | 958.27 | 5.16 | 0.0 | 0 | - | 1749.0/1764.0 |
