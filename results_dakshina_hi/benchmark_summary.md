# Architecture Benchmark Report — `Dakshina Hindi (hi)`

- **Hardware:** `AMD Instinct MI300X VF`
- **Decoding:** Batched Greedy (`k=1`) & Unified Beam Search (`k=3`, Wu et al. length penalty `alpha=0.6`)

## Summary Table

| Model | Params | Best Val Acc (%) | Greedy Test Acc (%) | Beam-3 Test Acc (%) | CER (%) | Short (<=5) | Medium (6-10) | Long (>10) | Avg Epoch (s) | Greedy Latency (ms/w) | Peak VRAM (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Vanilla BiLSTM (2014) | 3,581,379 | 36.19 | 36.87 | 36.23 | 19.00 | 40.25% | 36.28% | 26.16% | 10.1 | 1.439 | 276 |
| BiLSTM + Bahdanau Attn (2015) | 4,345,411 | 44.54 | 42.43 | 40.32 | 15.66 | 40.80% | 42.93% | 44.73% | 14.3 | 0.587 | 507 |
| Transformer Sinusoidal (2017+) | 3,131,395 | 49.24 | 48.36 | 49.02 | 14.53 | 48.19% | 48.38% | 48.95% | 7.2 | 0.249 | 420 |
| xLSTM Hybrid m+s (2024) | 2,408,891 | 46.83 | 46.53 | 46.78 | 15.00 | 45.28% | 46.74% | 50.63% | 41.6 | 0.598 | 436 |
| Transformer RoPE (Modern) | 3,131,395 | 49.82 | 49.00 | 49.76 | 14.44 | 48.66% | 49.18% | 48.52% | 7.7 | 0.279 | 389 |
| xLSTM Pure mLSTM (2024) | 3,110,195 | 47.45 | 46.98 | 47.56 | 15.47 | 46.31% | 47.18% | 48.10% | 15.6 | 0.311 | 448 |
