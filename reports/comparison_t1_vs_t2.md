# Evaluation Comparison: `T=1` vs `T=2` (`--loop-passes`)

Evaluated on `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` + `looped-qwen38-bonsai-agent-sidecar.gguf` + `looped-qwen38-bonsai-agent-sidecar.blk64_lora.gguf` (`llama-server`, `--spec-type draft-mtp --spec-draft-n-max 8`, `YaRN` / `coding_262k_default`, `temp=0.6`, `top_p=0.95`, `top_k=20`).

> **Token Cap Note:** Reasoning benchmarks used generation caps of **`24,576` tokens** (`LiveCodeBench v6`, `GPQA Diamond`) and **`16,384` tokens** (`AIME 2024`, `AIME 2025`, `HumanEval+`, `HumanEvalFix`, `MBPP+`). Long `<think>` chains hit these caps on harder items (`T=1` logged `70/175` think truncations on `LiveCodeBench v6`, `56/198` on `GPQA Diamond`, `11/30` on `AIME 2024`, `12/30` on `AIME 2025`).

| Benchmark | Total Tasks | Token Cap | `T=1` Passed | `T=1` Pass Rate | `T=1` Avg Tokens | `T=1` Think Truncated | `T=2` Pass Rate | Delta (`T=2 - T=1`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **LiveCodeBench v6** | 175 | 24,576 | 106 | 60.57% | 13,699.9 | 70 | **62.29%** | **+1.72 pp** |
| **GPQA Diamond** | 198 | 24,576 | 150 | 75.76% | 12,926.0 | 56 | **76.26%** | **+0.50 pp** |
| **AIME 2024** | 30 | 16,384 | 20 | 66.67% | 9,968.3 | 11 | **63.33%** | -3.34 pp |
| **AIME 2025** | 30 | 16,384 | 18 | 60.00% | 9,068.7 | 12 | **70.00%** | **+10.00 pp** |
| **HumanEval+ Direct** | 164 | 16,384 | 151 | 92.07% | 326.4 | 0 | **90.24%** | -1.83 pp |
| **HumanEvalFix `<think>`** | 164 | 16,384 | 162 | 98.78% | 2,430.9 | 6 | **96.95%** | -1.83 pp |
| **MBPP+ Direct** | 378 | 16,384 | 294 | 77.78% | 301.9 | 0 | **76.72%** | -1.06 pp |
| **MBPP+ `<think>`** | 378 | 16,384 | 308 | 81.48% | 2,843.9 | 20 | **79.89%** | -1.59 pp |

## Practical Routing Guidance
- **Use `--loop-passes 1` (fast default)** for day-to-day interactive coding, short-horizon tool calls, and `HumanEval+` / `MBPP+` style synthesis (`64` effective layers, higher throughput, and stronger direct-mode pass rates).
- **Use `--loop-passes 2 --loop-cd-omega 0.15 --loop-cd-think-only`** for multi-step math, competition programming, and complex scientific reasoning (`LiveCodeBench v6`: `+1.72 pp`, `GPQA Diamond`: `+0.50 pp`, `AIME 2025`: `+10.00 pp`).
