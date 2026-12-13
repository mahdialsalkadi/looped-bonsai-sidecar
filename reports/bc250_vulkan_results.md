# AMD BC-250 (`gfx1013`, 16 GiB Unified GDDR6) Vulkan `PTQ1_0` Optimization Results

All measurements below run `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` + `looped-qwen38-bonsai-agent-sidecar.gguf` (`--loop-passes 2 --loop-cd-omega 0.15 --loop-cd-think-only`) + `looped-qwen38-bonsai-agent-sidecar.blk64_lora.gguf` under `radv_enable_unified_heap_on_apu=true` (Mesa RADV, Wave32, `fp16: 1`, `int dot: 0`).

## 1. Kernel Microbenchmarks (`llama-bench`, base model)
- `pp2`: `13.80` → **`34.17 tok/s`** (**2.48×**)
- `pp4`: `13.55` → **`41.47 tok/s`** (**3.06×**)
- `pp6`: `13.92` → **`20.89 tok/s`** (**1.50×**)
- `pp9`: **`35.87 tok/s`**
- `pp512`: `100.62` → **`186.37 tok/s`** (**1.85×**)
- `tg64`: `13.74` → **`22.22 tok/s`** (**1.62×**)

## 2. `--spec-draft-n-max` Sweep (`-c 24576 -ctk f16 -ctv f16`)

| Run | `--spec-draft-n-max` | Decode `c1` Median (Peak) | `prefill_2048` (`tok/s`) | Short TTFT (`ms`) | MTP Acceptance / Mean Len | Peak Unified RAM (`GiB`) | Notes |
|---|---:|---:|---:|---:|---|---:|---|
| `ctl-0-baseline` | 3 | `4.75` (`6.31`) | `37.7` | `1871.8` | — | `11.71` | `-c 32768 -ctk q8_0 -ctv q4_0`, pre-shader |
| `cand-4-draft1` | 1 | `8.36` (`9.13`) | `57.6` | `4167.1` | — | `12.12` | `-c 24576 -ctk f16 -ctv f16`, pre-shader |
| `opt-draft0` | 0 | `15.37` (`15.41`) | **`119.6`** | **`803.7`** | Disabled | **`11.76`** | Pure target (`123.4 t/s` prompt eval) |
| **`opt-draft1`** | **1** | **`19.54`** (`21.45`) | `80.5` (`97.3` eval) | `3441.4` | `65.0%–94.7%` / `1.65–1.95` | `12.52` | **Fastest decoding configuration** |
| `opt-draft3` | 3 | `15.18` (`18.50`) | `78.4` | `3514.3` | `38.3%–80.4%` / `2.15–3.41` | `12.52` | 3× `blk.64` passes erode gain |
| `opt-draft5` | 5 | `6.85` (`10.11`) | `86.5` | `3463.7` | `24.7%–66.7%` / `2.23–4.33` | `12.90` | `n=6` hits `mul_mm` + 5× draft |
| `opt-draft8-c16k` | 8 | `7.60` (`10.83`, 5 reps) | — | `3494.8` | `15.3%–49.6%` / `2.22–4.91` | `13.04` | `-c 16384`; hit `13.0 GiB` watch on rep 6 (`-c 24576` peaked at `13.08 GiB`) |

## 3. Agentic Settings & Big-Prompt Qualification (`opt-draft1`)
Evaluated at `temp=0.6`, `top_p=0.95`, `top_k=20`, `min_p=0`, `enable_thinking=true`, `--loop-passes 2 --loop-cd-omega 0.15 --loop-cd-think-only`:

| Workload | Prompt Tokens | Prefill (`tok/s`) | Decode (`tok/s`) | MTP Acceptance | Result | Peak Unified RAM (`GiB`) |
|---|---:|---:|---:|---:|---|---:|
| Tool-call Turn 1 (`read_file`) | 568 | 68.97 | **22.31** | 95.56% (`43/45`) | Valid `read_file` tool call | 10.95 |
| Tool-call Turn 2 (`read_file`) | 701 | 31.22 | **21.24** | 83.23% (`134/161`) | Valid follow-up tool call | 11.14 |
| Deep `<think>` reasoning (`1024` tok) | 109 | 25.35 | **19.39** | 66.88% (`410/613`) | `4,201` reasoning chars, no loops | 11.61 |
| Big-prompt repo bug fix (`edit_file`) | 9,160 | **113.31** | **21.13** | 91.34% (`116/127`) | Valid `edit_file` bugfix | 11.66 |
| Needle haystack (4K target) | 2,800 | **112.05** | 19.68 | 93.33% (`14/15`) | `3/3` retrieved | 12.72 |
| Needle haystack (8K target) | 5,482 | **116.39** | 20.25 | 92.31% (`12/13`) | `3/3` retrieved | 12.91 |
| Needle haystack (11K actual) | 10,846 | **116.12** | 19.54 | 92.31% (`12/13`) | `3/3` retrieved | 12.84 |
| Needle haystack (16.5K actual) | 16,559 | **112.18** | 18.48 | 93.75% (`15/16`) | `3/3` retrieved | 12.86 |
