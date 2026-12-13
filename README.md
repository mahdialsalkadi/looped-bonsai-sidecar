# Looped Ternary-Bonsai-2.5-27B Agent Sidecar

Depth-recurrent (`T=2`) Looped Gated Workspace sidecar + Floodgates MTP (`blk.64`) LoRA for **`prism-ml/Ternary-Bonsai-2.5-27B-GGUF`**, keeping the 1.58-bit (`PTQ1_0`) base model weights completely frozen while enabling dynamic latent recurrence over middle layers `24..39`.

- **Hugging Face Model & GGUF Artifacts:** [`huggingface.co/ikxn5/looped-bonsai-sidecar`](https://huggingface.co/ikxn5/looped-bonsai-sidecar)
- **GitHub Patches, Configs & Reports:** [`github.com/mahdialsalkadi/looped-bonsai-sidecar`](https://github.com/mahdialsalkadi/looped-bonsai-sidecar)

---

## 1. Overview & Architecture

| Component | Details |
|---|---|
| **Base Model** | `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` (`6.23 GB`, `PTQ1_0`, Qwen3.5 hybrid: `48` Gated DeltaNet + `16` full-attention layers + `1` MTP layer `blk.64`) |
| **Loop Sidecar** | `looped-qwen38-bonsai-agent-sidecar.gguf` (`545.21 MB`, `1,418` tensors: `F16` All-Layer `r=32` LoRA + `F32` gates, `token_embd.weight` excluded) |
| **Recurrent Core** | Loops middle layers **`24..39`** (`T=1` = `64` effective layers, `T=2` = `80` effective layers), with gated workspace blend (`--loop-cd-omega 0.15 --loop-cd-think-only`) |
| **Floodgates MTP LoRA** | `looped-qwen38-bonsai-agent-sidecar.blk64_lora.gguf` (`15.86 MB`, `16` `F16` tensors for `--spec-type draft-mtp`) |
| **Native Runtime Support** | `patches/looped_bonsai_llama_cpp.patch` (+ optional `patches/vulkan_ptq1_opt.patch` for AMD RDNA2 Vulkan) on `PrismML-Eng/llama.cpp` |

### Practical Routing Note (`--loop-passes 1` vs `--loop-passes 2`)
- **Fast daily coding & tool calling (`--loop-passes 1`):** `64` effective layers. Higher throughput and stronger pass rates on short-horizon coding (`HumanEval+ Direct`: `92.07%`, `HumanEvalFix <think>`: `98.78%`, `MBPP+ Direct`: `77.78%`, `MBPP+ <think>`: `81.48%`).
- **Hard math & algorithmic reasoning (`--loop-passes 2 --loop-cd-omega 0.15 --loop-cd-think-only`):** `80` effective layers with think-only contrastive loop guidance. Improves multi-step reasoning (`LiveCodeBench v6`: `60.57% → 62.29%`, `GPQA Diamond`: `75.76% → 76.26%`, `AIME 2025`: `60.00% → 70.00%`).

---

## 2. Benchmarks & Verification

### 8-Suite Reasoning & Coding (`T=1` vs `T=2`)
Evaluated on `llama-server` (`draft-mtp`, `temp=0.6`, `top_p=0.95`, `top_k=20`). Generation caps were **`24,576` tokens** (`LiveCodeBench v6`, `GPQA Diamond`) and **`16,384` tokens** (`AIME 2024`, `AIME 2025`, `HumanEval+`, `HumanEvalFix`, `MBPP+`), so long `<think>` chains hit length caps on the hardest tasks (`T=1` had `70/175` think truncations on `LiveCodeBench v6`, `56/198` on `GPQA Diamond`, `11/30` on `AIME 2024`, `12/30` on `AIME 2025`). Full table: [`reports/comparison_t1_vs_t2.md`](reports/comparison_t1_vs_t2.md).

| Benchmark | Tasks | Token Cap | `T=1` Pass Rate | `T=2` Pass Rate | Delta |
|---|---:|---:|---:|---:|---:|
| **LiveCodeBench v6** | 175 | 24,576 | 60.57% (`106/175`) | **62.29%** | **+1.72 pp** |
| **GPQA Diamond** | 198 | 24,576 | 75.76% (`150/198`) | **76.26%** | **+0.50 pp** |
| **AIME 2024** | 30 | 16,384 | **66.67%** (`20/30`) | 63.33% | -3.34 pp |
| **AIME 2025** | 30 | 16,384 | 60.00% (`18/30`) | **70.00%** | **+10.00 pp** |
| **HumanEval+ Direct** | 164 | 16,384 | **92.07%** (`151/164`) | 90.24% | -1.83 pp |
| **HumanEvalFix `<think>`** | 164 | 16,384 | **98.78%** (`162/164`) | 96.95% | -1.83 pp |
| **MBPP+ Direct** | 378 | 16,384 | **77.78%** (`294/378`) | 76.72% | -1.06 pp |
| **MBPP+ `<think>`** | 378 | 16,384 | **81.48%** (`308/378`) | 79.89% | -1.59 pp |

### Long-Context `64K–1M` NIAH (`12/12` Pass) & PyTorch/C++ Parity
- **NIAH (`64K–1M`):** **`12/12` pass** across depths `0.1`, `0.5`, `0.9` at `65,536` (`coding_262k_default`, `f16` KV), `262,144` (`coding_262k_default`, `f16` KV), `524,288` (`long_512k_yarn`, YaRN `factor=2.0`, `q8_0` KV), and `1,048,576` (`long_1m_yarn`, YaRN `factor=4.0`, `q8_0` KV) with zero think truncation ([`reports/niah_summary.md`](reports/niah_summary.md), [`reports/niah_report.json`](reports/niah_report.json)).
- **PyTorch Reference `64K` NIAH (`T=1, 2, 3`):** `1.0` (`3/3` depths) across all loop counts (`0%` drop).
- **PyTorch vs C++ `T=2` Parity (`reports/looped_parity_report.json`):** Exact 48-token greedy sequence match across all three test prompts (`p1_fib`, `p2_twosum`, `p3_think_math`), with top-1 logprob delta **`Δ 0.0005–0.0014`** (`pytorch_t2` vs `cpp_t2_nocd`: `0.0011`, `0.0014`, `0.0005`; `cpp_t2_cd_mtp`: `0.0007`, `0.0015`, `0.0005`).

### AMD BC-250 Vulkan (`16 GB` Unified Memory, Mesa RADV)
With `patches/vulkan_ptq1_opt.patch` (`mul_mat_vec_ptq1_0.comp`, `mul_mm.comp`, `mul_mm_funcs.glsl`, `ggml-vulkan.cpp`, `speculative.cpp`) at `T=2` (`--spec-draft-n-max 1 -c 24576 -ctk f16 -ctv f16 -ub 1024`, [`reports/bc250_vulkan_results.md`](reports/bc250_vulkan_results.md)):
- **Decode median (`c1`):** **`19.54 tok/s`** (`21.45 tok/s` peak), up from `4.75 tok/s` baseline (**4.11×**).
- **Agentic tool-calling (`enable_thinking=true`, `tools=[...]`):** **`21.13–22.31 tok/s`** decode (`83.2%–95.6%` MTP acceptance), **`19.39 tok/s`** during 1,024-token `<think>` reasoning.
- **Big-prompt prefill & retrieval (`2.8K–16.6K` tokens):** **`112–116 tok/s`** prompt eval (`9,160`-token repo bugfix via `edit_file` + `3/3` needle retrieval up to `16,559` tokens at `12.86 GiB` unified RAM).

---

## 3. Build & Run

### Clone & Apply Patches (`PrismML-Eng/llama.cpp`)

Base commit verified with `git apply --check`: `41c86f7d6d0ab27c5d0529958d7ee7aa3091309f`.

```bash
git clone https://github.com/PrismML-Eng/llama.cpp.git prism-llama.cpp
cd prism-llama.cpp
git checkout 41c86f7d6d0ab27c5d0529958d7ee7aa3091309f

# Apply Looped-Bonsai C++/ggml sidecar runtime support
git apply ../patches/looped_bonsai_llama_cpp.patch

# Optional (recommended for AMD RDNA2 / BC-250 Vulkan):
git apply ../patches/vulkan_ptq1_opt.patch
```

### Build (`CUDA` or `Vulkan`)

```bash
# CUDA build
cmake -B build-cuda -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda --target llama-server -j"$(nproc)"

# Vulkan build (AMD BC-250 / RDNA2 / Mesa RADV)
cmake -B build-vulkan -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-vulkan --target llama-server -j"$(nproc)"
```

### Run `llama-server`

Download `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` from [`prism-ml/Ternary-Bonsai-2.5-27B-GGUF`](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) and the sidecar files from [`ikxn5/looped-bonsai-sidecar`](https://huggingface.co/ikxn5/looped-bonsai-sidecar).

**`T=1` (Fast daily coding / tool calling):**
```bash
./build-cuda/bin/llama-server \
  -m Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf \
  --loop-sidecar looped-qwen38-bonsai-agent-sidecar.gguf \
  --lora looped-qwen38-bonsai-agent-sidecar.blk64_lora.gguf \
  --loop-passes 1 \
  -c 262144 -ngl 99 -fa on -ctk f16 -ctv f16 \
  --spec-type draft-mtp --spec-draft-n-max 8 \
  --cache-type-k-draft q8_0 --cache-type-v-draft q8_0 \
  --min-p 0 --temp 0.6 --top-p 0.95 --top-k 20 -np 1
```

**`T=2` (Deep math / algorithmic reasoning with think-only contrastive loop guidance):**
```bash
./build-cuda/bin/llama-server \
  -m Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf \
  --loop-sidecar looped-qwen38-bonsai-agent-sidecar.gguf \
  --lora looped-qwen38-bonsai-agent-sidecar.blk64_lora.gguf \
  --loop-passes 2 --loop-cd-omega 0.15 --loop-cd-think-only \
  -c 262144 -ngl 99 -fa on -ctk f16 -ctv f16 \
  --spec-type draft-mtp --spec-draft-n-max 8 \
  --cache-type-k-draft q8_0 --cache-type-v-draft q8_0 \
  --min-p 0 --temp 0.6 --top-p 0.95 --top-k 20 -np 1
```

**AMD BC-250 Vulkan (`16 GB` unified memory, `T=2`, fastest verified settings):**
```bash
radv_enable_unified_heap_on_apu=true ./build-vulkan/bin/llama-server \
  -m Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf \
  --loop-sidecar looped-qwen38-bonsai-agent-sidecar.gguf \
  --lora looped-qwen38-bonsai-agent-sidecar.blk64_lora.gguf \
  --loop-passes 2 --loop-cd-omega 0.15 --loop-cd-think-only \
  -c 24576 -ngl 99 -fa on -ub 1024 -ctk f16 -ctv f16 \
  --spec-type draft-mtp --spec-draft-n-max 1 \
  --cache-type-k-draft q8_0 --cache-type-v-draft q8_0 \
  --min-p 0 --temp 0.6 --top-p 0.95 --top-k 20 -np 1
```

---

## 4. License & Attribution

Released under the **Apache-2.0** license ([`LICENSE`](LICENSE)).
- Base 1.58-bit quantized model: [`prism-ml/Ternary-Bonsai-2.5-27B-GGUF`](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) (Apache-2.0)
- Upstream foundation model: [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) (Apache-2.0)
- C++ / Vulkan runtime patches build on [`PrismML-Eng/llama.cpp`](https://github.com/PrismML-Eng/llama.cpp) (MIT)
