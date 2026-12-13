# Long-Context Needle-in-a-Haystack (`64K–1M`) & Parity Summary

Source: `reports/niah_report.json` and `reports/looped_parity_report.json`.

## 1. `64K–1M` NIAH Summary (`12/12` Pass)

### PyTorch Reference Looped Model (`64K`, `T=1, 2, 3`)
- Context: `65,536` (`coding_262k_default`, no YaRN)
- Depths (`0.1`, `0.5`, `0.9`): **`1.0` (`100%`) across `T=1`, `T=2`, and `T=3`** (`0%` drop).

### `llama-server` (`PTQ1_0-mtp.gguf` + `blk64_lora.gguf` + `draft-mtp`)

| Context Length | Preset | KV Cache | YaRN Scale | `d=0.1` | `d=0.5` | `d=0.9` | Result |
|---:|---|---|---:|:---:|:---:|:---:|---:|
| `65,536` (64K) | `coding_262k_default` | `f16` | `1.0` (none) | Pass (`AGENT-PASSKEY-252745`) | Pass (`AGENT-PASSKEY-709382`) | Pass (`AGENT-PASSKEY-255368`) | **3/3** |
| `262,144` (256K) | `coding_262k_default` | `f16` | `1.0` (none) | Pass (`AGENT-PASSKEY-848992`) | Pass (`AGENT-PASSKEY-120482`) | Pass (`AGENT-PASSKEY-720049`) | **3/3** |
| `524,288` (512K) | `long_512k_yarn` | `q8_0` | `2.0` (`orig_ctx=262144`) | Pass (`AGENT-PASSKEY-252745`) | Pass (`AGENT-PASSKEY-709382`) | Pass (`AGENT-PASSKEY-255368`) | **3/3** |
| `1,048,576` (1M) | `long_1m_yarn` | `q8_0` | `4.0` (`orig_ctx=262144`) | Pass (`AGENT-PASSKEY-252745`) | Pass (`AGENT-PASSKEY-709382`) | Pass (`AGENT-PASSKEY-255368`) | **3/3** |

Total across `64K–1M`: **`12/12` pass (`think_truncated=false` on all 12 cells)**.

## 2. PyTorch vs C++ `T=2` Logit & Generation Parity (`reports/looped_parity_report.json`)
Evaluated on three deterministic greedy prompts (`p1_fib`, `p2_twosum`, `p3_think_math`):
- **Generated token IDs & text (`48` tokens):** Exact 1:1 token match between `pytorch_t2`, `cpp_t2_nocd`, and `cpp_t2_cd_mtp`.
- **Top-1 logprob agreement (`pytorch_t2` vs `cpp_t2_cd_mtp` / `cpp_t2_nocd`):**
  - `p1_fib` (`"```"`): `-0.0486` vs `-0.0493` (`Δ = 0.0007`) / `-0.0475` (`Δ = 0.0011`)
  - `p2_twosum` (`"```"`): `-0.0252` vs `-0.0237` (`Δ = 0.0015`) / `-0.0238` (`Δ = 0.0014`)
  - `p3_think_math` (`" "`): `-0.0048` vs `-0.0043` (`Δ = 0.0005`) / `-0.0043` (`Δ = 0.0005`)
