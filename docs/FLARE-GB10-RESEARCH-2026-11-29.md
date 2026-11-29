# Flare inference on GB10 ×2 — what is left to gain, and what other models can do

Date: 2026-11-29. Hardware: two DGX Spark (GB10, SM121, 121 GiB unified memory each,
200 Gb/s CX7 fabric, one cable per node). Model under test:
`lflare/Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD-Abliterated` (abliterated fork of
`nvidia/Qwen3.8-Flash-Next-FP4-Local`), TP2, core `gb10-tp2-202611291202`.

## Measured baseline (facts, not estimates)

| Configuration | Decode | Notes |
|---|---|---|
| MTP 5, balanced | 27.3 tok/s | first working setup |
| DFlash2 5, balanced | 29.5 tok/s | acceptance 2.7 → 3.7 tokens/round |
| DFlash2 5, throughput scheduler | 29.3 tok/s | no effect at one request |
| **DFlash2 5 + `--force-moe-decode-a16` + `audit`** | **107.5–128.5 tok/s** | current, 4 runs |
| veloGB10, same architecture, EXL3 | 91–138 tok/s | for comparison |

Quality on the owner's role-play benchmark: **5/5 single stream, 19/20 at concurrency 4**.

What the numbers say: `--force-moe-decode-a16` is responsible for essentially all of the
gain (×3.9). DFlash2 alone gave ×1.08. The A16 win matches the diagnosis — before it the
GPU sat at 96% utilisation drawing ~30 W from a ~140 W envelope, i.e. the routed experts
were not filling the tensor cores.

**Not measured yet** (do not assume): prefill throughput, TTFT, throughput at concurrency 4,
effect of `audit` without A16, effect of `shard-hyperconnections` or `native-dense-activations`.

## Levers still untried, with expected size

### 1. `--shard-hyperconnections` (export-time; needs re-export)

The model's 4 hyperconnection mixers are replicated across both ranks today. Sharding them
with a BF16 gate-logit all-reduce moves that work onto the fabric instead of duplicating it
per rank. Qwen3.8 Flash is named in the flag's own documentation as the target.
**Expected: a few percent on decode; possibly more on prefill**, where the mixers appear once
per layer. Requires TP2 — satisfied. Cost: one export (~35 min without `audit`).

### 2. `--native-dense-activations` (export-time)

Uses A8 activations for FP8 and A4 for FP4 weights in dense projections instead of auto
precision. This targets the *dense* half of the model (attention, shared experts, merger),
which A16 did not touch. Dense projections are a large share of per-token work in a 48-layer
model with 10-of-512 routing.
**Expected: 5–15% decode if the dense path is currently the limiter.** Risk: a small accuracy
change; must re-run the role-play benchmark.

### 3. `--mixed-prefill` (export-time)

Captures graphs that combine prompt prefill with decode or verification, so a long prompt does
not stall other requests. This is a **latency-under-load** lever, not a single-stream speed
lever. Value depends entirely on whether you serve several concurrent long-prompt requests.
Not yet measured; **must measure prefill first** to know if it matters.

### 4. `--mtp-adaptive-verification` already on; tune its alpha

`--mtp-adaptive-verification-alpha` (serve-time) biases verification width toward longer or
shorter prefixes. Current acceptance is 3.7 of 5 drafts. Pushing alpha below 1 favours longer
prefixes — worth one A/B at fixed prompt set, no re-export needed.

### 5. Prefix cache (serve-time, no re-export)

`--prefix-cache-memory`, `--prefix-cache-disk`, `--lossless-kv-compression`, `--prefix-cache-pool`.
For a chat/agent workload with a long shared system prompt, `--prefix-cache-memory 16G` removes
repeated prefill of that prefix. **This is likely the largest real-world win** for agent traffic,
and it costs nothing at export time. Today prefix caching is off (`Join host prefix stores: none`).

### 6. `--lock-gpu-clocks` (export-time, tuning only)

Locks clocks during autotuning so kernel measurements are comparable. It improves the *quality
of the tuning*, not runtime speed directly. Cheap to add to the next export.

### 7. What is NOT worth trying

- **`--scheduler-policy throughput`** — measured, no effect at concurrency 1.
- **7 draft tokens** — the core captured 5; runtime refuses more. Would need an export with
  `--mtp-draft-tokens 7`, and at 3.7/5 acceptance the headroom is small.
- **`--roce-ring` / `--roce-chain` / `--roce-switch-only`** — with two ranks all three are
  equivalent (each rank is its own neighbour), confirmed in `roce_fabric.rs`.
- **`--autotune-effort audit` alone** — cost +29 min of export; its separate contribution is
  unmeasured. Test it only together with another change.

## Honest ceiling estimate for this model

At 128 tok/s the GPU reports 96% utilisation. If the dense path is indeed the remaining
limiter, levers 1+2 together might reach **140–160 tok/s**. Beyond that, the limit is the
27B-class model at 3.05 bpw on two GB10s — not a tuning problem. Do not expect veloGB10's
best-case 138 tok/s to be exceeded by much.

## What other models can do on this hardware

From `hyperflare-recipes` (15 recipes). Only models whose weights fit two nodes (121 GiB each,
~100 GiB usable after the OS and KV) are listed; rank counts are the recipe's supported TP2
variants.

| Recipe | Weights | TP | Context | Speculation | Practical note |
|---|---|---|---|---|---|
| `gemma4` E4B NVFP4 | 7.6 GB | 1,2,4 | 262k | — | fits one node; expect very high tok/s, worst quality |
| `gemma4` 12B NVFP4 | 8.7 GB | 1,2,4 | 262k | — | one node, strong speed/quality point |
| `gemma4` 26B-A4B NVFP4 | 17.5 GB | 1,2,4 | 262k | — | MoE, one node |
| `gemma4` 31B NVFP4 | 30.4 GB | 1,2,4 | 262k | — | dense, one node |
| `qwen38_dense` 27B NVFP4 | 20.4 GB | 1 | 262k | — | dense Qwen3.8; single-GPU only |
| `nemotron_h` Bolt 74B-A9B | 22.4 GB | 1,2 | 262k | — | 9B active, MoE; TP2 possible |
| `qwen38` Flash Next | 95.3 GB | 1,2,4 | 262k | **dflash2** | **the model measured here** |
| `nemotron_h` Super-VL 120B-A12B | 69.8 GB | 1,2 | 262k | — | 12B active, vision |
| `deepseek4` V4-Flash-Vision | 149.4 GB | 2,4 | 1M | — | needs TP2+, 1M context |
| `mimo_v2` MiMo-V2.6-Flash | 161.0 GB | 2,4,8 | 1M | — | TP2 fits; 8 unsupported on 2 nodes |
| `glm53` GLM-5.3-Flash FP4 | 165.2 GB | 1,2,4 | 1M | — | TP2 tight; 1M context |
| `minimax_m3` MiniMax-M3.1 | 235.1 GB | 4 | 1M | dspark | **needs 4 GPUs** — 2 GB10s cannot |
| `kimi31` Kimi-K3.1-Pro | 1454 GB | 8,16 | 1M | dflash2, dspark | **needs 4+ nodes** |

Everything above `deepseek4` in that table exceeds one node's memory and needs TP2 with
tight KV budgets; everything below needs more than two nodes.

### Realistic expectations per class

Reasoning from the measured point: 95 GB / TP2 / 10-of-512 MoE = 128 tok/s with A16.
The decode cost per token scales with **active** parameters, not total.

| Class | Example | Active params | Expected decode (TP2, A16) |
|---|---|---|---|
| MoE, ~9–12B active | Nemotron Bolt 74B-A9B, Super-VL 120B-A12B | 9–12B | **100–150 tok/s** — same order as now |
| MoE, ~3–4B active | Gemma-4 26B-A4B | ~4B | **250–400 tok/s** (single node) |
| Dense, 27–31B | Gemma-4 31B, Qwen3.8-27B | 27–31B all active | **40–70 tok/s** — dense is always slower than MoE at equal size |
| MoE, 1M context | GLM-5.3-Flash, DeepSeek-V4-Flash | — | 60–120 tok/s, but prefill and KV dominate |

These are extrapolations from one measured point, not measurements. Each needs its own export
(35–60 min) and its own quality run.

### The cheapest experiment with the largest information gain

`gemma4` 12B NVFP4 (8.7 GB, TP1): exports in a fraction of the time, fits on one node, and
gives a **single-node reference point** for what Flare's kernels can do without the fabric.
That separates "Flare is slow" from "TP2 over one cable is slow" — a question this whole
investigation could not answer with only the 95 GB model.

## Recommended order

1. **Prefix cache for agent traffic** (serve-time only, no export): measure TTFT on a repeated
   long system prompt. Largest practical win, zero export cost.
2. **`--shard-hyperconnections`** re-export: named directly at this model, TP2-ready.
3. **`--native-dense-activations`** re-export, then re-run the role-play benchmark to prove
   quality held.
4. **Single-node `gemma4` 12B** as a reference point for kernel efficiency.
5. Only then consider larger models (Nemotron 120B-A12B fits TP2 and keeps the 100–150 tok/s
   class of speed).
