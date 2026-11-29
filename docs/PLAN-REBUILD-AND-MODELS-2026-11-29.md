# Plan: rebuild Qwen3.8 and what to prepare next

Date: 2026-11-29. Baseline to beat: **128 tok/s** single stream, DFlash2 5 drafts,
`--force-moe-decode-a16`, quality 5/5 single stream and 19/20 at concurrency 4.

Target: **150–160 tok/s**. The reference for this exact model on 2× RTX PRO 6000 (SM120,
`JohannesBertens/Qwen3.8-Flash-Next-FLARE-1M-TP2-DFlash2`) is **246 tok/s**; the gap is
memory bandwidth — GDDR7 HBM vs GB10's unified LPDDR5X, not Flare.

## Phase 1 — rebuild Qwen3.8 with the two untried export flags

One export, two flags, so one 35-minute build answers both questions. If the result is bad we
cannot tell which flag hurt; if it is good we keep both. Accept that trade — a 35-minute
bisect is not worth it unless the result is *worse*.

```sh
ignition export /home/q/models/qwen38-csf-visquant \
  --ranks 2 --roce-ring --max-concurrency 4 \
  --speculative-method dflash2 --mtp-draft-tokens 5 \
  --force-moe-decode-a16 \
  --shard-hyperconnections \
  --lock-gpu-clocks
```

Notes:
- `--shard-hyperconnections` needs TP≥2 (satisfied) and moves the 4 replicated hyperconnection
  mixers onto a BF16 gate-logit all-reduce across the fabric.
- `--lock-gpu-clocks` is free at runtime and makes kernel measurements reproducible; it
  should be in every future export.
- **`--autotune-effort audit` deliberately left out.** It cost +29 minutes of the last build
  and its separate contribution was never measured. Add it in phase 2 only if phase 1 moves.

**Success criteria, in order:**
1. Decode ≥ 135 tok/s → the flags helped, keep them.
2. 128–135 → indistinguishable from noise, decide by quality (see below).
3. < 128 → one of the flags hurt; bisect by rebuilding without `--shard-hyperconnections`
   first (the more invasive one).

**Quality gate:** the owner's role-play benchmark must stay at 5/5 single stream and 19/20 at
concurrency 4. Any regression discards the phase regardless of speed.

## Phase 2 — only if phase 1 lands at 135+

Add `--native-dense-activations` (A8 for FP8 / A4 for FP4 dense projections). This is the only
other lever that attacks compute rather than transfer. It changes accuracy, so the quality
gate applies with no exceptions.

## Phase 3 — serve-time wins, no rebuild

These cost nothing to try and should be measured before any further export:

1. **Prefix cache** — today the core reports `Join host prefix stores: none`. For agent traffic
   with a shared system prompt, `--prefix-cache-memory 16G` removes repeated prefill. Measure
   TTFT on the same long prompt twice, cold then warm.
2. **`--mtp-adaptive-verification-alpha`** — A/B at 0.8 / 1.0 / 1.2 on a fixed prompt set.
   Acceptance is currently 3.7 of 5 drafts; the alpha biases verification width.
3. **`--lossless-kv-compression cpu`** — only if KV pressure appears with several long contexts.

## Phase 4 — the honest ceiling test

If phase 1+2 do not reach 150, the limiter is memory bandwidth, not tuning. Prove it rather
than guess: export `gemma4` 12B NVFP4 (8.7 GB, TP1) and measure it alone on one node. That
gives Flare's single-node kernel reference with no fabric in the path. If a 12B dense model
also lands far below expectation, the conclusion is "Flare's kernels on SM121 are the limit",
and no further Qwen3.8 tuning will help.

## Models we can prepare ourselves

Requirement was: released ≥ Sept 2026, abliterated where possible, maximal efficiency on
TP2 × 2 DGX Spark. A model is only *preparable* if a recipe accepts its architecture **and**
its quantization format (`modelopt MIXED_PRECISION` for most recipes). Verified against the
15 recipes in `hyperflare-recipes`.

### Confirmed preparable

| Model | Recipe | Weights | TP2 per node | Format check |
|---|---|---|---|---|
| **`eidonix/GLM-5.3-Flash-FP4-Local-MXFP8`** | `glm53` | 166.1 GiB | **83 GiB → fits** | `modelopt / MIXED_PRECISION`, `Glm5NextForConditionalGeneration`, 370 quantized layers, **17/20 geometry fields exact** ✅ |
| `nvidia/GLM-5.3-Flash-FP4-Local` | `glm53` | 177.4 GB | 88.7 GiB → fits | the recipe's own pin |
| `local-inference-lab/GLM-5.3-Flash-NVFP4` | `glm53` | 198.0 GB | 99 GiB → tight | the recipe's NVFP4 pin |
| `nvidia/Qwen3.8-27B-NVFP4` | `qwen38_dense` | 20.4 GiB | TP1 only | dense, no speculation |
| `nvidia/Gemma-4-31B-IT-NVFP4` | `gemma4` | 30.4 GiB | TP1 | — |
| `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB` | `nemotron_h` | 22.4 GiB | TP2 or 1 | 9B active, MoE |
| `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4` | `nemotron_h` | 69.8 GiB | 35 GiB → comfortable | 12B active + vision |

On `eidonix` specifically, 17 of the recipe's 20 checked geometry fields match directly; the
other three (`linear_num_heads`, `linear_head_dim`, `linear_conv_kernel_dim`) live nested under
`linear_attn_config` as `num_heads 64`, `head_dim 128`, `short_conv_kernel_size 4`, and
`transformers`' `Glm5NextConfig` flattens them — which is the form the recipe reads. Verified.
Its size is also the tightest fit of the three GLM pins, which matters on 121 GiB nodes.


**None of the abliterated GLM builds are usable as-is:** `DevelopingDad/...-Abliterated` is
gated (access denied), `mrfakename/...-abliterated` and `kongke83/...-UNCSENSORED-FP8` are
`quant_method: fp8` (the recipe wants `modelopt MIXED_PRECISION`), and the EXL3 / GGUF /
TFQ3 variants are formats Flare does not read.

### The abliterated route that actually works

Borrow the trick that already worked twice today: **keep the prepared core, change only what
the recipe rejects.** For GLM the blocker is quantization format, not architecture —
`eidonix` is already `modelopt MIXED_PRECISION` with matching architecture and 370 declared
quantized layers. So:

1. Export `eidonix/GLM-5.3-Flash-FP4-Local-MXFP8` through `glm53` (35–60 min). This is the
   **cheapest new capability**: 1M context, 45 layers, MoE with 8 active experts, TP2-fitted.
2. If a truly abliterated GLM is required, take `mrfakename/GLM-5.3-Flash-abliterated` (FP8)
   and convert **only the abliteration-affected tensors** into the `eidonix` layout, the same
   way the Qwen3.8 vision tower was converted. Abliteration touches attention output
   projections, not experts or the MTP module — a much smaller conversion than the vision work
   (110 matrices), and it is verifiable against the reference decoder.

### Not preparable, and why

- `huihui-qwen36-35b-a3b` / `ornith` / `minicpm` — `Qwen3_5MoeForCausalLM` has no recipe.
- `medismera-*` — right architecture for `qwen38_dense`, but `quant_method: fp8`.
- Kimi-K3.1, MiniMax-M3.1, Step-5, Muse-Spark — need 4–16 GPUs.

## Expected results per model

Extrapolated from the one measured point (95 GB, TP2, 10-of-512 active → 128 tok/s), scaled by
**active** parameters, which is what decode cost follows:

| Model | Active | Expected decode | Confidence |
|---|---|---|---|
| Qwen3.8 Flash Next (now) | 10 of 512 | 128 tok/s measured | — |
| **GLM-5.3-Flash** | 8 active | **110–150 tok/s**, 1M context | medium — same MoE class, similar active count |
| Nemotron Super-VL 120B-A12B | 12 active | 90–130 tok/s + vision | medium |
| Nemotron Bolt 74B-A9B | 9 active | 120–160 tok/s | medium |
| Gemma-4 26B-A4B | ~4 active | 250–400 tok/s (TP1) | low — no measurement at this size |
| Qwen3.8-27B dense | 27 all active | 40–70 tok/s | medium — dense is always slower than MoE at equal size |

## Order of work

1. Phase 1 export (35 min) → measure → quality gate.
2. Phase 3 serve-time measurements (no rebuild) — prefix cache is the likely real-world win.
3. Phase 2, only if phase 1 improved.
4. GLM-5.3-Flash export (the one new model that is both big and preparable).
5. Phase 4 single-node reference, if the ceiling question is still open.

## What this plan will not do

- It will not reach 246 tok/s: that number needs GDDR7 HBM.
- It will not make an abliterated GLM without a tensor conversion — no such checkpoint exists
  in a format any recipe reads.
- It will not produce numbers for prefill, TTFT or concurrency until those are measured; none
  are claimed here.
