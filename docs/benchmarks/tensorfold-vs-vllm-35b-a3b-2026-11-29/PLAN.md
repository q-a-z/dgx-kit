# TensorFold vs vLLM, Qwen3.6-based 35B-A3B, GB10 — experiment plan

Status: **plan only, nothing run.** No model was started, no image pulled, no benchmark executed.

Owner goal: decide with measurements whether TensorFold replaces vLLM for the two 35B-A3B
targets on GX10-1.

## 0. Why TensorFlow is not an arm in this plan

The original question was TensorFlow vs vLLM. TensorFlow cannot run these checkpoints on
this machine, so it has no fair arm:

| Blocker | Evidence |
| --- | --- |
| aarch64 wheel is CPU-only | `tensorflow-2.21.0-cp312-cp312-manylinux_2_27_aarch64.whl` is 268.9 MiB against 546.1 MiB x86_64; 0 files matching `libcuda` / `cudart` / `nvidia/` / `cubin`; no CUDA entry in `NEEDED` of `libtensorflow_framework.so.2`; TF install table labels that row "Linux Arm64 (CPU-only)" |
| No sm_121 in the build toolchain | TF 2.21 GPU builds use CUDA 12.5 / cuDNN 9.3; GB10 reports compute capability 12.1 |
| No NVFP4 kernels | FP4 MoE on Blackwell is cuBLAS/FlashInfer territory; TF has none, so weights would dequantize to bf16 (~70 GB) |
| No serving stack | no paged KV, continuous batching, CUDA-graph decode, speculative decoding, or fused MoE gather |

The challenger arm is therefore **TensorFold**, the only other engine that can execute this
architecture on this hardware. If a TensorFlow data point is ever wanted, it can only be a
CPU number, which proves nothing about this hardware.

## 1. Machine and subjects (verified from disk, 2026-11-29)

- Host `gx10-1`, aarch64, GB10, compute capability **12.1** (sm_121), driver 580.178.04,
  121 GiB unified memory, **273 GB/s** peak.
- Both targets are `qwen3_5_moe` (Qwen3.6-based): 40 layers (30 linear-attention GDN +
  10 full-attention), 256 experts, top-8, hidden 2048.

| | minicpm-v-4.7-35b-a3b | ornith-1.5 (ornith-abl-dflash) |
| --- | --- | --- |
| path | `~/models/vllm/minicpm-v-4.7-35b-a3b-nvfp4a16` | `~/models/vllm/ornith-abl-dflash` |
| weights | 19.90 GiB | 19.39 GiB |
| quant | NVFP4A16 (W4A16, Marlin MoE), `weight_packed` naming | mixed NVFP4 experts + FP8 attention/head |
| vocab / ctx | 248 144 / 131 072 (recipe) | 248 320 / 262 144 |
| draft | `Qwen3DSparkModel`, 5 layers, 0.72 GiB, `dspark`, n=4 | `DFlash2DraftModel`, 6 layers, 0.98 GiB, `dflash2`, block 16, n=7 |
| extra | multimodal; recipe passes `--language-model-only` (vision 0.97 GiB unused) | also has `dflash_draft/` DFlash v1, 0.72 GiB |
| vLLM recipe | `/var/lib/dgx-kit/models/minicpm-v-4.7-35b-a3b.yaml` | `/var/lib/dgx-kit/models/ornith-1.5.yaml` |

### Bandwidth budget (the number every result is checked against)

Per verify step, active-expert weights (8/256) + attention/shared + `lm_head` × (k+1):

| | step bytes | roofline steps/s @273 | measured steps/s | bandwidth used |
| --- | --- | --- | --- | --- |
| minicpm (k=4) | 2.59 GiB | 98 | 43.1 (168.1 tps / 3.90 acc) | ~44% |
| ornith (k=7) | 1.96 GiB | 129 | 33.7 (165.6 tps / 4.91 acc) | ~26% |

Ornith leaves the most headroom (74% of peak bandwidth unused), so it is the better bet
for any engine-level win. MiniCPM has less to recover.

## 2. The prior this experiment tests

Upstream's only published GB10 receipt for this architecture (`docs/recipes/qwen3.6-moe.md`,
line 131, `nvidia/Qwen3.6-35B-A3B-NVFP4` rev f84b054, 4.2K prompt, 512 tokens, thinking on):

- TensorFold **115.7 tok/s** single stream; 136.8 / 181.7 / 220.1 aggregated at 2 / 4 / 8.
- Same run with `TF_MTP_BATCH=0`: 112.6 and 115.5 / 137.9 / 159.0.

Our vLLM on the same box: minicpm 168–171, ornith 165–168 single stream, ornith 271 at 4
streams. **The published TensorFold decode number is below ours.** Its 1.23–1.89× vLLM claim
is about the *prompt* path from 2k to 64k, not decode.

Owner correction, 2026-11-29: the "100+ tok/s single stream with dflash2 on Flare" figure
refers to **Qwen3.8 Flash Next**, not to these 35B-A3B targets. It is therefore not a prior for
either model in this plan and is recorded only so it is not mistaken for one later. No
Flare-vs-TensorFold-vs-vLLM comparison for the 35B-A3B pair exists on this box.

Hypotheses the plan decides:

- **H1 (decode):** TensorFold ≥ 1.15× vLLM single-stream on at least one target. *Prior: unlikely.*
- **H2 (prefill):** TensorFold prefill tok/s > vLLM on a 32k prompt. *Prior: plausible, this is
  the only place upstream claims a win.*
- **H3 (concurrency):** TensorFold aggregate at 4 streams ≥ vLLM aggregate. *Prior: unlikely,
  vLLM already at 271 vs their 181.7.*
- **H4 (admission):** TensorFold can load these community checkpoints at all. *Prior: uncertain —
  this is the gate that decides whether anything else runs.*

## 3. Design

Two factors, fully crossed where possible: **engine** × **draft on/off**. Arms per model:

| Arm | Engine | Drafts | Purpose |
| --- | --- | --- | --- |
| A0 | vLLM | on (recipe) | incumbent, as shipped |
| A1 | vLLM | off | isolates engine cost from drafter cost |
| B0 | TensorFold | off (`--no-drafts`) | pure engine comparison |
| B1 | TensorFold | on (`--drafter`) | full comparison |

A0/A1 are cheap and give the drafter's own contribution on each engine, so a B1 loss cannot
be blamed on a weaker drafter without evidence.

Contamination control: one engine at a time; TensorFold on a port outside the fleet range;
`tools/bench.py` refuses to run while any model on 8080–8199 has running requests.

## 4. Phases and gates

### Phase 0 — admission gate (must pass before anything else; ~30 min)

Cheapest possible kill. No benchmarking yet.

```bash
# G0: does the engine recognize the family at all?
docker run --rm --gpus all -v /home/q/models/vllm:/models:ro \
  ghcr.io/ashhart/tensorfold:v1.3.7 info /models/minicpm-v-4.7-35b-a3b-nvfp4a16
docker run --rm --gpus all -v /home/q/models/vllm:/models:ro \
  ghcr.io/ashhart/tensorfold:v1.3.7 info /models/ornith-abl-dflash

# G1: does it load and serve without drafts?
tensorfold serve <path> --host 0.0.0.0 --port 8355 --name probe --no-drafts

# G2: does it admit our draft folder?
tensorfold serve <path> --drafter <path>/draft --host 0.0.0.0 --port 8355 --name probe
```

Gate outcomes:

- **G1 fails for a model** → that model has no TensorFold arm. Report and stop for that model.
  Do not force it: a conversion project is a different task with a different budget.
- **G2 fails** → run B1 off-arm as blocked, record the exact refusal line, proceed with B0 only.
  Expected cause: TensorFold reads a *drafter release* (`format: tensorfold-drafter`, version 1,
  `config.json` + `model.safetensors` + `draft_vocab.json`, with the target's embedding and head
  rows baked in), not our HF draft folders. `zig/src/families/qwen3_5/cuda_draft_support.zig`
  does carry `.dflash2` and `.dspine` drafter kinds, so the kinds exist; the *packaging* is what
  our folders do not match.
- **G0/G1 pass** → continue.

Note the image is confirmed present for `linux/arm64` (OCI index: amd64 + arm64), which is the
one thing that already checks out for this plan.

### Phase 1 — vLLM baseline, same day (A0, A1; ~60 min)

Historical numbers span 2026-09-21 … 2026-11-21 on different images and revisions, so they are
a prior, not a baseline. Re-measure on today's binary, otherwise every delta is uninterpretable.

Start each model through the dashboard as usual, then:

```bash
python3 tools/bench.py --port 8101 --tag v2-minicpm-a0-draft4 \
  --tests decode,complex,hardcore,conc,prefill --n 4
python3 tools/bench.py --port 8101 --tag v2-minicpm-a1-nodraft \
  --tests decode,complex,hardcore,conc,prefill
# same two for ornith on its port with --n 7
```

A1 requires disabling speculation (recipe-level `num_speculative_tokens: 0`). Confirm the flag
the current vLLM build accepts before editing the recipe; do not assume a flag name.

### Phase 2 — TensorFold without drafts (B0; ~45 min)

```bash
docker run -d --name tf-probe --gpus all --network host --ipc=host \
  --ulimit memlock=-1 -v /home/q/models/vllm:/models:ro \
  ghcr.io/ashhart/tensorfold:v1.3.7 \
  serve /models/<path> --host 0.0.0.0 --port 8355 --name probe --no-drafts

python3 tools/bench.py --port 8355 --tag tf-minicpm-b0-nodraft \
  --tests decode,complex,hardcore,conc,prefill
```

`--n` is not needed here: no drafts means accept length 1.

### Phase 3 — TensorFold with drafts (B1; only if G2 passed)

Same as Phase 2 plus `--drafter <path>`. Pass `--n 4` / `--n 7` so the accept-length label is
computed from TensorFold's `mtp_drafted_total` / `mtp_accepted_total` counters.

If G2 failed: this phase becomes a **conversion ticket**, not a benchmark. Conversion needs the
target's embedding and head rows baked into the release, plus a `draft_vocab.json`; estimate
2–8 h with unknown success. Do not spend that before Phases 1–2 have shown whether an engine win
exists at all.

### Phase 4 — concurrency and long context (only for arms that survived)

- concurrency 1 / 2 / 4 / 8, aggregate tok/s;
- `prefill` at ~32k and `needle` at 0.9 × context, for H2;
- 3 repeats per cell, median; temperature 0 for the decode comparisons.

## 5. Decision rules

Written before running, so the result cannot be reinterpreted afterwards.

| Outcome | Action |
| --- | --- |
| H4 fails (G1) on both | TensorFold is not a candidate for these checkpoints. Record, close. Total cost ~30 min. |
| B1 < 0.85 × A0 on decode for both, and H2 also fails | Stay on vLLM. Record the receipt. Do not pursue B1 conversion. |
| B1 ≥ A0 on decode for one model | That model gets a TensorFold trial recipe; the other stays on vLLM. |
| B0 ≫ B1 (drafts make it worse) | Investigate drafter packaging/accept length before any engine verdict. |
| H2 passes but decode fails | Adopt nothing wholesale; consider TensorFold only where prefill dominates (long documents, RAG). |

"Faster" must be stated per-test, never as one aggregate number, and never without the
accept length beside it — a difference in accepted tokens per step explains most decode deltas
and is not an engine win.

## 6. Cost

No money. Machine time ~2.5–3.5 h for Phases 1–3 at single-stream, plus the concurrency sweep.
The drafter conversion, if triggered, is 2–8 h with unknown success and is gated behind Phase 2.

## 7. Not proven by this plan

- Nothing here is measured yet. Every number above is either read from disk (weights, configs,
  past `~/bench_results`), from vendor documentation, or a roofline computation.
- The roofline assumes `lm_head` is read once per verify step and that KV traffic is small at
  short context; it is a bound, not a prediction.
- Upstream's 115.7 tok/s used a 4.2K prompt and 512 generated tokens; our `bench.py` decode test
  uses a short prompt and 1500 tokens. The gap between them is not a like-for-like measurement.
