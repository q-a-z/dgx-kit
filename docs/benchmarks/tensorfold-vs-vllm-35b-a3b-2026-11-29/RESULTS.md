# TensorFold vs vLLM, ornith 35B-A3B on GB10 — results, 2026-11-29

Machine: GX10-1, GB10 sm_121, 121 GiB unified, 273 GB/s. Model: `ornith-abl-dflash`
(`qwen3_5_moe`, 19.39 GiB, NVFP4 experts + FP8 attention). TensorFold `v1.3.7`
(arm64), vLLM `dgx-kit/vllm:nightly-20261124-gb10` (0.34.0rc1).

All numbers below are wall-clock over `/v1/chat/completions`, 400 completion tokens,
temperature 0, one server at a time, GPU otherwise idle. Three runs each.

## What was measured (clean)

| Arm | Engine | Drafts | tok/s (3 runs) | ms/token |
| --- | --- | --- | --- | --- |
| A1 | vLLM | off | **80.1 / 80.5 / 80.5** | 12.4 |
| B0 | TensorFold | off (`--no-drafts`) | **67.7 / 68.1 / 68.1** | 14.7 |
| A0 | vLLM | on, n=7 | 75.5 / 82.0 / 75.8 | 12.2–13.2 |
| A0 | vLLM | on, n=7, thinking | 92.5 / 87.4 | — |
| A0b | vLLM | on, n=15, thinking | 80.1 / 76.0 / 79.7 | 12.5–13.2 |

**Headline: with drafts off, vLLM is 18% faster than TensorFold on the same checkpoint
and the same prompt (80.5 vs 68.1 tok/s).** This is the one comparison here that has no
known confound.

## Why this is NOT the whole story — the accepted-token problem

vLLM with the draft attached produced an accept length of **2.1–2.7** tokens per verify
step. The same checkpoint's historical runs on this box recorded **4.79–5.05**
(`~/bench_results/fleet-ornith.json`, 2026-09-30). With the drafter accepting half as
often, more verify steps are needed per token, so the drafted run comes out *slower* than
the undrafted one. Measured acceptance:

| Run | drafts | accepted | accept len |
| --- | --- | --- | --- |
| n=7, thinking off | 565 | 633 | 2.12 |
| n=7, thinking on | 890 | 1107 | 2.46 |
| n=15, thinking on | 446 | 753 | 2.69 |

The gap is not explained by the engine. It is explained by the drafter, and the cause was
not identified within this session. Recorded so it is not mistaken for an engine result.

## Phase 0 admission gate — the finding that shapes everything

TensorFold refuses both target checkpoints as shipped. Four distinct refusals, in the
order they appeared:

| # | Refusal | Cause | Fix used |
| --- | --- | --- | --- |
| 1 | `no registered Zig family serves model_type minicpmv4_7` | MiniCPM-V is a multimodal wrapper | — blocked |
| 2 | `no registered Zig family serves model_type qwen3_5_moe_text` | ornith's config is a flat text-only export; the engine wants root `qwen3_5_moe` with a nested `text_config` | rebuilt config |
| 3 | `BadQwenConfig` | no `text_config` object at root (`cuda_geometry.zig:358`) | nested the flat config into `text_config` |
| 4 | `UnsupportedQwenQuantization` | quant table names `model.layers.*`; engine hardcodes prefix `model.language_model.` (`cuda_modelopt.zig:20`) | rewrote quant table **and** renamed 93 275 tensor keys |
| 5 | `MissingTensor ... model.language_model.embed_tokens.weight` | embed/norm/head sit outside `model.layers.*` | renamed them too |

After those, ornith **serves and generates**: 20.19 GiB resident, 10 s load, 8 streams.

**The rename is lossless and verified**: only the safetensors JSON headers changed; the
data regions were copied verbatim and tensor counts matched (93 275 in, 93 275 out). Tool:
`tools/tf_rename_shards.py`.

### MiniCPM is blocked, and not by packaging

`quant_method: compressed-tensors`. For a MoE, `cuda_geometry.zig:403` requires
`quant_method == "modelopt"` strictly. The engine does support compressed-tensors in
`ctKinds()`, but that path is not reachable for a MoE checkpoint. This is a code
limitation, not a config one. MiniCPM also has a multimodal root (`minicpmv4_7`) wrapping
a `qwen3_5_moe_text` text tower.

### Drafts: both models fail, and this was predicted

TensorFold requires a **drafter release** (`format: "tensorfold-drafter"`, version 1,
`config.json` + `model.safetensors` + `draft_vocab.json`, with the target's embedding and
head rows baked in). Our `draft/` folders are plain HF checkpoints:

| Folder | arch | format field | block | size |
| --- | --- | --- | --- | --- |
| `ornith-abl-dflash/draft` | `DFlash2DraftModel` | absent | 16 | 0.98 GiB |
| `ornith-abl-dflash/dflash_draft` | `DFlashDraftModel` | absent | 16 | 0.72 GiB |
| `minicpm.../draft` | `Qwen3DSparkModel` | absent | — | 0.72 GiB |

Passing either as `--drafter` gives `the native CUDA engine has no backend for unknown
checkpoints yet`. So **no TensorFold arm with drafts exists for either model** without a
conversion project (bake embedding + head rows, build `draft_vocab.json`, verify tap
layers). Cost unknown; not attempted.

## Consequences for the decision

- **TensorFold cannot replace vLLM for these two checkpoints today.** It cannot serve
  MiniCPM at all (quant_method), and for ornith it serves only undrafted, where it is 18%
  slower than vLLM and has no drafter support for our drafts. Both of vLLM's shipped
  recipes for these models depend on drafts (`dspark` n=4, `dflash2` n=7), so the TensorFold
  path would lose the draft's contribution entirely.
- **The 18% is a real undrafted engine gap and worth recording**, but it does not make
  TensorFold a candidate: vLLM is ahead on the axis that matters and has working drafts.
- **TensorFlow remains non-executable** (see PLAN.md §0): aarch64 wheels are CPU-only, no
  sm_121, no NVFP4 kernels.

## Open, and what would close it

1. **Accept length 2.1–2.7 vs historical 4.9 on the same checkpoint.** Unresolved. The
   recipe's `draft_method: auto` and the draft's `block_size: 16` against `n=7` suggest the
   historical run may have paired a different drafter or prompt. Until this is 4.9 again,
   no drafted number from this session is comparable to the historical 165 tok/s.
2. **TensorFold drafter-release conversion for ornith** — the only path to a fair
   drafted comparison. Gated: pointless unless (1) is understood, because a converted
   drafter and a mismatched drafter would be indistinguishable.
3. **MiniCPM on TensorFold** needs a code change upstream, not a config.

## Not proven here

- No TensorFold-with-drafts number exists. Nothing in this report says how fast TensorFold
  would be with a working drafter, and the 68.1 figure must never be read as "TensorFold
  with drafts".
- The 18% gap was measured with `--moe-backend humming` on vLLM and TensorFold's own
  default backend; a TensorFold backend flag or vLLM flag change could move either side.
- Concurrency beyond single-stream was not measured cleanly (the earlier `bench.py conc=2`
  on TensorFold gave 111.0 aggregate, but with `accept_len: nan` and no counterpart run).
- Context above 32 768 was not exercised; the server was started with a 32768 window.
