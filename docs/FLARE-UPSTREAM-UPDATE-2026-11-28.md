# Flare upstream update and Qwen3.8 Flash Next recipe

Scope: update the Flare metrics adapter to the upstream Prometheus contract,
wire TensorFold as an engine, and carry two new upstream Flare serving flags
into the live `qwen3.8-flash-next-flare` recipe. No GPU launch, no image build
and no inference or performance result is claimed.

## Upstream checked

- NVIDIA Hyperflare at `https://github.com/NVIDIA/hyperflare-inference`, HEAD
  `167f22c` (2026-11-28) and tags through `v0.4.1`. The runtime image already on
  GX10-1 is `dgx-kit/flare:hyperflare-v0.3.2-template`, and `flare run --help`
  in that image was used to verify every flag below.
- TensorFold at `https://github.com/ashhart/TensorFold`, release `v1.3.7`;
  metrics and serve flags were read from its Zig source and docs. Its container
  image convention is `ghcr.io/ashhart/tensorfold:vX.Y.Z` (amd64 and arm64).

## Flare metrics update

`dgxkit/engines/flare.py` now derives `kv_used_pct` from
`flare_free_kv_pages / flare_total_kv_pages`; the old
`flare_kv_cache_usage_ratio` name does not exist upstream, so the dashboard
showed no KV usage. It also maps the speculative counters
`flare_accepted_draft_tokens_total`, `flare_verification_draft_tokens_total` and
`flare_draft_request_rounds_total`, so acceptance and accept-length show up.
It also maps `flare_cache_hits_total / flare_cache_lookups_total` to
`prefix_hit_rate`, which the dashboard's Prefix cache hits tile reads; the
denominator is lookups, not misses. Counter and gauge names that were already
correct are unchanged.

A full scrape from the deployed runtime (`final7-parallel-after.prom`) was
checked metric by metric to confirm the names and labels used above. Metrics
that the current runtime does not export (`flare_kv_codec_*`,
`flare_persistent_worker_*`) were deliberately not mapped.

## Upstream changes since the deployed v0.3.2 (50 commits, v0.3.2..HEAD)

A full `git log v0.3.2..HEAD` was reviewed, not just the flags that were
applied. The changes fall into three groups relative to DGX-kit:

**Already present in the v0.3.2 runtime** (verified with `flare run --help`
on GX10-1, so these were not "new" for this deployment):
`--kv-cache-limit`, `--memory-limit`, `--mtp-draft-tokens`,
`--mtp-adaptive-verification`, `--history-drafts`, the prefix-cache memory/disk
flags, and the embedding-table flags. The earlier claim that the two flags
added to the recipe were "new upstream flags" was wrong; they are existing
runtime options whose defaults matched the core already.

**New serving flags at upstream HEAD but absent from v0.3.2:**
`--no-embedding-table-prefetch` (disk row-cache warming) and
`--lossless-kv-compression off|cpu|gpu` (Zstd/rANS checkpoint compression).
Both are inert for this recipe: it uses `--embedding-table-storage ram`
(no disk row cache), and the prepared core has no compressed-KV payloads.
Adding them would change nothing, so they were not put in the recipe.

**New CLI surface at upstream HEAD:** `flare parallax` (persistent-worker
telemetry). There is no persistent worker in this deployment.

**Upstream work that cannot help the existing prepared core:** compositional
`RecipeParameters`/dynamic CLI, row-sharded attention planning, integrated GA10B
support, new collective kernels (PreparedAllToAll, lock-free DispatchRing, TP16
PCIe collectives), intermediate batch capacities, Latent576 KV codec and lossless
KV compression, PersistentWorker export, advisory Engram prefetch and io_uring
improvements, DFlash2 speculative method support, and fixes to checkpoint
eviction and prefix-catalog restoration. These change preparation/runtime
internals recorded in the core; they require re-exporting the model, not just
running a newer binary.

## Image and flags in the Qwen Flare recipe

The live recipe on GX10-1 (`/var/lib/dgx-kit/models/qwen3.8-flash-next-flare.yaml`)
was backed up to the state directory and edited in place. The same settings are
mirrored in `docs/recipes/flare/qwen3.8-flash-next-flare.yaml`.

The image was changed from `dgx-kit/flare:external-template` (`flare 0.1.0`) to
`dgx-kit/flare:hyperflare-v0.3.2-template` (`flare 0.3.2`). The same image ID
(`00cbcbc4fb47`) is present on both TP2 nodes. A read-only ABI check confirmed
both binaries read the format-v2 core, but only 0.3.2 reports its rebuild
metadata and graph catalog. The switch was requested so the serving flags are
used by the runtime with the fuller option set.

- `--mtp-adaptive-verification`: the prepared core already records
  `adaptive: true`; this makes the startup choice explicit.
- `--kv-cache-limit memory`: keeps Flare's shared KV pool bounded by the memory
  budget described in upstream's serving docs.

`--history-drafts` was deliberately **not** enabled: inspection of the prepared
core (`inspect ... --unverified --graphs --json`) showed no copy-token graph
inputs, and upstream requires them for decoded-history proposals. Enabling it
would risk a failed start. The flags apply on the next start only; the service
was not restarted.

## TensorFold integration (preparation only)

- `dgxkit/engines/tensorfold.py` reads `tensorfold_*` Prometheus families, with
  vLLM-name fallbacks for the mirrored families, and maps prefix-cache and MTP
  counters.
- Registered in `dgxkit/engines/__init__.py`; launch command, image catalog,
  model discovery and the dashboard engine selector know the engine.
- Default image: `ghcr.io/ashhart/tensorfold:v1.3.7` (override with
  `DGXKIT_IMAGE_TENSORFOLD`). Serve flags are `tensorfold serve PATH --name NAME
  --context N --parallel N --host 0.0.0.0 --port P`.
- No TensorFold image was pulled or built, no model was downloaded and no GPU
  process was started. Qualification on GB10 remains open.
