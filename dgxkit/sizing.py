"""Size context and KV cache from the memory actually free.

KV bytes per token = 2 (K and V) x attention layers x KV heads x head size x bytes per element.
Hybrid models (Mamba, linear attention) only pay KV for their full-attention layers.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from .cache_memory import cache_memory, kv_per_token, text_config

GIB = 2**30
KV_DTYPE_BYTES = {"fp8": 1, "fp8_e4m3": 1, "fp8_e5m2": 1, "bf16": 2, "fp16": 2, "auto": 2}


def attention_layers(config: dict) -> int:
    c = text_config(config)
    types = c.get("layer_types") or c.get("layers_block_type")  # Qwen3-Next / Qwen3.5, and Nemotron-H's own list
    n = c.get("num_hidden_layers") or c.get("n_layer") or (len(types) if isinstance(types, list) else None)
    if not n:
        raise ValueError("config has no layer count")
    if isinstance(types, list):
        return sum(1 for t in types if t in ("full_attention", "attention"))
    if isinstance(c.get("hybrid_override_pattern"), str):  # Nemotron-H: '*' marks attention
        return c["hybrid_override_pattern"].count("*")
    if c.get("full_attention_interval"):
        return n // int(c["full_attention_interval"])
    return n


def kv_bytes_per_token(config: dict, kv_dtype: str = "auto", *, tensor_parallel_size: int = 1) -> int:
    return kv_per_token(config, kv_dtype, tensor_parallel_size)


@dataclass
class Plan:
    context_tokens: int
    kv_pool_tokens: int
    kv_bytes: int
    concurrency: float
    fits: bool
    reason: str = ""
    # Share of total memory to tell vLLM (--gpu-memory-utilization): weights, KV and headroom, never its 0.92
    # default, which fails whenever another model already holds memory on unified-memory boxes.
    gpu_fraction: float | None = None
    # What the model should take in all: weights with headroom, the KV cache, and a little for the engine itself.
    total_bytes: int = 0
    draft_kv_bytes: int = 0
    hybrid_state_bytes: int = 0
    auxiliary_kv_bytes: int = 0
    engine_reserve_bytes: int = 0
    system_reserve_bytes: int = 0
    required_bytes: int = 0
    state_pool_size: int = 0
    memory_notes: list[str] = field(default_factory=list)

    @property
    def cache_bytes(self) -> int:
        return self.kv_bytes + self.draft_kv_bytes + self.hybrid_state_bytes + self.auxiliary_kv_bytes


def plan(
    config: dict,
    weights_bytes: int,
    available_bytes: int,
    *,
    kv_dtype: str = "auto",
    max_context: int | None = None,
    min_context: int = 4096,
    min_concurrency: float = 2.0,
    reserve_bytes: int = 8 * GIB,
    headroom_fraction: float = 0.10,
    kv_cache_bytes: int | None = None,
    total_bytes: int | None = None,
    cap_pool: bool = False,
    tensor_parallel_size: int = 1,
    engine: str | None = None,
    draft_config: dict | None = None,
    draft_method: str | None = None,
    num_speculative_tokens: int = 0,
    draft_kv_dtype: str = "bf16",
    draft_tensor_parallel_size: int = 1,
    engine_reserve_bytes: int = 2 * GIB,
    state_pool_size: int | None = None,
    conv_dtype: str | None = None,
    ssm_dtype: str | None = None,
) -> Plan:
    """Largest context (halving from max_context) that leaves min_concurrency in the pool.

    available_bytes is unified memory free right now (MemAvailable), so models
    already running are accounted for. reserve_bytes is kept back for the OS;
    headroom_fraction of the weights covers activations and CUDA graphs.

    By default the KV pool takes every byte that is free, which is what a dedicated box wants. With cap_pool it is only
    as big as the chosen context times min_concurrency needs (plus a little), so a model takes the memory it needs, not all of it.
    """
    c = text_config(config)
    if reserve_bytes < 0 or engine_reserve_bytes < 0:
        raise ValueError("memory reserves must not be negative")
    if weights_bytes < 0 or min_concurrency <= 0:
        raise ValueError("weights and concurrency must be nonnegative and positive respectively")
    max_context = max_context or c.get("max_position_embeddings") or 32768
    footprint = cache_memory(config, kv_dtype, engine=engine, concurrency=min_concurrency,
                             tp=tensor_parallel_size, draft_config=draft_config,
                             draft_method=draft_method, num_speculative_tokens=num_speculative_tokens,
                             draft_kv_dtype=draft_kv_dtype, draft_tp=draft_tensor_parallel_size,
                             state_pool_size=state_pool_size, conv_dtype=conv_dtype, ssm_dtype=ssm_dtype)
    per_token = footprint.target_per_token
    combined_per_token = per_token + footprint.draft_per_token + footprint.auxiliary_per_token
    weights_with_headroom = int(weights_bytes * (1 + headroom_fraction))
    fixed = weights_with_headroom + engine_reserve_bytes + footprint.hybrid_state_bytes
    kv_budget = available_bytes - reserve_bytes - fixed
    desired_pool = int(max_context * min_concurrency * 1.05) + 1
    required = fixed + desired_pool * combined_per_token + reserve_bytes

    def finish(ctx: int, pool: int, ok: bool, reason: str = "", fixed_kv: int | None = None) -> Plan:
        target = fixed_kv if fixed_kv is not None else pool * per_token
        draft = pool * footprint.draft_per_token
        auxiliary = pool * footprint.auxiliary_per_token
        total = fixed + target + draft + auxiliary
        fraction = round(min(0.92, max(0.05, total / total_bytes)), 3) if total_bytes else None
        return Plan(ctx, pool, target, round(pool / ctx, 2) if ctx else 0.,
                    ok and total + reserve_bytes <= available_bytes, reason, fraction, total,
                    draft, footprint.hybrid_state_bytes, auxiliary, engine_reserve_bytes,
                    reserve_bytes, required, footprint.state_pool_size, footprint.notes)

    if kv_cache_bytes is not None:
        if kv_cache_bytes <= 0 or per_token <= 0:
            raise ValueError("fixed KV cache requires positive bytes and attention cache dimensions")
        pool = kv_cache_bytes // per_token
        required = fixed + kv_cache_bytes + pool * (footprint.draft_per_token + footprint.auxiliary_per_token) + reserve_bytes
        fits = required <= available_bytes
        reason = "" if fits else "the fixed KV cache, draft/state caches and reserves don't fit in free memory"
        if fits and pool < max_context:
            fits, reason = False, "the fixed KV cache cannot hold one requested context"
        elif fits and pool / max_context < min_concurrency:
            fits, reason = False, f"the fixed KV cache supports only {pool / max_context:.2f} concurrent contexts (need {min_concurrency:g})"
        return finish(max_context, pool, fits, reason, kv_cache_bytes)
    if kv_budget < 0:
        return finish(max_context, desired_pool, False, "weights, hybrid states and engine reserve don't fit in free memory")
    pool = kv_budget // combined_per_token if combined_per_token else desired_pool
    ctx = max_context
    while ctx >= min_context:
        if pool / ctx >= min_concurrency:
            used = min(pool, int(ctx * min_concurrency * 1.05) + 1) if cap_pool else pool
            return finish(ctx, used, True)
        ctx //= 2
    return finish(max_context, desired_pool, False, "not enough memory for the requested context and concurrency")
