"""Read-only target KV estimates for unsaved launch settings."""
from __future__ import annotations

import math

from . import cluster
from .control import extra_tokens
from .recipes import Recipe
from .sizing import KV_DTYPE_BYTES, kv_bytes_per_token, text_config


def estimate(r: Recipe) -> dict:
    if r.engine in {"velogb10", "flare", "tensorfold", "atlas"}:
        return {"available": False, "reason": "This engine manages its own cache layout; the dense KV formula is not a reliable size for it."}
    context = r.max_context
    requests = r.min_concurrency
    tp = cluster.size(r)
    dtype = r.kv_cache_dtype
    args = extra_tokens(r.extra_args)
    for i, token in enumerate(args):
        flag, equal, value = token.partition("=")
        if flag not in {"--max-model-len", "--max-num-seqs", "--tensor-parallel-size", "-tp", "--kv-cache-dtype"}:
            continue
        value = value if equal else args[i + 1] if i + 1 < len(args) else ""
        if flag == "--max-model-len":
            context = int(value)
        elif flag == "--max-num-seqs":
            requests = float(value)
        elif flag == "--kv-cache-dtype":
            dtype = value
        else:
            tp = int(value)
    c = text_config(r.config)
    if context is None:
        context = min(32768, c.get("max_position_embeddings") or 32768)
    if type(context) is not int or not 1 <= context <= 2**31:
        raise ValueError("Context must be a positive integer no greater than 2147483648.")
    if isinstance(requests, bool) or not isinstance(requests, (int, float)) or not math.isfinite(requests) or not 0 < requests <= 4096:
        raise ValueError("Concurrent requests must be greater than zero and no greater than 4096.")
    if type(tp) is not int or not 1 <= tp <= 256:
        raise ValueError("Tensor parallel size must be an integer from 1 to 256.")
    if not isinstance(dtype, str) or dtype not in KV_DTYPE_BYTES:
        raise ValueError(f"KV dtype {dtype!r} is not supported by this calculator.")
    heads = c.get("num_attention_heads")
    if heads and heads % tp:
        raise ValueError("Attention heads must be divisible by tensor parallel size.")
    try:
        from .memory_estimate import conservative_config
        per_token = kv_bytes_per_token(conservative_config(r.config), dtype, tensor_parallel_size=tp)
    except (ValueError, KeyError, TypeError) as exc:
        return {"available": False, "reason": str(exc)}
    if per_token <= 0:
        return {"available": False, "reason": "Checkpoint metadata has no dense attention KV footprint."}
    tokens = math.ceil(context * requests)
    raw = tokens * per_token
    recommended = math.ceil(raw * 1.05 / 2**20) * 2**20
    return {"available": True, "context": context, "requests": requests, "tp": tp, "dtype": dtype,
            "bytes_per_token": per_token, "minimum_per_node": raw, "bytes_per_node": recommended,
            "total_bytes": recommended * tp, "headroom_percent": 5,
            "fixed_bytes": r.kv_cache_bytes, "can_apply": r.engine == "vllm",
            "note": "Target KV only, with 5% headroom rounded up to MiB. Excludes weights, draft KV and runtime buffers. Auto assumes 16-bit KV. Explicit engine flags take precedence. This does not check free memory or start a model."}
