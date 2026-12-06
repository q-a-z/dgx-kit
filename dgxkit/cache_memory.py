"""Conservative per-rank cache accounting from local checkpoint metadata."""
from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil

DTYPE_BYTES = {'auto': 2, 'bfloat16': 2, 'bf16': 2, 'float16': 2, 'fp16': 2,
               'float32': 4, 'fp32': 4, 'fp8': 1, 'fp8_e4m3': 1, 'fp8_e5m2': 1}


def text_config(config: dict) -> dict:
    if not isinstance(config, dict):
        raise ValueError('model cache configuration is missing')
    return config.get('text_config') or config.get('llm_config') or config.get('transformer_layer_config') or config


def layer_types(config: dict) -> list[str]:
    c = text_config(config)
    types = c.get('layer_types') or c.get('layers_block_type')
    if isinstance(types, list):
        return types
    pattern = c.get('hybrid_override_pattern')
    if isinstance(pattern, str):
        return ['full_attention' if t == '*' else 'mamba' if t in 'Mm' else 'mlp' for t in pattern]
    n = c.get('num_hidden_layers') or c.get('n_layer')
    if not n:
        raise ValueError('config has no layer count')
    interval = c.get('full_attention_interval')
    return ['full_attention' if not interval or (i + 1) % int(interval) == 0 else 'linear_attention' for i in range(n)]


def dtype_bytes(dtype: str) -> int:
    key = str(dtype).replace('torch.', '')
    if key not in DTYPE_BYTES:
        raise ValueError(f'unknown cache dtype: {dtype}')
    return DTYPE_BYTES[key]


def kv_per_token(config: dict, dtype: str, tp: int) -> int:
    c = text_config(config)
    types = layer_types(c)
    if tp < 1:
        raise ValueError('tensor parallel size must be positive')
    heads = c.get('num_attention_heads')
    kv_heads = c.get('num_key_value_heads') or heads
    dim = c.get('head_dim') or (c['hidden_size'] // heads if heads and c.get('hidden_size') else None)
    attention = [t for t in types if t in ('attention', 'full_attention', 'sliding_attention', 'sliding_window')]
    if not attention:
        return 0
    if not kv_heads or not dim:
        raise ValueError('model config is missing attention cache dimensions')
    total = 0
    for kind in attention:
        h = c.get('num_global_key_value_heads', kv_heads) if kind in ('attention', 'full_attention') else kv_heads
        d = c.get('global_head_dim', dim) if kind in ('attention', 'full_attention') else dim
        if h % tp and tp % h:
            raise ValueError('KV heads and tensor parallel size must divide one another')
        total += 2 * max(1, h // tp) * d * dtype_bytes(dtype)
    return total


@dataclass
class CacheMemory:
    target_per_token: int
    draft_per_token: int = 0
    auxiliary_per_token: int = 0
    hybrid_state_bytes: int = 0
    state_pool_size: int = 0
    notes: list[str] = field(default_factory=list)


def _states(config: dict, tp: int, spec: int, strict: bool, conv_dtype: str | None = None, ssm_dtype: str | None = None) -> int:
    c = text_config(config)
    types = layer_types(c)
    linear = sum(t in ('linear_attention', 'linear', 'mamba', 'mamba2', 'ssm', 'kda') for t in types)
    model_dtype = dtype_bytes(c.get('dtype') or c.get('torch_dtype') or 'bf16')
    conv_bytes = dtype_bytes(conv_dtype) if conv_dtype and conv_dtype != 'auto' else model_dtype
    temporal_bytes = dtype_bytes(ssm_dtype) if ssm_dtype and ssm_dtype != 'auto' else dtype_bytes(c.get('mamba_ssm_dtype') or 'float32')
    size = 0
    if linear:
        gdn = ('linear_num_key_heads', 'linear_num_value_heads', 'linear_key_head_dim',
               'linear_value_head_dim', 'linear_conv_kernel_dim')
        if all(c.get(k) for k in gdn):
            kh, vh, kd, vd, kernel = (int(c[k]) for k in gdn)
            conv = ceil((2 * kh * kd + vh * vd) / tp) * (kernel - 1 + spec) * conv_bytes
            temporal = ceil(vh / tp) * kd * vd * temporal_bytes
            size += linear * (conv + temporal)
        elif all(c.get(k) for k in ('mamba_d_state', 'mamba_d_conv', 'mamba_num_heads', 'mamba_head_dim', 'mamba_n_groups')):
            heads, dim, state, groups = (int(c[k]) for k in ('mamba_num_heads', 'mamba_head_dim', 'mamba_d_state', 'mamba_n_groups'))
            conv = (ceil(heads * dim / tp) + 2 * ceil(groups / tp) * state) * (int(c['mamba_d_conv']) - 1 + spec) * conv_bytes
            temporal = ceil(heads / tp) * dim * state * temporal_bytes
            size += linear * (conv + temporal)
        elif strict:
            raise ValueError('hybrid state dimensions are missing or this state layout is not supported')
    ple = c.get('ple_layer_ids') or []
    if ple:
        required = ('hc_count', 'hidden_size', 'ple_conv_kernel_size', 'ngram_size')
        if not all(c.get(k) for k in required):
            raise ValueError('PLE state dimensions are missing')
        channels = c['hc_count'] * c['hidden_size']
        history = (c['ple_conv_kernel_size'] - 1) * c['ngram_size'] + spec
        # PLE is replicated across TP ranks, unlike the GDN state.
        size += len(set(ple)) * (channels * history * conv_bytes + (c['ngram_size'] - 1) * 8)
    return size


def cache_memory(config: dict, kv_dtype: str, *, engine: str | None = None,
                 concurrency: float = 2, tp: int = 1, draft_config: dict | None = None,
                 draft_method: str | None = None, num_speculative_tokens: int = 0,
                 draft_kv_dtype: str = 'bf16', draft_tp: int = 1,
                 state_pool_size: int | None = None, conv_dtype: str | None = None,
                 ssm_dtype: str | None = None) -> CacheMemory:
    if concurrency <= 0:
        raise ValueError('concurrency must be positive')
    c = text_config(config)
    known = {'attention', 'full_attention', 'sliding_attention', 'sliding_window',
             'linear_attention', 'linear', 'mamba', 'mamba2', 'ssm', 'kda', 'mlp', 'moe', 'shared_kv'}
    if engine and set(layer_types(config)) - known:
        raise ValueError('unknown hybrid cache/state layer layout')
    result = CacheMemory(kv_per_token(config, kv_dtype, tp))
    spec = max(0, num_speculative_tokens) if draft_method or draft_config else 0
    if draft_config:
        spec = max(spec, int(draft_config.get('block_size') or 1) - 1)
    slots = ceil(concurrency)
    state = _states(config, tp, spec, bool(engine), conv_dtype, ssm_dtype)
    if state:
        if engine == 'sglang':
            result.state_pool_size = state_pool_size if state_pool_size is not None else slots * 4
            if result.state_pool_size < slots * 4:
                raise ValueError('Mamba state pool cannot guarantee the requested concurrency with prefix/overlap state copies')
            copies = (result.state_pool_size + 2 * slots + 1) * (1 + spec)
        else:
            copies = slots * (3 + spec) + 1
        result.hybrid_state_bytes = state * copies
        result.notes.append('Recurrent/PLE budget includes live, backup and speculative state copies; actual engine workspace may differ.')
    if any(t in ('sliding_attention', 'sliding_window') for t in layer_types(config)):
        result.notes.append('Sliding-window cache is conservatively budgeted for full history, including prefill retention.')
    if c.get('indexer_head_dim'):
        count = sum(t in ('full_attention', 'attention') for t in layer_types(config))
        # BF16 index keys and int64 positions are replicated; FP8 target KV does not shrink them.
        result.auxiliary_per_token = count * (c.get('indexer_kv_heads', 1) * c['indexer_head_dim'] * 2 + 8)
        result.notes.append('QSA keys/positions use a conservative full-history budget, without compression credit.')
    if draft_method == 'mtp':
        mtp = c.get('mtp') or {}
        count = c.get('mtp_num_hidden_layers') or c.get('num_nextn_predict_layers') or (mtp.get('num_hidden_layers') if isinstance(mtp, dict) else None)
        if not isinstance(count, int) or count < 1:
            raise ValueError('MTP cache layer metadata is missing')
        draft_config = {k: v for k, v in c.items() if not k.startswith(('linear_', 'ple_', 'indexer_'))}
        draft_config.update(num_hidden_layers=count, layer_types=['full_attention'] * count)
        draft_config.pop('full_attention_interval', None)
        draft_tp = tp
    elif draft_method and not draft_config:
        raise ValueError('draft cache metadata is missing; inspect the local draft config before launch')
    if draft_config:
        result.draft_per_token = kv_per_token(draft_config, draft_kv_dtype, draft_tp)
        draft_state = _states(draft_config, draft_tp, spec, True)
        if draft_state:
            if engine == 'sglang':
                result.state_pool_size = state_pool_size if state_pool_size is not None else slots * 4
                copies = (result.state_pool_size + 2 * slots + 1) * (1 + spec)
            else:
                copies = slots * (3 + spec) + 1
            result.hybrid_state_bytes += draft_state * copies
        result.notes.append('Draft KV is budgeted separately in its own dtype; external draft TP defaults to replication.')
    return result
