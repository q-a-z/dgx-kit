from dgxkit.sizing import GIB, attention_layers, kv_bytes_per_token, plan

LLAMA_8B = {"num_hidden_layers": 32, "num_attention_heads": 32, "num_key_value_heads": 8,
            "hidden_size": 4096, "max_position_embeddings": 131072}


def test_kv_bytes_dense():
    # 2 x 32 layers x 8 heads x 128 dim x 2 bytes = 128 KiB per token
    assert kv_bytes_per_token(LLAMA_8B) == 131072
    assert kv_bytes_per_token(LLAMA_8B, "fp8") == 65536


def test_tp2_guard_cache_limits_hold_four_full_contexts():
    for layers, cap_gib, dtype in [(40, 10.5, "auto"), (36, 9.5, "auto"),
                                   (40, 5.25, "fp8"), (36, 4.75, "fp8")]:
        cfg = {"num_hidden_layers": layers, "num_attention_heads": 32,
               "num_key_value_heads": 8, "head_dim": 128, "hidden_size": 4096,
               "max_position_embeddings": 131072}
        cap = int(cap_gib * GIB)
        p = plan(cfg, 2 * GIB, 40 * GIB, max_context=32768, min_context=32768,
                 min_concurrency=4, kv_cache_bytes=cap, tensor_parallel_size=2, kv_dtype=dtype)
        assert p.fits, p.reason
        assert p.context_tokens == 32768 and p.concurrency >= 4
        assert p.kv_bytes == cap


def test_kv_heads_are_replicated_when_tp_exceeds_kv_heads():
    cfg = {**LLAMA_8B, "num_key_value_heads": 1}
    assert kv_bytes_per_token(cfg, tensor_parallel_size=2) == kv_bytes_per_token(cfg)


def test_tensor_parallel_cache_sizing_does_not_change_model_config():
    import copy
    cfg = {"text_config": copy.deepcopy(LLAMA_8B)}
    before = copy.deepcopy(cfg)
    assert kv_bytes_per_token(cfg, tensor_parallel_size=2) == kv_bytes_per_token(cfg) // 2
    assert cfg == before


def test_hybrid_counts_only_attention_layers():
    nemotron_like = {"num_hidden_layers": 6, "hybrid_override_pattern": "M-M*-*",
                     "num_attention_heads": 8, "num_key_value_heads": 2, "head_dim": 128}
    assert attention_layers(nemotron_like) == 2
    qwen_next_like = {"num_hidden_layers": 4, "layer_types": ["linear_attention"] * 3 + ["full_attention"]}
    assert attention_layers(qwen_next_like) == 1


def test_vl_config_uses_text_config():
    assert attention_layers({"text_config": LLAMA_8B}) == 32


def test_plan_picks_largest_context_with_two_way_concurrency():
    p = plan(LLAMA_8B, weights_bytes=16 * GIB, available_bytes=100 * GIB)
    # budget = 100 - 8 - 2 (engine) - 17.6 = 72.4 GiB
    assert p.fits and p.context_tokens == 131072
    assert p.concurrency >= 2
    assert p.kv_pool_tokens == int((100 * GIB - 8 * GIB - 2 * GIB - int(16 * GIB * 1.1)) // 131072)


def test_plan_halves_context_when_memory_is_tight():
    p = plan(LLAMA_8B, weights_bytes=16 * GIB, available_bytes=40 * GIB)
    assert p.fits and p.context_tokens < 131072 and p.concurrency >= 2


def test_plan_reports_when_weights_do_not_fit():
    p = plan(LLAMA_8B, weights_bytes=60 * GIB, available_bytes=50 * GIB)
    assert not p.fits and "weights" in p.reason


def test_fixed_kv_cache_is_kept_and_vllm_gets_a_share_that_fits():
    """ornith from llmctl: 8 GB KV fixed. vLLM's 0.92 default crashed it beside another model."""
    from dgxkit.sizing import GIB, plan
    cfg = {"num_hidden_layers": 40, "full_attention_interval": 4, "num_key_value_heads": 2,
           "head_dim": 256, "max_position_embeddings": 262144}
    p = plan(cfg, 20 * GIB, 80 * GIB, kv_dtype="fp8", max_context=262144, kv_cache_bytes=8_000_000_000, total_bytes=121 * GIB)
    assert p.fits and p.kv_bytes == 8_000_000_000 and p.context_tokens <= 262144
    assert 0.2 < p.gpu_fraction < 0.35
    q = plan(cfg, 20 * GIB, 80 * GIB, kv_dtype="fp8", total_bytes=121 * GIB)
    assert q.gpu_fraction <= 0.92 and not plan(cfg, 20 * GIB, 30 * GIB, kv_cache_bytes=40 * GIB).fits


def test_fixed_kv_cache_must_hold_one_requested_context():
    cfg = {"num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 128,
           "max_position_embeddings": 8192}
    p = plan(cfg, 1 * GIB, 20 * GIB, kv_dtype="fp8", max_context=8192, kv_cache_bytes=1_000_000)
    assert not p.fits and "one requested context" in p.reason


def test_fixed_kv_cache_must_meet_minimum_concurrency():
    cfg = {"num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 128,
           "max_position_embeddings": 8192}
    p = plan(cfg, 1 * GIB, 20 * GIB, kv_dtype="fp8", max_context=1024, min_concurrency=4,
             kv_cache_bytes=2_000_000)
    assert not p.fits and "concurrent contexts" in p.reason


def test_nemotron_h_counts_attention_from_layers_block_type():
    from dgxkit.sizing import attention_layers
    cfg = {"layers_block_type": ["linear_attention", "moe", "full_attention", "moe", "full_attention"]}  # no num_hidden_layers
    assert attention_layers(cfg) == 2


def test_a_model_takes_what_its_context_needs_not_all_free_memory():
    """A 27B-class model on a 120 GB box used to be handed every free byte for its KV cache."""
    from dgxkit.sizing import GIB, plan
    cfg = {"num_hidden_layers": 64, "num_attention_heads": 32, "num_key_value_heads": 8, "hidden_size": 5120,
           "max_position_embeddings": 262144}
    weights, free, total = 54 * GIB, 110 * GIB, 121 * GIB
    greedy = plan(cfg, weights, free, kv_dtype="auto", total_bytes=total)  # the old behaviour, still there for a dedicated box
    modest = plan(cfg, weights, free, kv_dtype="auto", max_context=32768, total_bytes=total, cap_pool=True)
    assert greedy.total_bytes > 95 * GIB                          # it filled the machine
    assert modest.context_tokens == 32768 and modest.concurrency <= 2.2
    assert modest.fits and modest.total_bytes < 85 * GIB            # 54 GB of weights, ~21 GB of KV, headroom
    assert greedy.total_bytes > modest.total_bytes
    assert 0 <= free - 8 * GIB - greedy.total_bytes < kv_bytes_per_token(cfg)
    assert modest.gpu_fraction < greedy.gpu_fraction              # vLLM is told to take less, too


def test_a_context_the_user_asked_for_is_kept_even_beyond_the_configs_maximum():
    from dgxkit.sizing import GIB, plan
    cfg = {"num_hidden_layers": 32, "num_attention_heads": 32, "num_key_value_heads": 8, "hidden_size": 4096,
           "max_position_embeddings": 8192}
    assert plan(cfg, 8 * GIB, 60 * GIB, max_context=131072, cap_pool=True).context_tokens == 131072  # models can serve more than their config says
    assert plan(cfg, 8 * GIB, 60 * GIB, cap_pool=True).context_tokens == 8192  # the model's own maximum is only the default
