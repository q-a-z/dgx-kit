import pytest
from dgxkit.kv_estimate import estimate
from dgxkit.recipes import Recipe

CONFIG = {"num_hidden_layers": 32, "num_attention_heads": 32, "num_key_value_heads": 8, "hidden_size": 4096}


def recipe(**kwargs):
    return Recipe("kv", "local/model", config=CONFIG, max_context=32768, **kwargs)


def test_tp_and_fp8_preserve_requested_capacity():
    one = estimate(recipe(min_concurrency=4))
    two = estimate(recipe(min_concurrency=4, cluster={"workers": [{"host": "peer"}]}))
    fp8 = estimate(recipe(min_concurrency=4, kv_cache_dtype="fp8"))
    assert one["minimum_per_node"] == 32768 * 4 * 131072
    assert two["minimum_per_node"] == fp8["minimum_per_node"] == one["minimum_per_node"] // 2
    assert two["total_bytes"] == one["bytes_per_node"]
    assert one["bytes_per_node"] >= one["minimum_per_node"] * 1.05


def test_flags_override_form_values_and_fixed_cache_does_not_change_recommendation():
    r = recipe(kv_cache_bytes=123, extra_args=["--max-model-len=8192", "--max-num-seqs 3", "-tp 2", "--kv-cache-dtype fp8"])
    out = estimate(r)
    assert (out["context"], out["requests"], out["tp"], out["dtype"]) == (8192, 3, 2, "fp8")
    assert out["fixed_bytes"] == 123 and out["bytes_per_node"] > 123
    assert r.max_context == 32768


@pytest.mark.parametrize("changes", [{"max_context": -1}, {"min_concurrency": float("nan")}, {"kv_cache_dtype": "unknown"}, {"cluster": {"workers": [{}] * 2}}])
def test_invalid_inputs(changes):
    r = recipe()
    for key, value in changes.items():
        setattr(r, key, value)
    with pytest.raises(ValueError):
        estimate(r)


def test_hybrid_layers_and_native_engine():
    r = recipe()
    r.config = {**CONFIG, "layer_types": ["full_attention"] * 8 + ["linear_attention"] * 24}
    assert estimate(r)["bytes_per_token"] == 32768
    r.engine = "velogb10"
    assert estimate(r)["available"] is False
