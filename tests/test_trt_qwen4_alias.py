import importlib.util
from copy import deepcopy
from pathlib import Path


MODULE = Path(__file__).parents[1] / 'images/universal/trt-qwen4-alias/qwen4_alias_config.py'


def normalize(config):
    spec = importlib.util.spec_from_file_location('qwen4_alias_config', MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.normalize_qwen4_moe_config(config)


def test_composite_alias_preserves_quantization_and_mtp_without_mutating_input():
    source = {'model_type': 'qwen4_moe', 'architectures': ['Qwen4MoeForConditionalGeneration'],
              'text_config': {'model_type': 'qwen4_moe_text', 'hc_count': 4, 'mtp_num_hidden_layers': 1,
                              'mtp': {'num_hidden_layers': 1}, 'rope_parameters': {'rope_theta': 10000000},
                              'layer_types': ['linear_attention', 'deepseek_sparse_attention']},
              'vision_config': {'model_type': 'qwen4_moe_vision', 'depth': 27},
              'quantization_config': {'quant_method': 'modelopt', 'ignore': ['mtp*'], 'quantized_layers': {'model.layers.0': {'quant_algo': 'NVFP4'}}}}
    saved = deepcopy(source)
    result = normalize(source)
    assert source == saved
    assert result['model_type'] == 'qwen4_exp'
    assert result['architectures'] == ['Qwen4ExpForConditionalGeneration']
    assert result['text_config']['model_type'] == 'qwen4_exp_text'
    assert result['vision_config']['model_type'] == 'qwen4_exp_vision'
    assert result['quantization_config'] == source['quantization_config']
    assert result['text_config']['mtp'] == source['text_config']['mtp']
    assert result['text_config']['rope_parameters'] == source['text_config']['rope_parameters']
    assert result['text_config']['layer_types'] == source['text_config']['layer_types']


def test_text_alias_uses_existing_causal_model_path():
    result = normalize({'model_type': 'qwen4_moe_text', 'architectures': ['Qwen4MoeForCausalLM'], 'mtp_num_hidden_layers': 1})
    assert result == {'model_type': 'qwen4_exp_text', 'architectures': ['Qwen4ExpForCausalLM'], 'mtp_num_hidden_layers': 1}


def test_canonical_and_unrelated_configs_are_preserved():
    for source in ({'model_type': 'qwen4_exp', 'text_config': {'model_type': 'qwen4_exp_text'}},
                   {'model_type': 'qwen3_5_moe', 'architectures': ['Qwen3_5MoeForCausalLM']}):
        assert normalize(source) == source


def test_normalization_is_idempotent_and_handles_missing_optional_sections():
    source = {'model_type': 'qwen4_moe', 'architectures': ['Qwen4MoeForConditionalGeneration']}
    result = normalize(source)
    assert normalize(result) == result
    assert 'vision_config' not in result and 'text_config' not in result


def test_new_image_accepts_trt_moe_mtp_without_broadening_previous_image():
    from dataclasses import replace
    from dgxkit.capabilities import evaluate
    from dgxkit.recipes import Recipe
    from dgxkit.shared_runtime import IMAGE
    old = 'dgx-kit/inference@sha256:2f24c29cdb01e0e8348cb9817ea0669fdf2063fa1352734d0ae575bef27927c8'
    assert IMAGE != old
    r = Recipe('kitaniai', 'local/kitaniai', engine='trtllm', image=IMAGE, draft_method='mtp',
               config={'architectures': ['Qwen4MoeForConditionalGeneration'], 'text_config': {'mtp_num_hidden_layers': 1}})
    assert evaluate(r, IMAGE)['status'] == 'supported'
    assert evaluate(replace(r, image=old), old)['status'] != 'supported'


def test_previous_native_mtp_recipes_keep_their_supported_launches():
    from dgxkit.capabilities import evaluate
    from dgxkit.control import engine_command
    from dgxkit.recipes import Recipe
    from dgxkit.sizing import Plan
    old = 'dgx-kit/inference@sha256:2f24c29cdb01e0e8348cb9817ea0669fdf2063fa1352734d0ae575bef27927c8'
    for engine in ('sglang','trtllm'):
        r = Recipe('old', 'local/huihui', engine=engine, image=old, draft_method='mtp',
                   num_speculative_tokens=4, config={'architectures': ['Qwen3_5MoeForCausalLM'], 'mtp_num_hidden_layers': 1})
        assert evaluate(r, old)['status'] == 'supported'
        cmd = engine_command(r, Plan(32768,65536,1024,1,True),8000,'/models')
        assert ('--speculative-algorithm' if engine=='sglang' else '--extra_llm_api_options') in cmd
        assert r.image == old
