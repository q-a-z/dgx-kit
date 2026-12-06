from dataclasses import replace

from dgxkit.capabilities import evaluate
from dgxkit.control import docker_options, engine_command
from dgxkit.engine_mtp import trt_options, trt_options_path
from dgxkit.recipes import Recipe
from dgxkit.shared_runtime import IMAGE
from dgxkit.sizing import Plan


def test_trt_fp8_options_are_applied_with_and_without_mtp(tmp_path, monkeypatch):
    monkeypatch.setenv('DGXKIT_SHARED_CACHE_DIR', str(tmp_path))
    r = Recipe('k', 'local/k', engine='trtllm', image=IMAGE, kv_cache_dtype='fp8',
               config={'architectures': ['Qwen4MoeForConditionalGeneration'],
                       'text_config': {'mtp_num_hidden_layers': 1}})
    p = Plan(131072, 550503, 550503 * 10240, 4.2, True)
    for recipe in (r, replace(r, draft_method='mtp')):
        assert evaluate(recipe, IMAGE)['status'] == 'supported'
        options = trt_options(recipe)
        assert options['kv_cache_config']['dtype'] == 'fp8'
        if recipe.draft_method:
            assert options['speculative_config']['decoding_type'] == 'MTP'
        else:
            assert 'speculative_config' not in options
        cmd = engine_command(recipe, p, 8000, '/models')
        assert cmd.count('--extra_llm_api_options') == 1
        docker_options(recipe, '/models')
        assert trt_options_path(recipe).is_file()


def test_trt_fp8_does_not_override_custom_options_silently():
    r = Recipe('x', 'local/x', engine='trtllm', image=IMAGE, kv_cache_dtype='fp8',
               config={'architectures': ['LlamaForCausalLM']},
               extra_args=['--extra_llm_api_options /custom.yaml'])
    assert evaluate(r, IMAGE)['status'] != 'supported'


def test_concurrency_is_forwarded_to_vllm_and_sglang():
    p = Plan(131072, 550503, 550503 * 10240, 4.2, True)
    for engine, flag in [('vllm', '--max-num-seqs'), ('sglang', '--max-running-requests')]:
        r = Recipe('k', 'local/k', engine=engine, image=IMAGE, min_concurrency=4, kv_cache_dtype='fp8')
        cmd = engine_command(r, p, 8000, '/models')
        assert cmd[cmd.index(flag) + 1] == '4'


def test_explicit_context_and_concurrency_cannot_be_silently_reduced(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from dgxkit import api_models
    config = {'num_hidden_layers': 32, 'num_attention_heads': 32, 'num_key_value_heads': 8,
              'hidden_size': 4096, 'max_position_embeddings': 131072}
    r = Recipe('x', 'local/x', max_context=131072, min_concurrency=4, kv_cache_dtype='fp8',
               weights_bytes=2**30, config=config)
    s = SimpleNamespace(models_root=str(tmp_path), root='/')
    monkeypatch.setattr(api_models, 'available_bytes', lambda s: 20 * 2**30)
    monkeypatch.setattr(api_models, 'total_bytes', lambda s: 120 * 2**30)
    p = api_models.plan_for(s, r)
    assert not p.fits
    assert 'requested' in p.reason


def test_trt_fp8_caps_tokens_without_reusing_vllm_total_memory_fraction():
    r = Recipe('k', 'local/k', engine='trtllm', image=IMAGE, kv_cache_dtype='fp8',
               max_context=131072, min_concurrency=4)
    p = Plan(131072, 550503, 550503 * 10240, 4.2, True, gpu_fraction=.15)
    cmd = engine_command(r, p, 8000, '/models')
    assert '--free_gpu_memory_fraction' not in cmd
    assert trt_options(r)['kv_cache_config']['max_tokens'] == 550503


def test_llamacpp_fp8_setting_reaches_both_caches():
    r = Recipe('k', 'local/k', engine='llamacpp', image=IMAGE, kv_cache_dtype='fp8', gguf_file='k.gguf')
    p = Plan(131072, 550503, 550503 * 10240, 4.2, True)
    cmd = engine_command(r, p, 8000, '/models')
    assert cmd[cmd.index('--cache-type-k') + 1] == 'f8_e4m3'
    assert cmd[cmd.index('--cache-type-v') + 1] == 'f8_e4m3'
