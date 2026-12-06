import json
from dataclasses import replace

import pytest
import yaml

from dgxkit.capabilities import evaluate
from dgxkit.control import docker_options, engine_command
from dgxkit.recipes import Recipe
from dgxkit.shared_runtime import IMAGE
from dgxkit.sizing import Plan

P = Plan(32768, 65536, 1024, 1, True)


def recipe(engine='sglang', arch='Qwen3_5MoeForCausalLM', tokens=4):
    return Recipe('mtp', 'local/model', engine=engine, image=IMAGE, path='/models/main',
                  draft_method='mtp', num_speculative_tokens=tokens,
                  config={'architectures': [arch], 'mtp_num_hidden_layers': 1})


def test_sglang_embedded_mtp_command_uses_target_and_explicit_budget():
    r = recipe()
    cmd = engine_command(r, P, 8000, '/models')
    for flag, value in {'--speculative-algorithm': 'NEXTN', '--speculative-draft-model-path': '/models/main',
                        '--speculative-num-steps': '3', '--speculative-eagle-topk': '1',
                        '--speculative-num-draft-tokens': '4', '--speculative-draft-model-quantization': 'unquant',
                        '--speculative-draft-kv-cache-dtype': 'bf16'}.items():
        assert cmd[cmd.index(flag)+1] == value
    assert cmd[0] == '/opt/engines/sglang/launch-server'
    assert r.draft_path is None and r.draft_repo is None


def test_trtllm_mtp_command_references_generated_options_without_writing(tmp_path, monkeypatch):
    monkeypatch.setenv('DGXKIT_SHARED_CACHE_DIR', str(tmp_path))
    r = recipe('trtllm', tokens=3)
    cmd = engine_command(r, P, 8000, '/models')
    assert cmd[0] == '/opt/engines/tensorrt/launch-server'
    assert cmd[cmd.index('--extra_llm_api_options')+1].startswith('/cache/mtp-options/')
    assert list(tmp_path.iterdir()) == []


def test_trtllm_options_are_prepared_with_mount_only_for_future_start(tmp_path, monkeypatch):
    from dgxkit.engine_mtp import trt_options_path
    monkeypatch.setenv('DGXKIT_SHARED_CACHE_DIR', str(tmp_path))
    r = recipe('trtllm', tokens=3)
    opts = docker_options(r, '/models')
    path = trt_options_path(r)
    assert yaml.safe_load(path.read_text()) == {'speculative_config': {'decoding_type': 'MTP', 'max_draft_len': 3}}
    assert opts['volumes'][str(tmp_path/'trtllm')]['bind'] == '/cache'
    stamp = path.stat().st_mtime_ns
    docker_options(r, '/models')
    assert path.stat().st_mtime_ns == stamp
    r2 = replace(r, num_speculative_tokens=5)
    docker_options(r2, '/models')
    assert trt_options_path(r2) != path
    assert json.loads(path.read_text())['speculative_config']['max_draft_len'] == 3


@pytest.mark.parametrize('engine', ['sglang', 'trtllm'])
def test_pinned_mtp_rules_are_architecture_specific(engine):
    r = recipe(engine)
    assert evaluate(r, IMAGE)['status'] == 'supported'
    assert evaluate(replace(r, config={'architectures': ['LlamaForCausalLM'], 'mtp_num_hidden_layers': 1}), IMAGE)['status'] != 'supported'
    assert evaluate(replace(r, config={'architectures': ['Qwen3_5MoeForCausalLM']}), IMAGE)['status'] != 'supported'
    assert evaluate(replace(r, draft_path='/external'), IMAGE)['status'] != 'supported'
    assert evaluate(replace(r, num_speculative_tokens=0), IMAGE)['status'] != 'supported'
    assert evaluate(replace(r, cluster={'workers': [{'host': 'peer'}]}), IMAGE)['status'] == 'unsupported'


def test_sglang_qwen4_alias_and_previous_trt_alias_guard():
    r = recipe('sglang', 'Qwen4MoeForConditionalGeneration')
    assert evaluate(r, IMAGE)['status'] == 'supported'
    old = 'dgx-kit/inference@sha256:2f24c29cdb01e0e8348cb9817ea0669fdf2063fa1352734d0ae575bef27927c8'
    assert evaluate(replace(r, engine='trtllm', image=old), old)['status'] != 'supported'


@pytest.mark.parametrize('args', [['--extra_llm_api_options /user.yaml'], ['--config=/user.yaml']])
def test_trt_mtp_refuses_ambiguous_user_options(args):
    r = replace(recipe('trtllm'), extra_args=args)
    assert evaluate(r, IMAGE)['status'] != 'supported'
    with pytest.raises(ValueError, match='config'):
        engine_command(r, P, 8000, '/models')


def test_invalid_or_custom_mtp_is_not_silently_emitted():
    for r in (replace(recipe(), num_speculative_tokens=1), replace(recipe(), draft_repo='other/draft'), replace(recipe('trtllm'), image='custom:unreviewed')):
        with pytest.raises(ValueError):
            engine_command(r, P, 8000, '/models')


def test_plain_trt_recipe_creates_no_mtp_files(tmp_path, monkeypatch):
    monkeypatch.setenv('DGXKIT_SHARED_CACHE_DIR', str(tmp_path))
    r = replace(recipe('trtllm'), draft_method=None)
    docker_options(r, '/models')
    assert not list(tmp_path.rglob('*.json'))
    assert '--extra_llm_api_options' not in engine_command(r, P, 8000, '/models')


def test_malformed_mtp_options_return_a_reason():
    r = replace(recipe(), extra_args=['--x "unterminated'])
    assert evaluate(r, IMAGE)['status'] != 'supported'
    r = replace(recipe(), config={'architectures': ['Qwen3_5MoeForCausalLM'], 'mtp': True})
    assert evaluate(r, IMAGE)['status'] != 'supported'


def test_generated_mtp_config_cannot_follow_a_symlink(tmp_path, monkeypatch):
    from dgxkit.engine_mtp import trt_options_path
    monkeypatch.setenv('DGXKIT_SHARED_CACHE_DIR', str(tmp_path))
    r = recipe('trtllm')
    path = trt_options_path(r)
    path.parent.mkdir(parents=True)
    unrelated = tmp_path/'unrelated.json'
    unrelated.write_text('preserve')
    path.symlink_to(unrelated)
    with pytest.raises(ValueError, match='symlink'):
        docker_options(r, '/models')
    assert unrelated.read_text() == 'preserve'
