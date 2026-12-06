from dataclasses import replace
import json
from pathlib import Path

import pytest

from dgxkit.capabilities import evaluate
from dgxkit.images import DEFAULTS, ImageManager
from dgxkit.recipes import Recipe
from dgxkit.shared_runtime import IMAGE


@pytest.mark.parametrize('engine', ['vllm', 'sglang', 'trtllm'])
def test_generic_engines_default_to_pinned_shared_image(engine):
    assert DEFAULTS[engine] == IMAGE


def test_missing_pinned_image_does_not_silently_select_old_runtime(monkeypatch):
    manager = ImageManager(catalog={'vllm': IMAGE})
    monkeypatch.setattr(manager, 'is_ready', lambda image: False)
    monkeypatch.setattr(manager, 'found', lambda engine: 'legacy:old')
    assert manager.image_for('vllm') == IMAGE


@pytest.mark.parametrize('engine,arch', [
    ('vllm', 'Qwen3_5ForCausalLM'),
    ('vllm', 'Qwen3_5MoeForCausalLM'),
    ('vllm', 'MiniCPMV4_7ForConditionalGeneration'),
    ('sglang', 'Qwen3ForCausalLM'),
    ('sglang', 'MiniCPMV4_7ForConditionalGeneration'),
    ('trtllm', 'Qwen3ForCausalLM'),
])
def test_verified_runtime_architectures_have_launch_rules(engine, arch):
    r = Recipe('model', 'org/model', engine=engine, config={'architectures': [arch]})
    assert evaluate(r, IMAGE)['status'] == 'supported'


def test_external_packing_and_non_generative_tasks_stay_blocked():
    for engine in ('vllm', 'sglang', 'trtllm'):
        base = Recipe('model', 'org/model', engine=engine, config={'architectures': ['Qwen3ForCausalLM']})
        assert evaluate(replace(base, quantization='exl3'), IMAGE)['status'] == 'unsupported'
        mlx = replace(base, config={**base.config, 'quantization_config': {'bits': 4, 'mode': 'affine', 'group_size': 64}})
        assert evaluate(mlx, IMAGE)['status'] == 'unsupported'
        classifier = replace(base, config={'architectures': ['DebertaV2ForSequenceClassification']})
        assert evaluate(classifier, IMAGE)['status'] == 'unsupported'


def test_adapter_constraints_do_not_claim_silent_draft_or_multinode_support():
    r = Recipe('model', 'org/model', engine='trtllm', config={'architectures': ['Qwen3ForCausalLM']})
    assert evaluate(replace(r, draft_method='dflash', draft_path='/draft'), IMAGE)['status'] != 'supported'
    assert evaluate(replace(r, cluster={'workers': [{'host': 'peer'}]}), IMAGE)['status'] == 'unsupported'


def test_vllm_auto_and_dspark_use_supported_command_paths():
    r = Recipe('model', 'org/model', config={'architectures': ['Gemma4ForConditionalGeneration']}, draft_path='/draft')
    assert evaluate(replace(r, draft_method='auto'), IMAGE)['status'] == 'supported'
    assert evaluate(replace(r, draft_method='dspark'), IMAGE)['status'] == 'supported'


def test_metadata_hydration_repairs_memory_only(tmp_path):
    from dgxkit.model_metadata import hydrate_recipe
    config = {'architectures': ['Qwen3_5MoeForCausalLM'], 'hidden_size': 16}
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(config))
    r = Recipe('model', 'org/model', path=str(tmp_path), config={})
    hydrate_recipe(r, str(tmp_path))
    assert r.config == config
    assert json.loads(path.read_text()) == config
    assert list(tmp_path.iterdir()) == [path]


def test_mlx_scanner_preserves_a_legacy_catalog_identity(tmp_path):
    from dgxkit.library import describe
    from dgxkit.catalog import build_catalog, model_id
    config = {'architectures': ['Qwen3_5ForConditionalGeneration'], 'quantization_config': {'bits': 4, 'mode': 'affine'}}
    (tmp_path / 'config.json').write_text(json.dumps(config))
    item = describe(tmp_path, ['config.json', 'model.safetensors'])
    assert item['quantization'] == 'mlx'
    row = build_catalog([], [item], str(tmp_path))[0]
    legacy = model_id(Recipe('inventory', tmp_path.name, path=str(tmp_path)), str(tmp_path))
    assert legacy in row['legacy_ids']


def test_checkpoint_metadata_overrides_stale_snapshot(tmp_path):
    from dgxkit.model_metadata import hydrate_recipe
    (tmp_path / 'config.json').write_text(json.dumps({'architectures': ['Qwen3ForCausalLM']}))
    r = Recipe('model', 'org/model', path=str(tmp_path), config={'architectures': ['OldModel']})
    hydrate_recipe(r, str(tmp_path))
    assert r.config['architectures'] == ['Qwen3ForCausalLM']
