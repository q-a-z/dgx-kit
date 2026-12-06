from pathlib import Path
import pytest
from dgxkit.store import ModelStore, _cached_recipe
from dgxkit.recipes import Recipe


def test_unchanged_files_parse_once_and_return_isolated_copies(tmp_path, monkeypatch):
    import dgxkit.store as module
    store = ModelStore(str(tmp_path))
    store.save(Recipe('test', 'local/model', config={'nested': {'value': 1}}))
    _cached_recipe.cache_clear()
    original = module.yaml.load
    calls = []
    def load(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)
    monkeypatch.setattr(module.yaml, 'load', load)
    one = store.raw('test')
    one['config']['nested']['value'] = 999
    assert store.raw('test')['config']['nested']['value'] == 1
    assert len(calls) == 1
    store.save_raw({**store.raw('test'), 'title': 'changed'})
    assert store.raw('test')['title'] == 'changed' and len(calls) == 2


def test_external_atomic_replace_invalidates_cache_and_unsafe_yaml_is_rejected(tmp_path):
    store = ModelStore(str(tmp_path))
    store.save(Recipe('test', 'local/model', title='one'))
    assert store.raw('test')['title'] == 'one'
    path = store.dir/'test.yaml'
    new = path.with_suffix('.tmp')
    new.write_text(path.read_text().replace('title: one','title: two'))
    new.replace(path)
    assert store.raw('test')['title'] == 'two'
    path.write_text('!!python/object/apply:os.system [echo unsafe]')
    with pytest.raises(Exception):
        store.raw('test')
