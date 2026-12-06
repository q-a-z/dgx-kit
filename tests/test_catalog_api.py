from pathlib import Path
from dataclasses import replace

import pytest

from dgxkit.api_catalog import require_compatible as real_guard
from dgxkit.shared_runtime import IMAGE
from tests import test_api
from tests.test_api import model_body

env = test_api.env


@pytest.fixture
def catalog_env(env, monkeypatch):
    monkeypatch.setattr("dgxkit.api_catalog.require_compatible", real_guard)
    client, s, weights = env
    config = {**model_body()["config"], "architectures": ["Qwen3ForCausalLM"]}
    body = model_body(name="one", image=IMAGE, config=config, num_speculative_tokens=7)
    client.post("/api/models", json=body)
    client.post("/api/models", json={**body, "name": "two"})
    (weights / "org--Llama-8B").mkdir()
    return client, s, weights


def test_catalog_options_and_mismatch_never_start(catalog_env):
    client, s, _ = catalog_env
    rows = client.get("/api/catalog").json()
    assert len(rows) == 1 and rows[0]["recipe_ids"] == ["one", "two"]
    options = client.get(f"/api/catalog/{rows[0]['id']}/launch-options").json()
    assert options["recipes"][0]["compatibility"]["status"] == "supported"
    assert not s.runner.started
    url = f"/api/catalog/{rows[0]['id']}/start"
    assert (
        client.post(url, json={"recipe_id": "one", "fingerprint": "stale"}).status_code
        == 409
    )
    assert (
        client.post(
            url, json={"recipe_id": "missing", "fingerprint": "stale"}
        ).status_code
        == 409
    )
    assert not s.runner.started


def test_unsupported_legacy_start_is_also_guarded(catalog_env):
    client, s, _ = catalog_env
    s.store.save(replace(s.store.get("one"), quantization="exl3"))
    assert client.post("/api/models/one/start").status_code == 409
    assert not s.runner.started and not s.starting


def test_edit_duplicate_restore_preserve_unknown_and_do_not_touch_runtime(catalog_env):
    client, s, _ = catalog_env
    data = s.store.raw("one") | {"future": {"setting": "keep"}}
    s.store.save_raw(data)
    s.runner.running["one"] = 8101
    before = s.runner.status()
    gateway = list(s.gateway.synced)
    assert client.put("/api/recipes/one", json={"title": "Updated"}).status_code == 200
    assert s.store.raw("one")["future"] == data["future"]
    assert s.store.raw("one")["num_speculative_tokens"] == 7
    assert s.gateway.synced == gateway and s.runner.status() == before
    assert (
        client.post("/api/recipes/one/duplicate", json={"name": "copy"}).status_code
        == 201
    )
    assert s.store.raw("copy") == {**s.store.raw("one"), "name": "copy"}
    assert client.delete("/api/recipes/one").status_code == 409
    assert (
        client.post("/api/recipes/one/rename", json={"name": "new"}).status_code == 409
    )
    versions = client.get("/api/recipes/one/versions").json()
    assert client.post(f"/api/recipes/one/restore/{versions[-1]}").status_code == 200
    assert s.runner.status() == before


def test_folders_move_without_recipe_or_weight_changes(catalog_env):
    client, s, _ = catalog_env
    model = client.get("/api/catalog").json()[0]
    before = {p.name: p.read_bytes() for p in s.store.dir.glob("*")}
    folder = client.post(
        "/api/organization/models/folders", json={"name": "Work"}
    ).json()
    assert (
        client.put(
            f"/api/organization/models/items/{model['id']}",
            json={"folder_id": folder["id"]},
        ).status_code
        == 200
    )
    assert client.get("/api/catalog").json()[0]["folder_id"] == folder["id"]
    assert client.get("/api/organization/recipes").json()["folders"] == []
    assert (
        client.put(
            "/api/organization/models/items/missing", json={"folder_id": folder["id"]}
        ).status_code
        == 404
    )
    assert {p.name: p.read_bytes() for p in s.store.dir.glob("*")} == before
    assert not s.runner.started


def test_recipe_create_rename_and_delete_only_configuration(catalog_env):
    client, s, _ = catalog_env
    model = client.get("/api/catalog").json()[0]
    assert (
        client.post(
            "/api/recipes",
            json={
                "model_id": model["id"],
                "name": "sg",
                "engine": "sglang",
                "image": IMAGE,
            },
        ).status_code
        == 201
    )
    assert (
        client.post("/api/recipes/sg/rename", json={"name": "renamed"}).status_code
        == 200
    )
    assert client.delete("/api/recipes/renamed").status_code == 200
    assert not s.store.exists("renamed")
    assert not s.runner.started


def test_recipe_edits_preserve_live_publication_during_reconciliation(catalog_env):
    from dgxkit.api_models import published

    client, s, _ = catalog_env
    s.runner.running["one"] = 8101
    s.sampler.latest["models"]["one"] = {"port": 8101, "up": True}
    assert published(s, s.runner.status()) == {"one": 8101}
    assert client.put("/api/recipes/one", json={"publish": False}).status_code == 200
    assert not s.store.get("one").publish
    assert published(s, s.runner.status()) == {"one": 8101}
    assert (
        client.post("/api/models/one/publish", json={"publish": False}).status_code
        == 200
    )
    assert published(s, s.runner.status()) == {}


def test_catalog_launch_rejects_changed_recipe_after_readiness(
    catalog_env, monkeypatch
):
    import dgxkit.api_catalog as api

    client, s, _ = catalog_env
    model = client.get("/api/catalog").json()[0]
    options = client.get(f"/api/catalog/{model['id']}/launch-options").json()
    option = options["recipes"][0]
    original = api.readiness

    async def change_after_readiness(*args):
        ready = await original(*args)
        s.store.save(replace(s.store.get("one"), num_speculative_tokens=8))
        return ready

    monkeypatch.setattr(api, "readiness", change_after_readiness)
    response = client.post(
        f"/api/catalog/{model['id']}/start",
        json={"recipe_id": option["recipe_id"], "fingerprint": option["fingerprint"]},
    )
    assert response.status_code == 409 and not s.runner.started


def test_catalog_and_folder_mutations_respect_readonly(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from dgxkit.app import create_app
    from tests.test_api import (
        ROOT,
        Downloader,
        FakeGateway,
        FakeGpu,
        FakeImages,
        FakeRunner,
        ModelStore,
        Sampler,
        Services,
        SystemCollector,
    )

    state = str(tmp_path / "state")
    s = Services(
        root=str(ROOT),
        models_root=str(tmp_path),
        state_dir=state,
        hf_token=None,
        sampler=Sampler(FakeGpu(), SystemCollector(str(ROOT))),
        store=ModelStore(state),
        runner=FakeRunner(),
        images=FakeImages(),
        downloader=Downloader(str(tmp_path)),
        gateway=FakeGateway(),
    )
    monkeypatch.setenv("DGXKIT_READONLY", "1")
    with TestClient(create_app(s)) as client:
        assert client.get("/api/catalog").status_code == 200
        for method, path, body in [
            ("POST", "/api/organization/models/folders", {"name": "Work"}),
            ("PUT", "/api/recipes/example", {"title": "New"}),
            (
                "POST",
                "/api/catalog/missing/start",
                {"recipe_id": "example", "fingerprint": "x"},
            ),
        ]:
            assert client.request(method, path, json=body).status_code == 403
        assert not s.runner.started


def test_invalid_recipe_edit_is_atomic_and_stale_edits_are_rejected(catalog_env):
    from dgxkit.api_catalog import fingerprint

    client, s, _ = catalog_env
    before = s.store.raw("one")
    for change in (
        {"repo": None},
        {"num_speculative_tokens": "seven"},
        {"cluster": {"workers": ["peer"]}},
        {"extra_args": "invalid"},
    ):
        assert client.put("/api/recipes/one", json=change).status_code == 422
        assert s.store.raw("one") == before
    stale = fingerprint(before)
    assert (
        client.put("/api/recipes/one", json={"title": "First edit"}).status_code == 200
    )
    assert (
        client.put(
            "/api/recipes/one", json={"title": "Second edit", "fingerprint": stale}
        ).status_code
        == 409
    )
    assert s.store.get("one").title == "First edit"


def test_legacy_null_metadata_does_not_break_catalog_or_launch_options(catalog_env):
    client, s, _ = catalog_env
    data = s.store.raw("one") | {"config": None, "cluster": None}
    s.store.save_raw(data)
    models = client.get("/api/catalog")
    assert models.status_code == 200
    recipes = client.get("/api/recipes")
    assert recipes.status_code == 200
    legacy = next(r for r in recipes.json() if r["name"] == "one")
    assert legacy["compatibility"]["status"] == "unknown"
    model = next(m for m in models.json() if "one" in m["recipe_ids"])
    options = client.get(f"/api/catalog/{model['id']}/launch-options")
    assert options.status_code == 200
    recipe = next(r for r in options.json()["recipes"] if r["recipe_id"] == "one")
    assert not recipe["readiness"]["ready"]
    assert not s.runner.started


def test_model_start_can_disable_automatic_speed_check(catalog_env, monkeypatch):
    import asyncio

    from dgxkit.api_models import quick_after_up

    client, s, _ = catalog_env
    monkeypatch.setenv("DGXKIT_START_CHECKS", "0")

    def forbidden(*args, **kwargs):
        raise AssertionError("automatic benchmark must not run")

    monkeypatch.setattr("dgxkit.quickcheck.run", forbidden)
    assert client.post("/api/models/one/start").status_code == 200
    assert "one" not in s.quick_pending
    s.quick_pending.add("one")
    asyncio.run(quick_after_up(s, "one"))
    assert "one" not in s.quick_pending


def test_service_folder_moves_only_metadata(catalog_env):
    client, s, _ = catalog_env
    recipes = {p.name: p.read_bytes() for p in s.store.dir.glob("*")}
    running = s.runner.status()
    gateway = list(s.gateway.synced)
    folder = client.post(
        "/api/organization/models/folders", json={"name": "SystemOne"}
    ).json()
    for name in ("laya", "lev", "bekko"):
        url = f"/api/organization/models/items/service:{name}"
        assert client.put(url, json={"folder_id": folder["id"]}).status_code == 200
    items = client.get("/api/organization/models").json()["items"]
    assert all(
        items[f"service:{name}"] == folder["id"] for name in ("laya", "lev", "bekko")
    )
    assert (
        client.put(
            "/api/organization/models/items/service:unknown",
            json={"folder_id": folder["id"]},
        ).status_code
        == 404
    )
    assert (
        client.put(
            "/api/organization/models/items/service:laya", json={"folder_id": "missing"}
        ).status_code
        == 422
    )
    assert (
        client.put(
            "/api/organization/models/items/service:laya", json={"folder_id": None}
        ).status_code
        == 200
    )
    assert (
        client.delete(f"/api/organization/models/folders/{folder['id']}").status_code
        == 200
    )
    assert all(
        value is None
        for value in client.get("/api/organization/models").json()["items"].values()
    )
    assert {p.name: p.read_bytes() for p in s.store.dir.glob("*")} == recipes
    assert s.runner.status() == running and s.gateway.synced == gateway
    assert not s.runner.started


def test_default_folder_changes_no_workloads(catalog_env):
    client, s, _ = catalog_env
    gateway = list(s.gateway.synced)
    folder = client.post(
        "/api/organization/models/folders", json={"name": "Active"}
    ).json()
    response = client.put(
        "/api/organization/models/default-folder", json={"folder_id": folder["id"]}
    )
    assert response.status_code == 200
    assert (
        client.get("/api/organization/models").json()["default_folder_id"]
        == folder["id"]
    )
    assert (
        client.put(
            "/api/organization/models/default-folder", json={"folder_id": "missing"}
        ).status_code
        == 422
    )
    assert (
        client.put(
            "/api/organization/models/default-folder", json={"folder_id": None}
        ).status_code
        == 200
    )
    assert not s.runner.started and s.gateway.synced == gateway


def test_catalog_includes_local_worker_without_server(catalog_env, monkeypatch):
    client, s, _ = catalog_env
    worker = {
        "recipe_id": "one",
        "state": "running",
        "id": "worker-id",
        "role": "worker",
    }
    recipes = {p.name: p.read_bytes() for p in s.store.dir.glob("*")}
    gateway = list(s.gateway.synced)
    monkeypatch.setattr(
        s.runner,
        "worker_status",
        lambda: [worker, {**worker, "recipe_id": "unrelated"}],
    )
    rows = client.get("/api/catalog").json()
    assert len(rows) == 1 and rows[0]["instances"] == [worker]
    assert s.runner.status() == {} and not s.runner.started
    assert s.gateway.synced == gateway
    assert {p.name: p.read_bytes() for p in s.store.dir.glob("*")} == recipes
    monkeypatch.setattr(s.runner, "worker_status", list)
    assert client.get("/api/catalog").json()[0]["instances"] == []


def test_local_metadata_repairs_options_without_rewriting_recipe(catalog_env):
    import json
    from dgxkit.control import weights_path

    client, s, _ = catalog_env
    r = s.store.get('one')
    path = Path(weights_path(r, s.models_root))
    config = {**r.config, 'architectures': ['Qwen3_5MoeForCausalLM']}
    (path / 'config.json').write_text(json.dumps(config))
    s.store.save_raw({**s.store.raw('one'), 'config': {}})
    s.store.save_raw({**s.store.raw('two'), 'config': {}})
    before = s.store.raw('one')
    s.images.image_for = lambda engine: IMAGE
    rows = client.get('/api/catalog').json()
    model = next(m for m in rows if 'one' in m['recipe_ids'])
    assert model['architecture'] == 'Qwen3_5MoeForCausalLM'
    data = client.get(f"/api/catalog/{model['id']}/launch-options").json()
    engines = {e['engine']: e['compatibility']['status'] for e in data['engines']}
    assert all(engines[e] == 'supported' for e in ('vllm', 'sglang', 'trtllm'))
    assert data['recipes'][0]['compatibility']['status'] == 'supported'
    assert s.store.raw('one') == before
    assert not s.runner.started


def test_mlx_legacy_folder_membership_survives_metadata_correction(catalog_env):
    import json
    from dgxkit.api_catalog import organization
    from dgxkit.catalog import model_id
    from dgxkit.recipes import Recipe

    client, s, weights = catalog_env
    folder = weights / 'mlx'
    folder.mkdir()
    (folder / 'config.json').write_text(json.dumps({'architectures': ['Qwen3ForCausalLM'], 'quantization_config': {'bits': 4, 'mode': 'affine'}}))
    (folder / 'model.safetensors').write_bytes(b'fixture')
    legacy = model_id(Recipe('inventory', 'mlx', path=str(folder)), s.models_root)
    org = organization(s)
    keep = org.create('models', 'Keep', None)
    org.assign('models', legacy, keep['id'])
    rows = client.get('/api/catalog').json()
    model = next(m for m in rows if m['path'] == str(folder))
    assert model['quantization'] == 'mlx'
    assert model['folder_id'] == keep['id']
    options = client.get(f'/api/catalog/{legacy}/launch-options')
    assert options.status_code == 200
    assert not s.runner.started


def test_kv_estimate_unsaved_settings_does_not_save_or_start(catalog_env, monkeypatch):
    monkeypatch.setattr("dgxkit.memory_estimate.read_peer", lambda *args: (255, ""))
    client, s, _ = catalog_env
    before = s.store.raw("one")
    row = client.get("/api/catalog").json()[0]
    result = client.post("/api/kv/estimate", json={"model_id": row["id"], "engine": "vllm", "settings": {"max_context": 8192, "min_concurrency": 3, "cluster": {"workers": [{"host": "peer"}]}, "kv_cache_dtype": "fp8"}})
    assert result.status_code == 200, result.text
    assert result.json()["context"] == 8192 and result.json()["tp"] == 2
    assert result.json()["bytes_per_node"] > 0
    edited = client.post("/api/kv/estimate", json={"recipe_id": "one", "options": "--max-model-len 16384\n--kv-cache-dtype fp8\n--max-num-seqs 4"})
    assert edited.json()["context"] == 16384 and edited.json()["requests"] == 4
    assert s.store.raw("one") == before and not s.runner.started and not s.starting



def test_kv_estimate_reuses_selected_model_metadata_without_stale_settings(catalog_env, monkeypatch):
    import dgxkit.api_catalog as api
    client, s, _ = catalog_env
    model = client.get("/api/catalog").json()[0]
    calls = []
    original = api.find_model
    def find(*args):
        calls.append(True)
        return original(*args)
    monkeypatch.setattr(api, "find_model", find)
    one = client.post("/api/kv/estimate", json={"model_id": model["id"], "settings": {"max_context": 8192}}).json()
    two = client.post("/api/kv/estimate", json={"model_id": model["id"], "settings": {"max_context": 16384}}).json()
    assert len(calls) == 1 and two["minimum_per_node"] == 2 * one["minimum_per_node"]
    assert s.store.get("one").max_context != 16384


def test_kv_draft_memory_reports_peer_bottleneck_without_start(catalog_env, tmp_path, monkeypatch):
    import json
    from dgxkit.control import weights_path
    from dgxkit.memory_estimate import checkpoint_probe
    client, s, _ = catalog_env
    r = s.store.get("one")
    target = Path(weights_path(r, s.models_root))
    (target / "model.safetensors").write_bytes(b"target weights")
    draft = tmp_path / "draft"
    draft.mkdir()
    (draft / "config.json").write_text(json.dumps({"num_hidden_layers": 4, "num_attention_heads": 8, "num_key_value_heads": 2, "hidden_size": 1024}))
    (draft / "model.safetensors").write_bytes(b"draft weights")
    peer = checkpoint_probe([str(target), str(draft)], s.root)
    peer["available_bytes"] = 2**30
    monkeypatch.setattr("dgxkit.memory_estimate.read_peer", lambda *args: (0, json.dumps(peer)))
    before = s.store.raw("one")
    response = client.post("/api/kv/estimate", json={"recipe_id": "one", "settings": {"max_context": 8192, "draft_path": str(draft), "draft_method": "dflash", "cluster": {"head_ip": "head", "workers": [{"host": "peer"}]}}})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["draft"]["bytes_per_node"] > 0
    import time
    for _ in range(50):
        if not result.get("memory_pending"):
            break
        time.sleep(0.01)
        result = client.post("/api/kv/estimate", json={"recipe_id": "one", "settings": {"max_context": 8192, "draft_path": str(draft), "draft_method": "dflash", "cluster": {"head_ip": "head", "workers": [{"host": "peer"}]}}}).json()
    assert len(result["nodes"]) == 2 and result["nodes"][1]["status"] == "does_not_fit"
    assert result["nodes"][0]["draft_weights"] > 0
    assert s.store.raw("one") == before and not s.runner.started


def test_creation_options_skip_readiness_but_normal_picker_checks_it(catalog_env, monkeypatch):
    client, s, _ = catalog_env
    calls = []
    async def ready(*args):
        calls.append(True)
        return {"ready": False, "problems": ["test"], "peer_check_pending": False}
    monkeypatch.setattr("dgxkit.api_catalog.readiness", ready)
    model = client.get('/api/catalog').json()[0]
    url = f'/api/catalog/{model["id"]}/launch-options'
    result = client.get(url+'?check_ready=false').json()
    assert not calls and result['engines'] and all(not r['readiness']['ready'] for r in result['recipes'])
    assert client.get(url).status_code == 200 and calls
    assert not s.runner.started
