from dataclasses import replace

import pytest
import yaml

from dgxkit.recipes import Recipe
from dgxkit.shared_runtime import IMAGE
from dgxkit.store import ModelStore


def test_catalog_groups_recipes_without_merging_artifacts(tmp_path):
    from dgxkit.catalog import build_catalog

    a = Recipe(
        "one",
        "org/model",
        path=str(tmp_path / "weights"),
        quantization="fp8",
        image=IMAGE,
    )
    rows = build_catalog(
        [a, replace(a, name="two"), replace(a, name="other", quantization="nvfp4")],
        [],
        str(tmp_path),
    )
    assert sorted(len(r["recipe_ids"]) for r in rows) == [1, 2]
    first = next(r for r in rows if "one" in r["recipe_ids"])
    renamed = build_catalog([replace(a, name="renamed")], [], str(tmp_path))[0]
    assert first["id"] == renamed["id"]
    assert (
        len(
            build_catalog(
                [replace(a, revision="v1"), replace(a, name="v2", revision="v2")],
                [],
                str(tmp_path),
            )
        )
        == 2
    )
    assert (
        len(
            build_catalog(
                [
                    replace(a, gguf_file="q4.gguf"),
                    replace(a, name="q8", gguf_file="q8.gguf"),
                ],
                [],
                str(tmp_path),
            )
        )
        == 2
    )


def test_inventory_without_recipe_and_recipe_are_one_model(tmp_path):
    from dgxkit.catalog import build_catalog

    p = tmp_path / "weights"
    p.mkdir()
    item = {
        "path": str(p),
        "name": "Local",
        "format": "safetensors",
        "quantization": "fp8",
        "architecture": "Qwen3ForCausalLM",
        "size_bytes": 3,
        "gguf_files": [],
    }
    r = Recipe("one", "org/model", path=str(p), quantization="fp8")
    rows = build_catalog([r], [item], str(tmp_path))
    assert len(rows) == 1 and rows[0]["recipe_ids"] == ["one"]
    assert build_catalog([], [item], str(tmp_path))[0]["downloaded"]


def test_recipe_store_preserves_extensions_and_history(tmp_path):
    store = ModelStore(str(tmp_path))
    store.save(Recipe("test", "org/model", num_speculative_tokens=7, image=IMAGE))
    p = store.dir / "test.yaml"
    data = yaml.safe_load(p.read_text()) | {"future": {"advanced": [1, 2]}}
    p.write_text(yaml.safe_dump(data))
    store.save(replace(store.get("test"), title="Changed"))
    assert yaml.safe_load(p.read_text())["future"] == data["future"]
    version = store.versions("test")[0]
    store.restore("test", version)
    assert yaml.safe_load(p.read_text()) == data


def test_flat_folders_are_persistent_and_independent(tmp_path):
    from dgxkit.organization import Organization

    org = Organization(str(tmp_path))
    folder = org.create("models", "Work", None)
    org.assign("models", "model-id", folder["id"])
    org.create("recipes", "Work", None)
    before = org.view("models")
    with pytest.raises(ValueError):
        org.update("models", folder["id"], "Work", folder["id"])
    assert org.view("models") == before
    with pytest.raises(ValueError):
        org.create("models", "Work", None)
    org.delete("models", folder["id"])
    assert Organization(str(tmp_path)).view("models")["items"]["model-id"] is None
    assert org.view("recipes")["items"] == {}
    with pytest.raises(ValueError):
        org.assign("models", "model-id", "missing")
    with pytest.raises(ValueError):
        org.view("../models")


def test_capability_is_bound_to_image_format_and_topology():
    from dgxkit.capabilities import evaluate

    r = Recipe(
        "test", "org/qwen", image=IMAGE, config={"architectures": ["Qwen3ForCausalLM"]}
    )
    assert evaluate(r, IMAGE)["status"] == "supported"
    assert evaluate(replace(r, quantization="exl3"), IMAGE)["status"] == "unsupported"
    assert evaluate(r, "unknown/custom:latest")["status"] == "unknown"
    assert (
        evaluate(replace(r, config={"architectures": ["UnlistedModel"]}), IMAGE)[
            "status"
        ]
        == "unknown"
    )
    assert (
        evaluate(
            replace(r, engine="tensorfold", cluster={"workers": [{"host": "peer"}]}),
            IMAGE,
        )["status"]
        != "supported"
    )


def test_catalog_inventory_scans_are_cached(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from dgxkit.catalog import Catalog

    calls = []
    monkeypatch.setattr(
        "dgxkit.catalog.scan", lambda *args: calls.append(args) or {"models": []}
    )
    s = SimpleNamespace(
        settings=SimpleNamespace(model_paths=[str(tmp_path)], kinds={}),
        store=ModelStore(str(tmp_path)),
        models_root=str(tmp_path),
    )
    catalog = Catalog()
    for _ in range(10):
        assert catalog.models(s) == []
    assert len(calls) == 1
    s.settings.model_paths = [str(tmp_path / "other")]
    catalog.models(s)
    assert len(calls) == 2


def test_downloaded_remote_model_is_not_duplicated_as_inventory(tmp_path):
    from dgxkit.catalog import build_catalog

    path = tmp_path / "org--model"
    path.mkdir()
    item = {
        "path": str(path),
        "name": "model",
        "format": "safetensors",
        "quantization": None,
        "architecture": "LlamaForCausalLM",
        "size_bytes": 3,
        "gguf_files": [],
    }
    assert len(build_catalog([Recipe("a", "org/model")], [item], str(tmp_path))) == 1


def test_local_and_remote_recipes_for_same_weights_share_identity(tmp_path):
    from dgxkit.catalog import model_id

    remote = Recipe("remote", "org/model")
    local = replace(remote, name="local", path=str(tmp_path / "org--model"))
    assert model_id(remote, str(tmp_path)) == model_id(local, str(tmp_path))


def test_flash_next_exl3_architecture_alias_is_supported_by_velo_only():
    from dgxkit.capabilities import evaluate

    r = Recipe(
        "flash-next",
        "org/flash-next",
        engine="velogb10",
        image=IMAGE,
        quantization="exl3",
        draft_method="mtp",
        cluster={"workers": [{"host": "peer"}]},
        config={
            "architectures": ["Qwen4ExpForConditionalGeneration"],
            "model_type": "qwen4_exp",
        },
    )
    assert evaluate(r, IMAGE)["status"] == "supported"
    assert evaluate(replace(r, engine="vllm"), IMAGE)["status"] == "unsupported"
