import json

import pytest

from dgxkit.organization import Organization


@pytest.mark.parametrize("kind", ["models", "recipes"])
def test_folders_reject_nesting_without_changing_state(tmp_path, kind):
    org = Organization(str(tmp_path))
    folder = org.create(kind, "Work", None)
    before = org.file.read_bytes()
    with pytest.raises(ValueError, match="top-level"):
        org.create(kind, "Child", folder["id"])
    with pytest.raises(ValueError, match="top-level"):
        org.update(kind, folder["id"], "Work", folder["id"])
    assert org.file.read_bytes() == before


@pytest.mark.parametrize("kind", ["models", "recipes"])
def test_legacy_folders_flatten_without_losing_items_or_runtime_preferences(
    tmp_path, kind
):
    org = Organization(str(tmp_path))
    data = {
        "version": 1,
        kind: {
            "folders": [
                {"id": "root", "name": "Work", "parent_id": None},
                {"id": "child", "name": "Daily", "parent_id": "root"},
                {"id": "grandchild", "name": "Daily", "parent_id": "child"},
                {"id": "other", "name": "daily (2)", "parent_id": None},
            ],
            "items": {"model-a": "child", "model-b": "grandchild"},
        },
        "last_used": {"model-a": {"recipe_id": "saved-recipe"}},
        "runtime_publication": {"container": True},
    }
    org.file.write_text(json.dumps(data))
    tree = org.view(kind)
    assert json.loads(org.file.read_text()) == data
    assert {f["id"] for f in tree["folders"]} == {
        "root",
        "child",
        "grandchild",
        "other",
    }
    assert all(f["parent_id"] is None for f in tree["folders"])
    assert len({f["name"].casefold() for f in tree["folders"]}) == 4
    assert tree["items"] == data[kind]["items"]
    assert org.last_used("model-a") == "saved-recipe"
    assert org.publication("container") is True
    org.assign(kind, "model-c", "child")
    saved = json.loads(org.file.read_text())
    assert all(f["parent_id"] is None for f in saved[kind]["folders"])
    assert saved["last_used"] == data["last_used"]
    assert saved["runtime_publication"] == data["runtime_publication"]
    org.delete(kind, "child")
    assert org.view(kind)["items"] == {
        "model-a": None,
        "model-b": "grandchild",
        "model-c": None,
    }


def test_default_folder_persists_and_falls_back_when_deleted(tmp_path):
    org = Organization(str(tmp_path))
    active = org.create("models", "Active", None)
    other = org.create("models", "Other", None)
    org.assign("models", "model", other["id"])
    org.set_default("models", active["id"])
    assert (
        Organization(str(tmp_path)).view("models")["default_folder_id"] == active["id"]
    )
    assert "default_folder_id" not in org.view("recipes")
    before = org.file.read_bytes()
    with pytest.raises(ValueError, match="does not exist"):
        org.set_default("models", "missing")
    assert org.file.read_bytes() == before
    org.update("models", active["id"], "Renamed", None)
    assert org.view("models")["default_folder_id"] == active["id"]
    org.delete("models", active["id"])
    assert org.view("models")["default_folder_id"] is None
    assert org.view("models")["items"] == {"model": other["id"]}


def test_active_view_rejects_manual_model_assignment(tmp_path):
    org = Organization(str(tmp_path))
    active = org.create("models", "Active", None)
    before = org.file.read_bytes()
    with pytest.raises(ValueError, match="dynamic view"):
        org.assign("models", "model", active["id"])
    assert org.file.read_bytes() == before
    regular = org.create("models", "Work", None)
    org.assign("models", "model", regular["id"])
    assert org.view("models")["items"]["model"] == regular["id"]
