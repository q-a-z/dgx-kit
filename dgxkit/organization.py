"""Persistent virtual folders and launch preferences; never touches weight files."""

from __future__ import annotations

import json
import threading
import uuid
from copy import deepcopy
from pathlib import Path


class Organization:
    """Atomically store independent, flat model and recipe folders."""

    def __init__(self, state_dir: str):
        self.file = Path(state_dir) / "organization.json"
        self.lock = threading.RLock()

    def _load(self) -> dict:
        return (
            json.loads(self.file.read_text()) if self.file.exists() else {"version": 1}
        )

    def _save(self, data: dict) -> None:
        self.file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.file.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2))
        tmp.replace(self.file)

    def _tree(self, data: dict, kind: str) -> dict:
        if kind not in ("models", "recipes"):
            raise ValueError("choose models or recipes")
        tree = data.setdefault(kind, {"folders": [], "items": {}})
        if any(f.get("parent_id") is not None for f in tree["folders"]):
            # preserve identities and assignments when opening legacy nested folders.
            used = set()
            for folder in sorted(
                tree["folders"], key=lambda f: f.get("parent_id") is not None
            ):
                original = folder["name"]
                name = original
                suffix = 2
                while name.casefold() in used:
                    ending = f" ({suffix})"
                    name = original[: 80 - len(ending)] + ending
                    suffix += 1
                folder.update(name=name, parent_id=None)
                used.add(name.casefold())
        return tree

    def view(self, kind: str) -> dict:
        with self.lock:
            return deepcopy(self._tree(self._load(), kind))

    def set_default(self, kind: str, folder_id: str | None) -> dict:
        with self.lock:
            data = self._load()
            tree = self._tree(data, kind)
            if folder_id is not None and not any(
                f["id"] == folder_id for f in tree["folders"]
            ):
                raise ValueError("folder does not exist")
            tree["default_folder_id"] = folder_id
            self._save(data)
            return deepcopy(tree)

    def _validate(
        self, tree: dict, name: str, parent: str | None, folder_id: str | None = None
    ) -> str:
        name = name.strip()
        if not name or len(name) > 80 or any(ord(c) < 32 for c in name):
            raise ValueError("folder names need 1–80 printable characters")
        if parent is not None:
            raise ValueError("only top-level folders are supported")
        if any(
            f["id"] != folder_id
            and f["parent_id"] == parent
            and f["name"].casefold() == name.casefold()
            for f in tree["folders"]
        ):
            raise ValueError("a folder with that name already exists here")
        return name

    def create(self, kind: str, name: str, parent_id: str | None) -> dict:
        with self.lock:
            data = self._load()
            tree = self._tree(data, kind)
            row = {
                "id": uuid.uuid4().hex,
                "name": self._validate(tree, name, parent_id),
                "parent_id": parent_id,
            }
            tree["folders"].append(row)
            self._save(data)
            return row

    def update(
        self, kind: str, folder_id: str, name: str, parent_id: str | None
    ) -> dict:
        with self.lock:
            data = self._load()
            tree = self._tree(data, kind)
            row = next((f for f in tree["folders"] if f["id"] == folder_id), None)
            if row is None:
                raise FileNotFoundError(folder_id)
            row.update(
                name=self._validate(tree, name, parent_id, folder_id),
                parent_id=parent_id,
            )
            self._save(data)
            return row

    def delete(self, kind: str, folder_id: str) -> None:
        with self.lock:
            data = self._load()
            tree = self._tree(data, kind)
            row = next((f for f in tree["folders"] if f["id"] == folder_id), None)
            if row is None:
                raise FileNotFoundError(folder_id)
            parent = row["parent_id"]
            tree["folders"].remove(row)
            if tree.get("default_folder_id") == folder_id:
                tree["default_folder_id"] = None
            for f in tree["folders"]:
                if f["parent_id"] == folder_id:
                    self._validate(tree, f["name"], parent, f["id"])
                    f["parent_id"] = parent
            tree["items"] = {
                k: parent if v == folder_id else v for k, v in tree["items"].items()
            }
            self._save(data)

    def assign(self, kind: str, item_id: str, folder_id: str | None) -> None:
        with self.lock:
            data = self._load()
            tree = self._tree(data, kind)
            if folder_id is not None and not any(
                f["id"] == folder_id for f in tree["folders"]
            ):
                raise ValueError("folder does not exist")
            if kind == "models" and any(
                f["id"] == folder_id and f["name"].casefold() == "active"
                for f in tree["folders"]
            ):
                raise ValueError(
                    "Active is a dynamic view; models cannot be moved into it"
                )
            tree["items"][item_id] = folder_id
            self._save(data)

    def rename_item(self, kind: str, old: str, new: str) -> None:
        with self.lock:
            data = self._load()
            tree = self._tree(data, kind)
            if old in tree["items"]:
                tree["items"][new] = tree["items"].pop(old)
            for value in data.get("last_used", {}).values():
                if value.get("recipe_id") == old:
                    value["recipe_id"] = new
            self._save(data)

    def last_used(self, model_id: str, recipe_id: str | None = None) -> str | None:
        with self.lock:
            data = self._load()
            if recipe_id is not None:
                data.setdefault("last_used", {})[model_id] = {"recipe_id": recipe_id}
                self._save(data)
            return data.get("last_used", {}).get(model_id, {}).get("recipe_id")

    def publication(
        self, container_id: str, original: bool | None = None, clear: bool = False
    ) -> bool | None:
        """Keep a serving instance's publication separate from its next-start recipe."""
        with self.lock:
            data = self._load()
            values = data.setdefault("runtime_publication", {})
            if clear:
                values.pop(container_id, None)
                self._save(data)
            elif original is not None:
                values.setdefault(container_id, original)
                self._save(data)
            return values.get(container_id)
