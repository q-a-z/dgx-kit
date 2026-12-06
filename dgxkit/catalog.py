"""Stable weight-artifact identities and a cached, read-only model inventory."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path

from .control import weights_path
from .library import scan
from .recipes import Recipe
from .model_metadata import local_config


def model_id(r: Recipe, models_root: str) -> str:
    """Identify weights without depending on recipe names, engines or launch knobs."""
    source = str(Path(weights_path(r, models_root)).resolve())
    identity = [
        source,
        r.revision or "",
        "gguf" if r.gguf_file else r.quantization or "",
        str(Path(r.gguf_file)) if r.gguf_file else "",
    ]
    return "m-" + hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:24]


def build_catalog(
    recipes: list[Recipe], inventory: list[dict], models_root: str
) -> list[dict]:
    """Combine explicit launch targets with local artifacts, keeping variants separate."""
    rows = {}
    local = {str(Path(i["path"]).resolve()): i for i in inventory}
    for r in recipes:
        key = model_id(r, models_root)
        path = weights_path(r, models_root)
        item = local.get(str(Path(path).resolve()), {})
        archs = (r.config or {}).get("architectures") or local_config(path).get("architectures") or []
        row = rows.setdefault(
            key,
            {
                "id": key,
                "title": item.get("name") or r.repo.split("/")[-1],
                "repo": r.repo,
                "path": r.path,
                "revision": r.revision,
                "quantization": r.quantization,
                "format": "gguf" if r.gguf_file else item.get("format", "safetensors"),
                "gguf_file": r.gguf_file,
                "architecture": (
                    archs[0]
                    if isinstance(archs, list) and archs
                    else archs or item.get("architecture")
                ),
                "size_bytes": item.get("size_bytes", r.weights_bytes),
                "downloaded": Path(path).exists()
                and not (Path(path) / ".dgxkit-incomplete").exists(),
                "recipe_ids": [],
                "locations": [path] if Path(path).exists() else [],
            },
        )
        row["recipe_ids"].append(r.name)
    for item in inventory:
        variants = item.get("gguf_files") or [None]
        for variant in variants:
            target = str(Path(item["path"]).resolve())
            hits = [
                row
                for row in rows.values()
                if any(str(Path(p).resolve()) == target for p in row["locations"])
                and row["gguf_file"] == variant
            ]
            if hits:
                continue
            r = Recipe(
                "inventory",
                item["name"],
                path=item["path"],
                gguf_file=variant,
                quantization=item.get("quantization"),
            )
            key = model_id(r, models_root)
            rows[key] = {
                "id": key,
                "title": item["name"],
                "repo": item["name"],
                "path": item["path"],
                "revision": None,
                "format": item["format"],
                "quantization": item.get("quantization"),
                "gguf_file": variant,
                "architecture": item.get("architecture"),
                "size_bytes": item["size_bytes"],
                "downloaded": not (Path(item["path"]) / ".dgxkit-incomplete").exists(),
                "recipe_ids": [],
                "legacy_ids": [model_id(Recipe("inventory", item["name"], path=item["path"]), models_root)] if item.get("quantization") == "mlx" else [],
                "locations": [item["path"]],
            }
    return sorted(rows.values(), key=lambda row: (row["title"].casefold(), row["id"]))


class Catalog:
    """Cache filesystem inventory across polling, folder changes and launch dialogs."""

    def __init__(self):
        self.lock = threading.Lock()
        self.key = None
        self.scanned_at = 0
        self.inventory = []

    def models(self, services) -> list[dict]:
        settings = services.settings
        key = (settings.model_paths, settings.kinds)
        with self.lock:
            if self.key != key or time.monotonic() - self.scanned_at > 30:
                found = scan(settings.model_paths, settings.kinds)
                self.inventory = found["models"]
                self.key, self.scanned_at = key, time.monotonic()
            return build_catalog(
                services.store.list(), self.inventory, services.models_root
            )
