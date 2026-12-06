"""Model settings on disk: one YAML file per model, with every saved version kept."""

from __future__ import annotations

import re
from copy import deepcopy
from functools import lru_cache
import time
from dataclasses import fields
from pathlib import Path

import yaml

from .recipes import Recipe

NAME = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")


@lru_cache(maxsize=1024)
def _cached_recipe(path: str, mtime: int, ctime: int, size: int, inode: int) -> dict:
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    return yaml.load(Path(path).read_text(), Loader=loader) or {}


class ModelStore:
    def __init__(self, state_dir: str):
        self.dir = Path(state_dir) / "models"
        self.history = Path(state_dir) / "models-history"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.history.mkdir(parents=True, exist_ok=True)

    def _path(self, name: str) -> Path:
        if not NAME.match(name):
            raise ValueError(
                "model names use lowercase letters, digits, dot, dash and underscore"
            )
        return self.dir / f"{name}.yaml"

    def list(self) -> list[Recipe]:
        return [self.get(p.stem) for p in sorted(self.dir.glob("*.yaml"))]

    def raw(self, name: str) -> dict:
        path = self._path(name)
        stat = path.stat()
        return deepcopy(_cached_recipe(str(path), stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size, stat.st_ino))

    def get(self, name: str) -> Recipe:
        data = self.raw(name)
        known = {f.name for f in fields(Recipe)}
        return Recipe(**{k: v for k, v in data.items() if k in known})

    def exists(self, name: str) -> bool:
        return self._path(name).exists()

    def save(self, r: Recipe) -> None:
        existing = self.raw(r.name) if self.exists(r.name) else {}
        self.save_raw({**existing, **r.to_dict()})

    def save_raw(self, data: dict) -> None:
        """Keep complete YAML values, including fields newer than this controller."""
        path = self._path(data["name"])
        if path.exists():  # keep the old version before overwriting
            stamp = f"{time.strftime('%Y%m%d-%H%M%S')}-{time.time_ns()}"
            (self.history / f"{data['name']}.{stamp}.yaml").write_text(path.read_text())
        tmp = path.with_suffix(".tmp")
        tmp.write_text(yaml.safe_dump(data, sort_keys=False))
        tmp.replace(path)  # atomic on the same filesystem

    def versions(self, name: str) -> list[str]:
        self._path(name)  # validates the name before it goes into a glob
        return sorted(p.name for p in self.history.glob(f"{name}.*.yaml"))

    def restore(self, name: str, version: str) -> Recipe:
        if version not in self.versions(name):  # also blocks path tricks in `version`
            raise ValueError("no such version")
        data = yaml.safe_load((self.history / version).read_text())
        self.save_raw(data)
        return self.get(name)

    def rename(self, old: str, new: str) -> None:
        """Move a model's file and its saved versions to a new name (the name is also inside each file)."""
        src, dst = self._path(old), self._path(new)
        if dst.exists():
            raise ValueError("a model with that name exists")
        for v in self.versions(old):
            f = self.history / v
            data = yaml.safe_load(f.read_text()) or {}
            data["name"] = new
            (self.history / v.replace(f"{old}.", f"{new}.", 1)).write_text(
                yaml.safe_dump(data, sort_keys=False)
            )
            f.unlink()
        data = yaml.safe_load(src.read_text()) or {}
        data["name"] = new
        tmp = dst.with_suffix(".tmp")
        tmp.write_text(yaml.safe_dump(data, sort_keys=False))
        tmp.replace(dst)
        src.unlink()

    def delete(self, name: str) -> None:
        self._path(name).unlink(missing_ok=True)
