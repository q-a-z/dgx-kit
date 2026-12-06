"""Local checkpoint metadata without changing recipe files or loading weights."""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path


@lru_cache(maxsize=256)
def _config(path: str, modified: int, size: int) -> dict:
    value = json.loads(Path(path).read_text())
    return value if isinstance(value, dict) else {}


def local_config(directory: str | Path) -> dict:
    path = Path(directory) / "config.json"
    try:
        stat = path.stat()
        return deepcopy(_config(str(path), stat.st_mtime_ns, stat.st_size))
    except (OSError, ValueError):
        return {}


def hydrate_recipe(recipe, models_root: str) -> None:
    from .control import weights_path

    disk = local_config(weights_path(recipe, models_root))
    if disk:
        merged = dict(recipe.config or {})
        merged.update({k: v for k, v in disk.items() if v is not None and (k != "architectures" or v)})
        recipe.config = merged


def weight_quantization(config: dict | None, explicit: str | None = None) -> str | None:
    config = config or {}
    quant = config.get("quantization_config") or config.get("quantization") or {}
    if not isinstance(quant, dict):
        quant = {}
    if quant.get("mode") == "affine" and quant.get("bits"):
        return "mlx"
    method = explicit if explicit and explicit.lower() != "auto" else quant.get("quant_method") or explicit
    return str(method).lower().replace("compressed_tensors", "compressed-tensors") if method else None
