"""The locally distributed ARM64 multi-engine runtime."""

from __future__ import annotations

import os
import shlex
from pathlib import Path

from . import cluster

IMAGE = "dgx-kit/inference@sha256:469f428c54bd2307705239d8856f5babfeaaa26f63bb432176a478817bada246"
PREVIOUS_IMAGES = frozenset({"dgx-kit/inference@sha256:2f24c29cdb01e0e8348cb9817ea0669fdf2063fa1352734d0ae575bef27927c8"})
REVIEWED_IMAGES = PREVIOUS_IMAGES | {IMAGE}
ENGINES = {"vllm", "sglang", "llamacpp", "trtllm", "tensorfold", "velogb10", "flare"}


def uses_shared_runtime(image: str | None) -> bool:
    return bool(
        image
        and image.startswith(
            ("dgxkitv2/inference-shared@sha256:", "dgx-kit/inference@sha256:")
        )
    )


def cache_path(engine: str) -> Path:
    root = Path(
        os.environ.get("DGXKIT_SHARED_CACHE_DIR", "/home/q/.cache/dgx-kit-universal")
    )
    if not root.is_absolute():
        raise ValueError("DGXKIT_SHARED_CACHE_DIR must be an absolute host path")
    return root / engine


def prepare_cache(engine: str, host: str | None = None) -> None:
    path = cache_path(engine)
    if host:
        quoted = shlex.quote(str(path))
        rc, output = cluster.run(host, f"mkdir -p {quoted} && test -w {quoted}")
        if rc:
            raise ValueError(f"cannot prepare shared runtime cache on {host}: {output}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.mkdir(exist_ok=True)
    if os.geteuid() == 0:
        os.chown(path.parent, 1000, 1000)
        os.chown(path, 1000, 1000)
    elif os.geteuid() != 1000:
        raise ValueError("shared runtime cache must be prepared by UID 1000 or root")


def cache_options(engine: str) -> dict:
    options = {
        "volumes": {str(cache_path(engine)): {"bind": "/cache", "mode": "rw"}},
        "environment": {
            "HOME": "/cache",
            "XDG_CACHE_HOME": "/cache",
            "TMPDIR": "/cache",
            "CUDA_CACHE_PATH": "/cache/cuda",
            "TRITON_CACHE_DIR": "/cache/triton",
            "TORCHINDUCTOR_CACHE_DIR": "/cache/torchinductor",
            "TORCH_EXTENSIONS_DIR": "/cache/torch-extensions",
            "FLASHINFER_WORKSPACE_BASE": "/cache",
            "MAX_JOBS": "2",
            "NVCC_THREADS": "1",
        },
    }
    if engine == "vllm":
        options["environment"]["PYTHONPATH"] = "/opt/engines/vllm-kernels"
    return options
