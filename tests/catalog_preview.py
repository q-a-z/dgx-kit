import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import asyncio
import json
import os
import tempfile
from dataclasses import replace

import uvicorn

import dgxkit.api_models as routes
import dgxkit.api_services as service_routes
import dgxkit.app as app_module
from dgxkit.app import Services, create_app
from dgxkit.collectors.gpu import FakeGpu
from dgxkit.collectors.system import SystemCollector
from dgxkit.downloader import Downloader
from dgxkit.recipes import Recipe
from dgxkit.sampler import Sampler
from dgxkit.shared_runtime import IMAGE
from dgxkit.store import ModelStore
from tests.test_api import CFG, ROOT, FakeGateway, FakeImages, FakeRunner


async def idle(*args):
    await asyncio.Event().wait()


for key in ("first_run", "firmware_watch", "update_watch"):
    setattr(app_module, key, idle)
for key in ("watch_external", "watch_gateway"):
    setattr(routes, key, idle)
service_routes.SERVICES = {}


class Images(FakeImages):
    def image_for(self, engine):
        return IMAGE

    def choices(self, engine):
        return [IMAGE]


class Runner(FakeRunner):
    def __init__(self):
        super().__init__()
        if os.environ.get("DGXKIT_RECIPE_LAYOUT_PREVIEW") == "1":
            self.running = {"qwen-fast": 8000}

    def start(self, *args, **kwargs):
        raise AssertionError("No model starts in browser fixture")

    def stop(self, *args, **kwargs):
        raise AssertionError("No model stops in browser fixture")


fixture_dir = tempfile.TemporaryDirectory(prefix="dgxkit-catalog-preview-")
state = Path(fixture_dir.name) / "state"
weights = Path(fixture_dir.name) / "weights"
weights.mkdir(exist_ok=True)
folder = weights / "Qwen3"
folder.mkdir(exist_ok=True)
config = {**CFG, "architectures": ["Qwen3ForCausalLM"]}
(folder / "config.json").write_text(json.dumps(config))
(folder / "model.safetensors").write_bytes(b"fixture")
store = ModelStore(str(state))
if not store.list():
    recipe = Recipe(
        "qwen-fast",
        "Qwen/Qwen3",
        path=str(folder),
        image=IMAGE,
        config=config,
        weights_bytes=1000000,
        num_speculative_tokens=7,
    )
    if os.environ.get("DGXKIT_RECIPE_LAYOUT_PREVIEW") == "1":
        recipe = replace(recipe, quantization="fp8", kv_cache_dtype="fp8", max_context=32768, draft_method="dflash")
    store.save(recipe)
    store.save(replace(recipe, name="qwen-long", max_context=65536, **({"kv_cache_dtype": "bf16", "draft_method": None} if os.environ.get("DGXKIT_RECIPE_LAYOUT_PREVIEW") == "1" else {})))
    store.save(
        replace(recipe, name="qwen-unsupported", engine="velogb10", quantization=None)
    )
if os.environ.get("DGXKIT_RECIPE_LAYOUT_PREVIEW") == "1":
    for name, context, kv, draft in [
        ("qwen-balanced", 32768, "bf16", None),
        ("qwen-fp8-64k", 65536, "fp8", "dflash"),
        ("qwen-fp8-128k", 131072, "fp8", None),
        ("qwen-bf16-32k", 32768, "bf16", "dflash"),
        ("qwen-fp8-256k", 262144, "fp8", "dflash"),
    ]:
        store.save(replace(recipe, name=name, max_context=context, kv_cache_dtype=kv, draft_method=draft))

s = Services(
    root=str(ROOT),
    models_root=str(weights),
    state_dir=str(state),
    hf_token=None,
    sampler=Sampler(FakeGpu(), SystemCollector(str(ROOT))),
    store=store,
    runner=Runner(),
    images=Images(),
    downloader=Downloader(str(weights)),
    gateway=FakeGateway(),
)
app = create_app(s)


@app.middleware("http")
async def fixture_marker(request, call_next):
    response = await call_next(request)
    response.headers["X-Dgxkit-Fixture"] = "catalog-no-workloads"
    return response


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=18852)
