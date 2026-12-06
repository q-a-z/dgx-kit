"""Verify launch plans and cache options without starting inference containers."""

from dataclasses import replace

import pytest

from dgxkit import shared_runtime
from dgxkit.control import DockerRunner, docker_options, engine_command
from dgxkit.discover import parse
from dgxkit.images import ImageManager, Job
from dgxkit.recipes import Recipe
from dgxkit.sizing import Plan

PLAN = Plan(32768, 65536, 2**30, 4.0, True)
CLUSTER = {"workers": [{"host": "q@peer", "ip": "192.0.2.2"}], "node_port": 29542}


@pytest.mark.parametrize(
    "engine,entrypoint",
    [
        ("vllm", "/opt/runtime/bin/python"),
        ("sglang", "/opt/engines/sglang/launch-server"),
        ("llamacpp", "/opt/llama/bin/llama-server"),
        ("trtllm", "/opt/engines/tensorrt/launch-server"),
        ("tensorfold", "tensorfold-native"),
        ("velogb10", "/opt/velogb10/gb10_inference"),
    ],
)
def test_shared_launch_preserves_model_and_port(engine, entrypoint):
    r = Recipe(
        "shared",
        "org/model",
        engine=engine,
        image=shared_runtime.IMAGE,
        gguf_file="model.gguf",
        gpu_memory_utilization=0.4,
    )
    cmd = engine_command(r, PLAN, 8102, "/models")
    assert cmd[0] == entrypoint
    assert cmd[cmd.index("--port") + 1] == "8102"
    discovered = parse(cmd, shared_runtime.IMAGE)
    assert discovered and discovered["engine"] == engine and discovered["port"] == 8102
    assert "/models/org--model" in cmd or "/models/org--model/model.gguf" in cmd
    if engine == "vllm":
        assert cmd[1:4] == ["-m", "vllm.entrypoints.openai.api_server", "--model"]
        assert cmd[cmd.index("--kv-cache-memory-bytes") + 1] == str(PLAN.kv_bytes)
    if engine == "trtllm":
        assert cmd[cmd.index("--free_gpu_memory_fraction") + 1] == "0.4"
        assert "--kv_cache_free_gpu_memory_fraction" not in cmd
    if engine == "tensorfold":
        assert cmd[cmd.index("--max-inflight") + 1] == "4"
        assert cmd[cmd.index("--backend") + 1] == "cuda"


def test_shared_velo_tp2_uses_native_nodes_and_keeps_discovery_optional():
    r = Recipe(
        "shared",
        "org/model",
        engine="velogb10",
        image=shared_runtime.IMAGE,
        cluster=CLUSTER,
        quantization="exl3",
        kv_cache_dtype="fp8",
        draft_method="mtp",
    )
    cmd = engine_command(r, PLAN, 8102, "/models")
    assert cmd[0] == "/opt/velogb10/gb10_inference"
    assert cmd[cmd.index("--nodes") + 1] == "192.0.2.2:29542"
    assert cmd[cmd.index("--tp") + 1] == "2"
    assert cmd[cmd.index("--kv-cache") + 1] == "fp8"
    discovery = replace(r, cluster={**CLUSTER, "discovery_wait": 10})
    cmd = engine_command(discovery, PLAN, 8102, "/models")
    assert "--nodes" not in cmd
    assert cmd[cmd.index("--discover-wait") + 1] == "10"
    legacy = engine_command(
        replace(r, image="dgx-kit/velogb10:0.8.1"), PLAN, 8102, "/models"
    )
    assert legacy[0] == "/opt/velogb10/run_tp_server.sh"


def test_shared_cache_mounts_are_isolated_and_keep_recipe_overrides(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("DGXKIT_SHARED_CACHE_DIR", str(tmp_path))
    r = Recipe("shared", "org/model", image=shared_runtime.IMAGE, env={"MAX_JOBS": "1"})
    opts = docker_options(r, "/models")
    assert opts["volumes"][str(tmp_path / "vllm")] == {"bind": "/cache", "mode": "rw"}
    assert all(v["bind"] != "/root/.cache/vllm" for v in opts["volumes"].values())
    assert opts["environment"]["HOME"] == "/cache"
    assert opts["environment"]["TRITON_CACHE_DIR"] == "/cache/triton"
    assert opts["environment"]["MAX_JOBS"] == "1"
    assert opts["environment"]["PYTHONPATH"] == "/opt/engines/vllm-kernels"
    assert "PYTHONPATH" not in shared_runtime.cache_options("sglang")["environment"]
    assert (
        shared_runtime.cache_options("sglang")["volumes"]
        != shared_runtime.cache_options("vllm")["volumes"]
    )


def test_shared_velo_worker_gets_same_writable_cache_as_head(monkeypatch, tmp_path):
    monkeypatch.setenv("DGXKIT_SHARED_CACHE_DIR", str(tmp_path))
    prepared = []
    monkeypatch.setattr(
        shared_runtime,
        "prepare_cache",
        lambda engine, host=None: prepared.append((engine, host)),
    )

    class Containers:
        def __init__(self):
            self.runs = []
            self.containers = self

        def list(self, **kwargs):
            return []

        def run(self, *args, **kwargs):
            self.runs.append(kwargs)
            return object()

    head, peer = Containers(), Containers()
    runner = DockerRunner(head)
    runner.remote = lambda host: peer
    r = Recipe(
        "shared",
        "org/model",
        engine="velogb10",
        image=shared_runtime.IMAGE,
        cluster=CLUSTER,
    )
    runner.start(r, engine_command(r, PLAN, 8102, "/models"), 8102, "/models")
    assert prepared == [("velogb10", None), ("velogb10", "q@peer")]
    for opts in (head.runs[0], peer.runs[0]):
        assert opts["environment"]["HOME"] == "/cache"
        assert opts["volumes"][str(tmp_path / "velogb10")]["bind"] == "/cache"
        assert opts["working_dir"] == "/opt/velogb10"
        assert not any(v["bind"].startswith("/root/") for v in opts["volumes"].values())


def test_prepare_peer_cache_failure_aborts_before_containers(monkeypatch):
    monkeypatch.setattr(
        shared_runtime.cluster, "run", lambda *a: (1, "permission denied")
    )
    with pytest.raises(ValueError, match="permission denied"):
        shared_runtime.prepare_cache("vllm", "q@peer")


def test_shared_image_is_an_opt_in_choice_for_supported_engines():
    manager = ImageManager(catalog={"vllm": "legacy:v1", "atlas": "atlas:v1"})
    manager.overrides["vllm"] = "legacy:v1"
    manager.overrides["atlas"] = "atlas:v1"
    assert shared_runtime.IMAGE in manager.choices("vllm")
    assert shared_runtime.IMAGE not in manager.choices("atlas")
    assert manager.image_for("vllm") == "legacy:v1"


def test_registry_digest_is_preserved_in_both_pull_paths():
    calls = []

    class API:
        def pull(self, repo, tag, **kwargs):
            calls.append((repo, tag))
            return iter(())

    client = type("Client", (), {"api": API(), "images": API()})()
    manager = ImageManager(client=client, catalog={"vllm": shared_runtime.IMAGE})
    manager.overrides["vllm"] = shared_runtime.IMAGE
    manager.pull("vllm")
    manager._pull_job(Job("vllm", "pull", shared_runtime.IMAGE))
    repo, digest = shared_runtime.IMAGE.split("@")
    assert calls == [(repo, digest), (repo, digest)]
