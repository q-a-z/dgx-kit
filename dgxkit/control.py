"""Model control: build engine command lines and run one container per model.

DGX-kit only ever touches containers carrying its own label, so anything else
on the box (including model servers someone started by hand) is left alone.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import socket
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from . import cluster, shared_runtime
from .recipes import Recipe
from .sizing import Plan

LABEL = "dgxkit.model"
PORT_RANGE = range(8100, 8200)
RDMA_DEVICES = [
    "/dev/infiniband/rdma_cm:/dev/infiniband/rdma_cm:rwm",
    *(f"/dev/infiniband/uverbs{i}:/dev/infiniband/uverbs{i}:rwm" for i in range(4)),
]


def model_dir(models_root: str, repo: str) -> str:
    return str(Path(models_root) / repo.replace("/", "--"))


def weights_path(r: Recipe, models_root: str) -> str:
    """Where the model's weights are: a library folder, or DGX-kit's own download folder."""
    return r.path or model_dir(models_root, r.repo)


def gguf_path(r: Recipe, models_root: str) -> Path:
    """The GGUF file of a llama.cpp model. The name in the recipe is meant relative to the model folder, but people also
    write it relative to the models folder (gguf/model.gguf), so try that too, then look for the file by name in the folder."""
    base, name = Path(weights_path(r, models_root)), r.gguf_file or ""
    for c in (base / name, Path(models_root) / name):
        if c.is_file():
            return c
    hit = next(base.rglob(Path(name).name), None) if name and base.is_dir() else None
    return hit or base / name


def draft_path(r: Recipe, models_root: str) -> str | None:
    if r.draft_path:
        return r.draft_path
    return model_dir(models_root, r.draft_repo) if r.draft_repo else None


def mounts(r: Recipe, models_root: str, core_path: str | None = None) -> dict:
    """Read-only bind mounts for everything the container reads, at the same paths.

    core_path is the core this container will open: a peer's own path may differ from the head's
    (on the second Spark the same core is seen through its NFS mount), and the file must be mounted
    where that container looks for it.
    """
    if r.engine == "flare":
        # Rank one receives its package ranges from rank zero; only rank zero needs the package file.
        out = {models_root: {"bind": models_root, "mode": "ro"}}
        # A prepared core usually lives outside the models folder, so the folder holding it is
        # mounted at that same path: a symlink under models_root does not help because its target
        # is not mounted. The existence test runs on the node that mounts it, not here: a peer's
        # path (the same core through its NFS mount) is absent from this container and from any
        # other node, so only the shape of the path is checked here.
        for source in (core_path, weights_path(r, models_root)):
            if not source or not str(source).startswith("/"):
                continue
            folder = str(Path(source).parent)
            if folder not in out and folder != "/":
                out[folder] = {"bind": folder, "mode": "ro"}
        if Path("/tmp/flare-export-cache").is_dir():
            out["/tmp/flare-export-cache"] = {"bind": "/tmp/flare-export-cache", "mode": "ro"}
        return out
    dirs = {models_root, weights_path(r, models_root)}
    if draft_path(r, models_root):
        dirs.add(draft_path(r, models_root))
    return {d: {"bind": d, "mode": "ro"} for d in sorted(dirs)}


def jit_caches(engine: str) -> tuple[dict, dict]:
    """Volumes and environment for engines that compile kernels on first use.

    Compiled kernels live on the host, so they're built once, not on every start. The compile is capped at two
    jobs: uncapped, ninja and nvcc run one compiler per core and the container hits its memory limit and is
    killed mid-build (seen on a Nemotron start). Shared with llmctl's caches when it left them in ~/.cache.
    """
    if engine in ("llamacpp", "atlas", "velogb10"):  # llama.cpp is built ahead; Atlas ships its kernels precompiled, no runtime compilation
        return {}, {}
    root = Path(os.environ.get("DGXKIT_CACHE_DIR") or Path.home() / ".cache")
    vols = {}
    for host, inside in (("flashinfer", "/root/.cache/flashinfer"), ("vllm-jit", "/root/.cache/vllm")):
        (root / host).mkdir(parents=True, exist_ok=True)
        vols[str(root / host)] = {"bind": inside, "mode": "rw"}
    return vols, {"MAX_JOBS": "2", "NVCC_THREADS": "1"}


def docker_options(r: Recipe, models_root: str, node_ip: str | None = None, core_path: str | None = None) -> dict:
    """Volumes, environment and container limits, including what an imported llmctl .conf asked for."""
    d = r.docker or {}
    vols = mounts(r, models_root, core_path)
    shared = shared_runtime.uses_shared_runtime(r.image)
    cache_opts = shared_runtime.cache_options(r.engine) if shared else None
    cache_vols, cache_env = (cache_opts["volumes"], cache_opts["environment"]) if cache_opts else jit_caches(r.engine)
    vols.update(cache_vols)
    if r.engine == "trtllm" and (r.draft_method == "mtp" or r.kv_cache_dtype not in (None, "auto")):
        from .engine_mtp import prepare_trt_options
        prepare_trt_options(r)
    vols.update(recipe_volumes(r))
    cluster_env = cluster.env(r, node_ip or r.cluster["head_ip"]) if cluster.is_cluster(r) and r.engine != "velogb10" else {}
    if r.engine == "velogb10" and cluster.is_cluster(r) and not shared:
        vols["/home/q/.cache/gb10_tp"] = {"bind": "/root/.cache/gb10_tp", "mode": "rw"}
    out = {"volumes": vols, "environment": {**cache_env, **cluster_env, **(r.env or {})} or None}
    if cluster_env or (r.engine in ("velogb10", "flare") and cluster.is_cluster(r)):
        out["devices"] = RDMA_DEVICES  # pass verbs character devices, not the /dev/infiniband directory
        out["cap_add"] = ["IPC_LOCK"]  # Flare's Engram reader needs io_uring on both ranks
    for key in ("mem_limit", "shm_size", "user"):
        if d.get(key):
            out[key] = d[key]
    if shared and r.engine == "velogb10":
        out["working_dir"] = "/opt/velogb10"
    if d.get("security_opt"):  # e.g. ["seccomp=unconfined"]: Docker's default profile blocks io_uring
        out["security_opt"] = [str(o) for o in d["security_opt"]]
    return out


def recipe_volumes(r: Recipe) -> dict:
    vols = {}
    for v in (r.docker or {}).get("volumes") or []:
        parts = str(v).split(":")
        if len(parts) >= 2 and parts[0].startswith("/"):
            vols[parts[0]] = {"bind": parts[1], "mode": parts[2] if len(parts) > 2 else "rw"}
    return vols


def extra_tokens(lines: list[str]) -> list[str]:
    """Extra flags are kept as the user wrote them, a flag and its value per line; the engine gets them as separate arguments."""
    out: list[str] = []
    for line in lines:
        if line.lstrip()[:1] in ("{", "["):  # a bare JSON value from an older import stays one argument
            out.append(line)
        else:
            out += shlex.split(line)
    return out


def engine_command(r: Recipe, p: Plan, port: int, models_root: str) -> list[str]:
    shared = shared_runtime.uses_shared_runtime(r.image)
    path = weights_path(r, models_root)
    draft = draft_path(r, models_root)
    if cluster.is_cluster(r) and r.engine not in ("vllm", "velogb10", "flare"):
        raise ValueError("managed cluster launches require vLLM, veloGB10 or Flare")
    if r.engine == "velogb10":
        if r.kv_cache_bytes is not None or r.fill_memory:
            raise ValueError("veloGB10 allocates KV per lane; use context and concurrency instead of a fixed KV pool or fill_memory")
        exl3 = r.quantization == "exl3"
        kv = ({"auto": "q8", "q8": "q8", "bf16": "f16", "fp16": "f16", "fp8": "fp8"} if exl3 else
              {"auto": "bf16", "bf16": "bf16", "fp16": "bf16", "fp8": "k8v8"}).get(r.kv_cache_dtype)
        if kv is None:
            raise ValueError("veloGB10 KV type must be auto, q8, bf16, fp16 or fp8")
        if cluster.is_cluster(r):
            addresses = [cluster.worker_ip(w) for w in cluster.workers(r)]
            if not all(addresses):
                raise ValueError("each Velo-Fabric peer needs a fabric IP")
            discovery_wait = (r.cluster or {}).get("discovery_wait")
            if discovery_wait is not None or shared:
                cmd = ["/opt/velogb10/gb10_inference", "--server", "--model-dir", path,
                       "--model-name", r.name, "--host", "0.0.0.0", "--port", str(port),
                       "--max-seq-len", str(p.context_tokens), "--max-batch", str(max(1, int(p.concurrency))),
                       "--tp", str(cluster.size(r)), "--kv-cache", kv]
                if discovery_wait is not None:
                    cmd += ["--discover-wait", str(discovery_wait)]
                else:
                    node_port = int((r.cluster or {}).get("node_port") or 29500)
                    cmd += ["--nodes", ",".join(f"{address}:{node_port}" for address in addresses)]
            else:
                node_port = int((r.cluster or {}).get("node_port") or 29500)
                nodes = ",".join(f"{address}:{node_port}" for address in addresses)
                cmd = ["/opt/velogb10/run_tp_server.sh", "--model-dir", path,
                       "--node", nodes, "--tp", str(cluster.size(r)), "--port", str(port),
                       "--max-seq-len", str(p.context_tokens), "--max-batch", str(max(1, int(p.concurrency))),
                       "--", "--model-name", r.name, "--kv-cache", kv]
        else:
            cmd = ["/opt/velogb10/gb10_inference", "--server", "--model-dir", path,
                   "--model-name", r.name, "--host", "0.0.0.0", "--port", str(port),
                   "--max-seq-len", str(p.context_tokens),
                   "--max-batch", str(max(1, int(p.concurrency))), "--kv-cache", kv]
        if draft:
            if r.draft_method not in ("dflash", "dflash2"):
                raise ValueError("veloGB10 external drafts require dflash or dflash2")
            cmd += ["--spec-source", r.draft_method, "--draft-dir", draft]
        elif r.draft_method not in (None, "mtp"):
            raise ValueError("veloGB10 requires a draft model for dflash/dflash2")
        cmd += ["--mtp", "auto" if r.draft_method else "off"]
    elif r.engine == "flare":
        if not cluster.is_cluster(r):
            raise ValueError("Flare serving requires a cluster recipe")
        c = r.cluster
        rendezvous = f"{c['head_ip']}:{c.get('master_port') or 29800}"
        cmd = ["flare", "run", path, "--rank", "0", "--rendezvous", rendezvous,
               "--host", "0.0.0.0", "--port", str(port)]
    elif r.engine == "vllm":
        cmd = ["vllm", "serve", path, "--served-model-name", r.name,
               "--host", "0.0.0.0", "--port", str(port),
               "--max-model-len", str(p.context_tokens),
               "--kv-cache-memory-bytes", str(p.cache_bytes),
               "--max-num-seqs", str(max(1, int(r.min_concurrency)))]
        if shared:
            cmd = ["/opt/runtime/bin/python", "-m", "vllm.entrypoints.openai.api_server", "--model", *cmd[2:]]
        util = r.gpu_memory_utilization or p.gpu_fraction
        if util:
            cmd += ["--gpu-memory-utilization", str(util)]
        if r.kv_cache_dtype != "auto":
            cmd += ["--kv-cache-dtype", r.kv_cache_dtype]
        if cluster.is_cluster(r):
            cmd += cluster.head_args(r)
        if draft or r.draft_method == "mtp":
            spec = {"method": r.draft_method or "draft_model",
                    "num_speculative_tokens": r.num_speculative_tokens, **(r.speculative_extra or {})}
            if draft:
                spec["model"] = draft
            if spec["method"] == "auto":
                del spec["method"]  # vLLM reads the method from the draft's own config
            cmd += ["--speculative-config", json.dumps(spec)]
    elif r.engine == "sglang":
        cmd = ["python3", "-m", "sglang.launch_server", "--model-path", path,
               "--served-model-name", r.name, "--host", "0.0.0.0", "--port", str(port),
               "--context-length", str(p.context_tokens),
               "--max-total-tokens", str(p.kv_pool_tokens),
               "--max-running-requests", str(max(1, int(r.min_concurrency))), "--enable-metrics"]
        if shared:
            cmd = ["/opt/engines/sglang/launch-server", *cmd[3:]]
        if p.state_pool_size and not any(t.split("=", 1)[0] == "--max-mamba-cache-size" for t in extra_tokens(r.extra_args)):
            cmd += ["--max-mamba-cache-size", str(p.state_pool_size)]
        if r.kv_cache_dtype == "fp8":
            cmd += ["--kv-cache-dtype", "fp8_e4m3"]
        if r.draft_method == "mtp":
            from .engine_mtp import sglang_args
            cmd += sglang_args(r, path)
        elif draft:
            cmd += ["--speculative-algorithm", {"dflash2": "DFLASH", "draft_model": "EAGLE"}.get(r.draft_method, (r.draft_method or "eagle").upper()),
                    "--speculative-draft-model-path", draft,
                    "--speculative-num-draft-tokens", str(r.num_speculative_tokens)]
    elif r.engine == "llamacpp":
        if not r.gguf_file:
            raise ValueError("pick a GGUF file first")
        slots = max(1, int(p.concurrency))
        # /app/llama-server is where both the upstream server-cuda image and our GB10 build keep it.
        cmd = ["/app/llama-server", "-m", str(gguf_path(r, models_root)), "--alias", r.name,
               "--host", "0.0.0.0", "--port", str(port),
               # llama.cpp splits -c across slots, so ask for context x slots.
               "-c", str(p.context_tokens * slots), "--parallel", str(slots),
               "-ngl", "999", "--metrics", "--slots"]
        if r.kv_cache_dtype not in (None, "auto"):
            dtype = {"fp8": "f8_e4m3", "bf16": "bf16", "fp16": "f16"}.get(r.kv_cache_dtype)
            if dtype is None:
                raise ValueError("unsupported llama.cpp KV cache dtype")
            cmd += ["--cache-type-k", dtype, "--cache-type-v", dtype]
        if shared:
            cmd[0] = "/opt/llama/bin/llama-server"
    elif r.engine == "atlas":
        # `spark` is the image's own binary. Atlas counts everything (weights, buffers, KV, reserves) against
        # --gpu-memory-utilization and sizes its KV cache to what is left, so the cap is the number to set.
        slots = max(1, int(p.concurrency))
        cmd = ["spark", "serve", path, "--model-name", r.name, "--bind", "0.0.0.0", "--port", str(port),
               "--max-seq-len", str(p.context_tokens), "--max-num-seqs", str(slots), "--max-batch-size", str(slots),
               "--no-tui"]
        util = r.gpu_memory_utilization or p.gpu_fraction
        if util:
            cmd += ["--gpu-memory-utilization", str(util)]
        kv = {"fp8_e4m3": "fp8", "fp8": "fp8", "bf16": "bf16", "nvfp4": "nvfp4"}.get(r.kv_cache_dtype)
        if kv:
            cmd += ["--kv-cache-dtype", kv]
        if draft:
            cmd += ["--dflash", "--draft-model", draft]  # DFlash is the only draft-model method it takes
        elif r.draft_method == "mtp":
            cmd += ["--speculative"]  # the model's own MTP heads
    elif r.engine == "trtllm":
        slots = max(1, int(p.concurrency))
        # The image's entrypoint script sets LD_LIBRARY_PATH (TensorRT, NIXL); the runner replaces the entrypoint with the
        # command's first word, so run it through that script or `import tensorrt` fails. trtllm-serve has no served-name
        # flag: /v1/models lists the weights path, and the gateway's model field is not checked against it.
        cmd = ["/opt/nvidia/nvidia_entrypoint.sh", "trtllm-serve", path, "--host", "0.0.0.0", "--port", str(port),
               "--max_seq_len", str(p.context_tokens), "--max_batch_size", str(slots),
               "--max_num_tokens", str(min(32768, p.context_tokens))]
        util = r.gpu_memory_utilization if r.kv_cache_dtype not in (None, "auto") else r.gpu_memory_utilization or p.gpu_fraction
        if util:  # TensorRT applies this to memory remaining after weights; explicit KV uses a token cap.
            cmd += ["--kv_cache_free_gpu_memory_fraction", str(util)]
        if shared:
            cmd = ["/opt/engines/tensorrt/launch-server", *cmd[2:]]
            if util:
                cmd[cmd.index("--kv_cache_free_gpu_memory_fraction")] = "--free_gpu_memory_fraction"
        if r.draft_method == "mtp" or r.kv_cache_dtype not in (None, "auto"):
            from .engine_mtp import trt_args
            cmd += trt_args(r)
    elif r.engine == "tensorfold":
        cmd = ["tensorfold", "serve", path, "--host", "0.0.0.0", "--port", str(port),
               "--name", r.name, "--context", str(p.context_tokens),
               "--parallel", str(max(1, int(p.concurrency)))]
        if draft:
            cmd += ["--drafter", draft]
        if shared:
            cmd[0] = "tensorfold-native"
            cmd[cmd.index("--parallel")] = "--max-inflight"
            cmd += ["--backend", "cuda", "--no-update-check"]
    else:
        raise ValueError(f"unknown engine {r.engine}")
    return cmd + extra_tokens(r.extra_args)


def port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("0.0.0.0", port))
            return True
        except OSError:
            return False


def pick_port(taken: set[int], is_free=port_free) -> int:
    for port in PORT_RANGE:
        if port not in taken and is_free(port):
            return port
    raise RuntimeError(f"no free port in {PORT_RANGE.start}-{PORT_RANGE.stop - 1}")


@dataclass
class StartCheck:
    ok: bool
    problems: list[str]


def check_start(r: Recipe, p: Plan, models_root: str, image_ready: bool) -> StartCheck:
    problems = []
    if not image_ready:
        problems.append(f"image for {r.engine} isn't ready yet")
    path = Path(weights_path(r, models_root))
    if not path.exists():
        problems.append("model isn't downloaded")
    elif (path / ".dgxkit-incomplete").exists():
        problems.append("model download hasn't finished")
    d = draft_path(r, models_root)
    if d and not Path(d).exists():
        problems.append("draft isn't downloaded")
    elif d and (Path(d) / ".dgxkit-incomplete").exists():
        problems.append("draft download hasn't finished")
    if r.engine == "llamacpp" and r.gguf_file and path.exists() and not gguf_path(r, models_root).is_file():
        problems.append(f"GGUF file not found: {gguf_path(r, models_root)}")
    if not p.fits:
        problems.append(p.reason or "doesn't fit in free memory")
    return StartCheck(not problems, problems)


def started_at(container) -> float | None:
    """When the container last started, in epoch seconds (None if it never has). Docker gives nanoseconds, Python reads six digits."""
    iso = (((getattr(container, "attrs", None) or {}).get("State") or {}).get("StartedAt")) or ""
    try:
        t = datetime.fromisoformat(re.sub(r"(\.\d{6})\d*Z$", r"\1+00:00", iso).replace("Z", "+00:00"))
    except ValueError:
        return None
    return t.timestamp() if t.year > 1 else None


class DockerRunner:
    """Starts, stops and inspects DGX-kit's own model containers."""

    def __init__(self, client=None):
        self._client = client

    @property
    def docker(self):
        # Connect on first use, so the dashboard still comes up while Docker is down.
        if self._client is None:
            import docker
            self._client = docker.from_env()
        return self._client

    def available(self) -> bool:
        try:
            self.docker.ping()
            return True
        except Exception:
            self._client = None
            return False

    def _ours(self, name: str | None = None):
        filt = {"label": f"{LABEL}={name}" if name else LABEL}
        return self.docker.containers.list(all=True, filters=filt)

    def ports_in_use(self) -> set[int]:
        return {int(c.labels.get("dgxkit.port", 0)) for c in self._ours()
                if c.status in ("running", "paused", "restarting", "created")}

    def status(self, *, strict: bool = False) -> dict[str, dict]:
        try:
            # A container the slot scheduler froze is paused to Docker but serving to us: it resumes within a slot.
            return {c.labels[LABEL]: {"state": "running" if c.status == "paused" else c.status, "port": int(c.labels.get("dgxkit.port", 0)), "id": c.id,
                                      "exit_code": ((getattr(c, "attrs", None) or {}).get("State") or {}).get("ExitCode"),
                                      "engine": c.labels.get("dgxkit.engine"),
                                      "started": started_at(c),
                                      "meta": json.loads(c.labels.get("dgxkit.meta", "{}"))}
                    for c in self._ours()}
        except Exception:  # Docker down: show nothing running rather than failing the page
            self._client = None
            if strict:
                raise
            return {}

    def worker_status(self) -> list[dict]:
        """Local TP participation, separate from serving endpoints and lifecycle control."""
        try:
            return [
                {
                    "recipe_id": c.labels["dgxkit.worker"],
                    "state": c.status,
                    "id": c.id,
                    "role": "worker",
                }
                for c in self.docker.containers.list(
                    all=True, filters={"label": "dgxkit.worker"}
                )
                if c.status == "running" and c.labels.get("dgxkit.worker")
            ]
        except Exception:
            self._client = None
            return []

    def remote(self, host: str):
        """Docker on another Spark, over SSH (the key login is set up by the user)."""
        import docker
        cluster.ensure_ssh()
        try:
            return docker.DockerClient(base_url=f"ssh://{host}", use_ssh_client=True)
        except docker.errors.DockerException as e:  # otherwise the API reports any Docker error as "Docker isn't reachable"
            raise ValueError(f"can't reach Docker on {host}: {e}") from e

    def _run(self, client, name: str, r: Recipe, cmd: list[str], labels: dict, models_root: str, node_ip: str | None = None,
             core_path: str | None = None):
        from docker.types import DeviceRequest, Ulimit
        # Images ship their own entrypoints (vllm-openai runs `vllm serve`, llama.cpp runs the
        # server); the command's first word replaces it so every engine starts the same way.
        return client.containers.run(
            r.image, cmd[1:], entrypoint=[cmd[0]], name=name, detach=True, labels=labels,
            network_mode="host", ipc_mode="host", ulimits=[Ulimit(name="memlock", soft=-1, hard=-1)],
            device_requests=[DeviceRequest(count=-1, capabilities=[["gpu"]])],
            **docker_options(r, models_root, node_ip, core_path),
        )

    def start(self, r: Recipe, cmd: list[str], port: int, models_root: str, meta: dict | None = None):
        import logging

        active = {"running", "paused", "restarting", "created"}
        heads = self._ours(r.name)
        if any(c.status in active for c in heads):
            raise ValueError(f"{r.name} is already active; stop it first")
        shared = shared_runtime.uses_shared_runtime(r.image)
        targets = []
        for rank, w in enumerate(cluster.workers(r), 1):
            host = w["host"]
            client = self.remote(host)
            node_ip = cluster.worker_ip(w)
            if not node_ip:
                raise ValueError(f"worker {host} has no fabric IP")
            worker_name = f"dgxkit-{r.name}-w{rank}"
            previous = client.containers.list(all=True, filters={"name": f"^/{worker_name}$", "label": f"dgxkit.worker={r.name}"})
            if any(c.status in active for c in previous):
                raise ValueError(f"{host}: {worker_name} is still active; stop it first")
            targets.append((rank, client, node_ip, worker_name, previous))
        if shared:
            shared_runtime.prepare_cache(r.engine)
            for worker in cluster.workers(r):
                shared_runtime.prepare_cache(r.engine, worker["host"])
        started = []
        try:  # workers first, so a node that can't start stops the whole thing before the head waits for it
            for rank, client, node_ip, worker_name, previous in targets:
                for old in previous:
                    old.remove()
                if r.engine == "velogb10":
                    from docker.types import DeviceRequest, Ulimit
                    node_port = int((r.cluster or {}).get("node_port") or 29500)
                    node_cmd = ["/opt/velogb10/gb10_inference", "--node", "--host", str(node_ip), "--port", str(node_port)]
                    rdma_dev = (r.cluster or {}).get("rdma_dev")
                    if rdma_dev:
                        node_cmd += ["--rdma-dev", str(rdma_dev)]
                    node_cmd += extra_tokens(r.extra_args)  # scheduling flags must match the head on every rank
                    cache = shared_runtime.cache_options(r.engine) if shared else {
                        "volumes": {"/home/q/.cache/gb10_tp": {"bind": "/root/.cache/gb10_tp", "mode": "rw"}},
                    }
                    if shared:
                        cache["working_dir"] = "/opt/velogb10"
                    node = client.containers.run(
                        r.image, node_cmd[1:], entrypoint=[node_cmd[0]], name=worker_name, detach=True,
                        labels={"dgxkit.worker": r.name, "dgxkit.engine": "velogb10-node"},
                        network_mode="host", ipc_mode="host", ulimits=[Ulimit(name="memlock", soft=-1, hard=-1)],
                        device_requests=[DeviceRequest(count=-1, capabilities=[["gpu"]])],
                        **cache,
                        devices=RDMA_DEVICES,
                    )
                    started.append(node)
                else:
                    peer_path = w.get("core_path") if r.engine == "flare" else None
                    started.append(self._run(client, worker_name, r, cluster.worker_command(cmd, rank, core_path=peer_path),
                                             {"dgxkit.worker": r.name}, models_root, node_ip, core_path=peer_path))
            for old in heads:
                old.remove()
            # meta (planned context and KV pool) lets a restarted dashboard pick running models back up.
            return self._run(self.docker, f"dgxkit-{r.name}", r, cmd,
                             {LABEL: r.name, "dgxkit.port": str(port), "dgxkit.engine": r.engine, "dgxkit.meta": json.dumps(meta or {})},
                             models_root)
        except Exception:
            for c in started:
                try:
                    c.remove(force=True)
                except Exception:
                    logging.getLogger(__name__).exception("Failed to remove a worker after %s did not start", r.name)
            raise

    def stop_workers(self, r: Recipe, timeout: int = 30):
        """Stop the worker containers on the other nodes; one that can't be reached doesn't hide the rest."""
        failed = []
        for rank, w in enumerate(cluster.workers(r), 1):
            try:
                for c in self.remote(w["host"]).containers.list(all=True, filters={"name": f"^/dgxkit-{r.name}-w{rank}$", "label": f"dgxkit.worker={r.name}"}):
                    if c.status == "paused":
                        c.unpause()
                    if c.status in ("running", "paused", "restarting"):
                        c.stop(timeout=timeout)
                    else:
                        c.remove()
            except Exception as e:
                failed.append(f"{w['host']}: {e}")
        if failed:
            raise RuntimeError("; ".join(failed))

    def stop(self, name: str, timeout: int = 30):
        for c in self._ours(name):
            if c.status == "paused":
                c.unpause()
            if c.status in ("running", "paused", "restarting"):
                c.stop(timeout=timeout)
            else:  # crashed, crash-looping or never started: clear it so nothing is left holding the name
                c.remove(force=True)

    def logs(self, name: str, tail: int = 200) -> str:
        cs = self._ours(name)
        return cs[0].logs(tail=tail).decode(errors="replace") if cs else ""

    def worker_logs(self, r: Recipe, tail: int) -> dict[str, str]:
        logs = {}
        for rank, w in enumerate(cluster.workers(r), 1):
            host = w["host"]
            label = f"rank {rank} on {host}"
            try:
                cs = self.remote(host).containers.list(all=True, filters={
                    "name": f"^/dgxkit-{r.name}-w{rank}$", "label": f"dgxkit.worker={r.name}",
                })
                logs[label] = cs[0].logs(tail=tail).decode(errors="replace") if cs else "worker container not found"
            except Exception as e:
                logs[label] = f"could not retrieve worker log: {e}"
        return logs
