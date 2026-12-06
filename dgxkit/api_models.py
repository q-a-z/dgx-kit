"""HTTP routes for models, recipes and downloads."""
from __future__ import annotations

import asyncio
import json
import re
import os
import shlex
import shutil
import time
from dataclasses import asdict, fields, replace
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .collectors.system import parse_meminfo
from . import cluster, quickcheck
from .benchmarks import TESTS as _ALL
from .options import apply_text, to_text
from .paths import expand_home
from .control import DockerRunner, check_start, engine_command, gguf_path, model_dir, pick_port, weights_path, draft_path, extra_tokens
from .engines import adapter_for
from .recipes import Recipe, inspect_repo
from .store import NAME
from .sizing import plan, Plan
from .discover import container_models, discover
from .library import recipe_from_folder, scan
from .templates import Templates, apply

router = APIRouter(prefix="/api")


class InspectRequest(BaseModel):
    repo: str
    draft_repo: str | None = None


def svc(request: Request):
    return request.app.state.services


def available_bytes(s) -> int:
    return parse_meminfo((Path(s.root) / "proc/meminfo").read_text())["MemAvailable"]


def total_bytes(s) -> int | None:
    try:
        return parse_meminfo((Path(s.root) / "proc/meminfo").read_text())["MemTotal"]
    except (OSError, KeyError):
        return None


def ensure_config(s, r: Recipe) -> None:
    """Use local checkpoint metadata, or the GGUF header for a GGUF file."""
    from .model_metadata import hydrate_recipe
    hydrate_recipe(r, s.models_root)
    if r.config or not r.gguf_file:
        return
    from .gguf import read_config
    f = gguf_path(r, s.models_root)
    if not f.is_file():
        raise ValueError(f"GGUF file not found: {f}. Put the file's name in the model's settings, relative to its folder ({weights_path(r, s.models_root)}).")
    r.config = read_config(f)


DEFAULT_CONTEXT = 32768  # what a model gets when nobody asked for a context: enough for most work, and not all of the memory


def plan_for(s, r: Recipe, extra_free: int = 0):
    if r.engine == "velogb10":
        ensure_config(s, r)
        from .sizing import text_config
        model_max = text_config(r.config).get("max_position_embeddings")
        context = r.max_context or model_max or DEFAULT_CONTEXT
        lanes = max(1, int(r.min_concurrency))
        # VeloGB10's EXL3 sparse-attention KV and n-gram allocations are not represented
        # by DGX-kit's generic dense-KV estimator. Keep the requested native context and
        # lane count; the engine reports the effective lanes when it boots.
        return Plan(context, 0, 0, float(lanes), True,
                    "VeloGB10 sizes sparse KV and lanes at startup", total_bytes=r.weights_bytes)
    if r.engine == "flare":
        package = Path(weights_path(r, s.models_root))
        size = r.weights_bytes or (package.stat().st_size if package.is_file() else 0)
        ok = package.exists()
        return Plan(r.max_context or DEFAULT_CONTEXT, 0, r.kv_cache_bytes or 0,
                    r.min_concurrency, ok, "Flare model path is missing" if not ok else "",
                    total_bytes=size)
    ensure_config(s, r)
    if r.engine == "llamacpp" and r.gguf_file:  # a split GGUF takes the memory of all its pieces, whatever the recipe was saved with
        from .gguf import total_size
        try:
            r.weights_bytes = max(r.weights_bytes, total_size(gguf_path(r, s.models_root)))
        except OSError:
            pass
    max_context = r.max_context
    if not max_context and not r.fill_memory:
        from .sizing import text_config
        model_max = text_config(r.config).get("max_position_embeddings")
        max_context = min(DEFAULT_CONTEXT, model_max) if model_max else DEFAULT_CONTEXT  # a small-context model isn't asked for more than it has
    from .model_metadata import local_config
    draft = draft_path(r, s.models_root)
    draft_config = local_config(draft) if draft else None
    if draft and not draft_config:
        return Plan(max_context or DEFAULT_CONTEXT, 0, 0, 0., False,
                    "draft cache metadata is missing; inspect the local draft config before launch")
    flags = extra_tokens(r.extra_args)
    def option(name, default):
        for i, flag in enumerate(flags):
            if flag == name:
                return flags[i + 1]
            if flag.startswith(name + "="):
                return flag.split("=", 1)[1]
        return default
    state_pool = option("--max-mamba-cache-size", None)
    draft_dtype = option("--speculative-draft-kv-cache-dtype", "bf16")
    # Tensor parallelism splits the weights, so each node holds its share of them.
    p = plan(r.config, (r.weights_bytes + r.draft_weights_bytes) // cluster.size(r), available_bytes(s) + max(0, extra_free),
                kv_dtype=r.kv_cache_dtype, max_context=max_context, min_context=r.min_context,
                min_concurrency=r.min_concurrency, kv_cache_bytes=r.kv_cache_bytes, total_bytes=total_bytes(s),
                cap_pool=not r.fill_memory, tensor_parallel_size=cluster.size(r),
                reserve_bytes=r.memory_reserve_bytes if r.memory_reserve_bytes is not None else 8 * 2**30,
                engine=r.engine, draft_config=draft_config, draft_method=r.draft_method,
                num_speculative_tokens=r.num_speculative_tokens, draft_kv_dtype=draft_dtype,
                draft_tensor_parallel_size=int((r.speculative_extra or {}).get("draft_tensor_parallel_size") or 1),
                state_pool_size=int(state_pool) if state_pool is not None else None,
                conv_dtype=option("--mamba-cache-dtype", None),
                ssm_dtype=option("--mamba-ssm-cache-dtype", None))
    if p.fits and ((r.max_context and p.context_tokens != r.max_context) or p.concurrency < r.min_concurrency):
        p.fits = False
        p.reason = "not enough memory for the requested context and concurrency"
    return p


def plan_memory_required(r: Recipe, p) -> int:
    if r.engine in ("flare", "velogb10"):
        return 0  # distributed package residency is not described by the vLLM plan
    reserve = r.memory_reserve_bytes if r.memory_reserve_bytes is not None else 8 * 2**30
    return p.total_bytes + reserve if p.fits else 0


def stop_model(s, name: str) -> list[str]:
    """Stop a model's container, and its workers on the other nodes when it is a cluster."""
    failures = []
    try:
        s.runner.stop(name)
    except Exception as e:
        failures.append(f"head: {e}")
    try:
        r = s.store.get(name)
    except (FileNotFoundError, ValueError):
        return failures
    if cluster.is_cluster(r):
        try:
            s.runner.stop_workers(r)
        except Exception as e:
            failures.append(f"workers: {e}")
    return failures


def _exists(s, name: str) -> bool:
    try:
        return s.store.exists(name)
    except ValueError:
        return False


def make_adapter(s, engine: str, port: int):
    adapter = adapter_for(engine, f"http://127.0.0.1:{port}")
    if getattr(s, "settings", None):
        adapter.slo = s.settings.slo
    return adapter


def watch(s, name: str, engine: str, port: int, meta: dict) -> None:
    """Feed a running model's live stats into the sampler."""
    adapter = make_adapter(s, engine, port)
    if engine == "velogb10":
        from .engines.velo_live import VeloLiveCounter
        adapter.live_decode_reader = VeloLiveCounter(s.runner, name, port)
    adapter.static = dict(meta)
    s.sampler.add_engine(name, adapter, check_health=True)


async def quick_after_up(s, name: str) -> None:
    """A model DGX-kit just started has answered for the first time: take the ten-second speed check."""
    if os.environ.get("DGXKIT_START_CHECKS", "1") == "0":
        s.quick_pending.discard(name)
        return
    if name not in s.quick_pending:  # not a start we made: a model that was already serving people
        return
    s.quick_pending.discard(name)
    live = s.sampler.latest["models"]
    if any((m.get("running") or 0) + (m.get("waiting") or 0) > 0 for m in live.values()):
        result = {"ts": time.time(), "skipped": "other models were busy, so the numbers would be wrong"}
    else:
        c = (await asyncio.to_thread(s.runner.status)).get(name)
        if not c:
            return
        try:
            result = await asyncio.to_thread(quickcheck.run, c["port"], name)
        except Exception as e:
            result = {"ts": time.time(), "error": f"{type(e).__name__}: {str(e)[:120]}"}
    quickcheck.save(s.state_dir, name, result)
    s.log("start check", f"{name}: " + (f"decode {result['decode_mean_tps']} t/s, prefill {result['prefill_mean_tps']} t/s"
                                        if "decode_mean_tps" in result else result.get("skipped") or result.get("error", "")))


async def reattach(s) -> list[str]:
    """After a dashboard restart, pick up the models that kept running."""
    names = []
    for name, c in (await asyncio.to_thread(s.runner.status)).items():
        if c["state"] == "running" and c.get("engine"):
            watch(s, name, c["engine"], c["port"], c.get("meta") or {"port": c["port"]})
            names.append(name)
    return names


def published(s, running: dict) -> dict[str, int]:
    """Ready models that are marked to publish, by name, with their engine port."""
    out = {}
    for name, c in running.items():
        live = s.sampler.latest["models"].get(name) or {}
        # Admit a container after its first successful health check. A missed sample
        # must not restart LiteLLM and interrupt requests to every other model.
        if c["state"] != "running" or live.get("port") != c["port"] or not (live.get("up") or live.get("was_up")):
            continue
        try:
            from .api_catalog import organization
            preserved = organization(s).publication(c.get('id', ''))
            publish = s.store.get(name).publish if preserved is None else preserved
            if publish:
                out[name] = c["port"]
        except (FileNotFoundError, ValueError):
            continue  # a container whose settings were removed
    return out


def lan_ip() -> str:
    """This box's address as other containers see it (no packet is sent)."""
    import socket
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sk:
            sk.connect(("10.255.255.255", 1))
            return sk.getsockname()[0]
    except OSError:
        return "127.0.0.1"


async def sync_gateway(s, *, reconcile: bool = False) -> None:
    """Serialize gateway changes and periodically reconcile ready or exited engines."""
    if os.environ.get("DGXKIT_READONLY") == "1":
        return
    async with s.gateway_lock:
        try:
            options = {"strict": True} if isinstance(s.runner, DockerRunner) else {}
            status = await asyncio.to_thread(s.runner.status, **options)
        except Exception as e:
            s.log("gateway", f"keeping current routes: could not inspect model containers ({type(e).__name__})")
            return
        pub = published(s, status)
        qp = queue_port(s)
        if qp is not None:
            pub = dict.fromkeys(pub, qp)
        if reconcile and s.gateway_applied == pub and not s.gateway.problem:
            return
        await _sync_gateway(s, pub)
        s.gateway_applied = pub if not s.gateway.problem else None


async def watch_gateway(s) -> None:
    while True:
        await asyncio.sleep(5)
        try:
            await sync_gateway(s, reconcile=True)
        except Exception as e:
            s.log("gateway", f"reconcile failed: {str(e)[:200]}")


async def _sync_gateway(s, pub: dict[str, int]) -> None:
    st = getattr(s, "settings", None)
    url = st.gateway_url if st else None
    # The engine host is the node whose ports serve the models, whichever gateway records them:
    # a gateway on another node must be told this node's address, never its own.
    host = lan_ip()
    if not url:
        # Someone else's LiteLLM already runs here: publish into it, never start a second one beside it.
        try:
            found = await asyncio.to_thread(s.gateway.status)
        except Exception:
            found = {}
        if found.get("external"):
            if not gateway_key(s):
                s.gateway.problem = s.gateway.remote_problem = "LiteLLM is already running here; add its key in Settings to publish models to it"
                return
            url = f"http://127.0.0.1:{found.get('port') or 4000}/v1"
    if url:
        from .gateway import sync_remote
        s.gateway.problem = s.gateway.remote_problem = await asyncio.to_thread(sync_remote, url, gateway_key(s), pub, host)
        if not s.gateway.problem:
            s.gateway.published = dict(pub)
        return
    await asyncio.to_thread(s.gateway.sync, pub)
    if s.gateway.problem and "isn't pulled" in s.gateway.problem and (
            s.gateway_pull is None or s.gateway_pull.done()):
        s.gateway_pull = asyncio.create_task(_pull_gateway_image(s))


async def _pull_gateway_image(s) -> None:
    """LiteLLM and its Postgres are part of the install: fetch what's missing once, then start them."""
    from .gateway import DB_IMAGE
    if "Postgres" in (s.gateway.problem or ""):
        s.gateway.problem = f"pulling the Postgres image {DB_IMAGE}…"
        s.log("pull", DB_IMAGE)
        repo, _, tag = DB_IMAGE.rpartition(":")
        try:
            await asyncio.to_thread(s.gateway.docker.images.pull, repo, tag=tag or "latest")
        except Exception as e:
            s.gateway.problem = f"couldn't pull {DB_IMAGE}: {str(e)[:160]}"
            return
        await sync_gateway(s)
        return
    try:
        job = s.images.start_pull("litellm")
    except ValueError:  # already pulling
        return
    s.gateway.problem = f"pulling the LiteLLM image {job.image}…"
    s.log("pull", job.image)
    while s.images.busy("litellm"):
        await asyncio.sleep(2)
    if job.state == "failed":
        s.gateway.problem = f"couldn't pull {job.image}: {job.error}"
        return
    await sync_gateway(s)


def recipe_from(body: dict) -> Recipe:
    known = {f.name for f in fields(Recipe)}
    try:
        return Recipe(**{k: v for k, v in body.items() if k in known})
    except TypeError as e:
        raise HTTPException(422, str(e))


@router.post("/recipes/inspect")
async def inspect(req: InspectRequest, request: Request):
    s = svc(request)
    try:
        r = inspect_repo(req.repo, req.draft_repo, token=hf_token(s))
    except Exception as e:
        raise HTTPException(400, f"couldn't read {req.repo}: {e}")
    return {"recipe": r.to_dict(), "plan": asdict(plan_for(s, r)) if r.config else None}


@router.get("/models")
async def list_models(request: Request):
    s = svc(request)
    running = await asyncio.to_thread(s.runner.status)
    live = s.sampler.latest["models"]
    for name in list(s.sampler.engines):
        c = running.get(name)
        if c is not None and c["state"] not in ("running", "restarting", "created"):  # it crashed: stop scraping it
            s.sampler.remove_engine(name)
    for name, c in running.items():  # running but not watched (dropped while it was being created): pick it up again
        if c["state"] == "running" and c.get("engine") and name not in s.sampler.engines and name not in s.external:
            watch(s, name, c["engine"], c["port"], c.get("meta") or {"port": c["port"]})
    out = []
    by_user = stopped_by_user(s)
    for r in s.store.list():
        d = r.to_dict()
        d.pop("config", None)
        d["options"] = to_text(r) if r.engine == "vllm" else None
        d["quick"] = quickcheck.load(s.state_dir, r.name)
        d["container"] = running.get(r.name)
        c = d["container"]
        if c and c["state"] == "exited" and (by_user.get(r.name) == c.get("id")
                                              or await asyncio.to_thread(shut_down_cleanly, s, r.name, c.get("id"))):
            d["container"] = {**c, "stopped_cleanly": True}
        d["live"] = live.get(r.name)
        d["stop_problems"] = s.stop_failures.get(r.name, [])
        d["starting"] = r.name in s.starting and not s.starting[r.name].is_set()
        img = s.preparing.get(r.name)  # waiting for its image to be pulled or built, then it starts by itself
        d["preparing"] = {"image": img, **(s.images.image_status(img)["job"] or {})} if img else None
        d["downloaded"] = Path(weights_path(r, s.models_root)).exists()
        out.append(d)
    return out


@router.post("/models", status_code=201)
async def create_model(body: dict, request: Request):
    s = svc(request)
    r = recipe_from(body)
    try:
        exists = s.store.exists(r.name)
    except ValueError as e:
        raise HTTPException(422, str(e))
    if exists:
        raise HTTPException(409, "a model with that name exists")
    s.store.save(r)
    s.log("create", r.name)
    return r.to_dict()


@router.put("/models/{name}")
async def edit_model(name: str, body: dict, request: Request):
    s = svc(request)
    if not _exists(s, name):
        raise HTTPException(404)
    # The page never receives the model's config, so what it sends back mustn't erase it.
    from .api_catalog import preserve_publication
    preserve_publication(s, name)
    r = recipe_from({**s.store.raw(name), **body, "name": name})
    if body.get("options") is not None and r.engine == "vllm":
        try:
            r = apply_text(r, body["options"])
        except ValueError as e:
            raise HTTPException(422, f"couldn't read the options: {e}")
    s.store.save(r)
    s.log("edit", name)
    await sync_gateway(s)  # publish may have changed
    return {"saved": True, "applies_on_next_start": name in s.runner.status()}


class RenameBody(BaseModel):
    name: str


@router.post("/models/{name}/rename")
async def rename_model(name: str, body: RenameBody, request: Request):
    """Give a stopped model a new name: its settings, saved versions, benchmark history and speed check go with it.
    The name is also what clients ask for through the gateway, so they have to switch to the new one."""
    s = svc(request)
    new = body.name.strip()
    if not _exists(s, name):
        raise HTTPException(404)
    if new == name:
        raise HTTPException(422, "that is already its name")
    if not NAME.match(new):
        raise HTTPException(422, "model names use lowercase letters, digits, dot, dash and underscore")
    from .api_services import SERVICES
    if _exists(s, new) or new in SERVICES or new in s.external:
        raise HTTPException(409, "a model with that name exists")
    c = (await asyncio.to_thread(s.runner.status)).get(name)
    if (c and c["state"] in ("running", "restarting", "created")) or name in s.sampler.engines:
        raise HTTPException(409, "stop it first: a running model keeps the name it started with")
    if name in s.starting or name in s.stopping or name in s.stop_failures:
        raise HTTPException(409, "finish starting or stopping this model before renaming it")
    if any(r["model"] == name and r["state"] == "running" for r in await asyncio.to_thread(s.bench.list)):
        raise HTTPException(409, "a benchmark of it is still running")
    if c:  # a stopped container that still carries the old name: clear it
        await asyncio.to_thread(s.runner.stop, name)
    s.store.rename(name, new)
    from .api_catalog import organization
    organization(s).rename_item("recipes", name, new)
    quick = Path(s.state_dir) / "quick"
    if (quick / f"{name}.json").exists():
        (quick / f"{name}.json").replace(quick / f"{new}.json")
    for f in s.bench.dir.glob("*.meta") if s.bench.dir.exists() else []:
        try:
            meta = json.loads(f.read_text())
            if meta.get("model") == name:
                f.write_text(json.dumps({**meta, "model": new}))
        except (OSError, ValueError):
            pass
    stopped = stopped_by_user(s)
    if name in stopped:
        stopped.pop(name)
        _stopped_file(s).write_text(json.dumps(stopped))
    s.log("rename", f"{name} -> {new}")
    await sync_gateway(s)
    return {"name": new}


@router.get("/models/{name}/versions")
async def versions(name: str, request: Request):
    return svc(request).store.versions(name)


@router.post("/models/{name}/restore/{version}")
async def restore(name: str, version: str, request: Request):
    s = svc(request)
    from .api_catalog import preserve_publication
    preserve_publication(s, name)
    try:
        r = s.store.restore(name, version)
    except ValueError as e:
        raise HTTPException(404, str(e))
    s.log("restore", f"{name} {version}")
    return r.to_dict()


@router.get("/models/{name}/plan")
async def preview_plan(name: str, request: Request):
    s = svc(request)
    return asdict(plan_for(s, s.store.get(name)))


PREVIEW_KEYS = {"max_context", "min_context", "min_concurrency", "kv_cache_dtype", "kv_cache_bytes", "fill_memory"}


@router.post("/models/{name}/plan")
async def preview_edit(name: str, body: dict, request: Request, own_bytes: int = 0):
    """Plan for unsaved edits. own_bytes is memory the model holds now and would give back on restart."""
    s = svc(request)
    if not _exists(s, name):
        raise HTTPException(404)
    r = s.store.get(name)
    for k in PREVIEW_KEYS & body.keys():
        setattr(r, k, body[k])
    return asdict(plan_for(s, r, own_bytes))


def image_to_use(s, r: Recipe) -> str:
    """The image a start runs on. A local build nobody has built here (dgx-kit/llamacpp:gb10) is not worth waiting on:
    the engine's own image does the job, so use that instead."""
    image = r.image or s.images.image_for(r.engine)
    if not s.images.is_ready(image) and s.images.build_for(image):
        fallback = s.images.image_for(r.engine)
        if fallback != image and not s.images.build_for(fallback):
            return fallback
    return image


async def _start_model(s, name: str, cancelled: asyncio.Event) -> dict:
    r = s.store.get(name)
    r.image = image_to_use(s, r)
    from .api_catalog import require_compatible
    require_compatible(s, r)
    recipe_snapshot = s.store.raw(name)
    p = plan_for(s, r)
    check = check_start(r, p, s.models_root, s.images.is_ready(r.image))
    if not check.ok:
        raise HTTPException(409, {"problems": check.problems})
    if cluster.is_cluster(r) and r.engine == "velogb10":
        from .cluster import reachable, run as cluster_run, worker_ip
        problems = []
        for rank, worker in enumerate(cluster.workers(r), 1):
            host, ip = worker.get("host"), worker_ip(worker)
            if not host or not ip:
                problems.append(f"Velo peer {rank} needs an SSH host and fabric IP")
                continue
            if not await asyncio.to_thread(reachable, ip, 22):
                problems.append(f"Velo peer {rank} is unreachable on fabric address {ip}")
            image = shlex.quote(r.image)
            rc, out = await asyncio.to_thread(cluster_run, host, f"docker image inspect {image} >/dev/null && mkdir -p /home/q/.cache/gb10_tp")
            if rc:
                problems.append(f"Velo peer {rank} preflight failed: {out or 'image or SSH check failed'}")
        if problems:
            raise HTTPException(409, {"problems": problems})
    elif cluster.is_cluster(r):  # a half-started cluster hangs, so every node is checked first
        bad = cluster.problems(await asyncio.to_thread(cluster.check, r, s.models_root,
                                                       required_bytes=plan_memory_required(r, p)))
        if bad:
            raise HTTPException(409, {"problems": bad})
    async with s.launch_lock:
        if cancelled.is_set():
            raise HTTPException(409, {"problems": ["start cancelled by Stop"]})
        current = (await asyncio.to_thread(s.runner.status)).get(name) or {}
        if current.get("state") in ("running", "restarting", "created"):
            raise HTTPException(409, {"problems": ["model is already active; stop it first"]})
        port = pick_port(await asyncio.to_thread(s.runner.ports_in_use))
        cmd = engine_command(r, p, port, s.models_root)
        meta = {"context_tokens": p.context_tokens, "kv_pool_tokens": p.kv_pool_tokens,
                "max_concurrency": p.concurrency, "port": port}
        if cancelled.is_set():
            raise HTTPException(409, {"problems": ["start cancelled by Stop"]})
        if s.store.raw(name) != recipe_snapshot:
            raise HTTPException(409, "Recipe changed during startup. Refresh the selection.")
        await asyncio.to_thread(s.runner.start, r, cmd, port, s.models_root, meta)
        watch(s, name, r.engine, port, meta)
        if os.environ.get("DGXKIT_START_CHECKS", "1") != "0":
            s.quick_pending.add(name)
        s.log("start", f"{name} on port {port}")
    await sync_gateway(s)
    return {"port": port, "plan": asdict(p), "command": cmd}


async def _start_when_image_is_ready(s, name: str, image: str, cancelled: asyncio.Event) -> None:
    """Follow the pull (or build) of a missing image, then start the model; a stop in the meantime cancels the start."""
    try:
        for _ in range(3600):  # two hours
            if cancelled.is_set():
                return  # cancelled
            job = (await asyncio.to_thread(s.images.image_status, image))["job"]
            if job and job["state"] == "running":
                await asyncio.sleep(2)
                continue
            if job and job["state"] == "failed":
                s.log("start", f"{name}: the image {image} couldn't be fetched: {job['error']}"[:300])
                return
            break
        else:
            s.log("start", f"{name}: timed out waiting for {image}")
            return
        if not cancelled.is_set():
            await _start_model(s, name, cancelled)
    except HTTPException as e:
        s.log("start", f"{name}: {e.detail}"[:300])
    except Exception as e:
        s.log("start", f"{name}: {e}"[:300])
    finally:
        s.preparing.pop(name, None)
        s.starting.pop(name, None)


@router.get("/models/{name}/cluster")
async def cluster_check(name: str, request: Request):
    """The cluster's requirements, checked now: SSH, the fiber link, RDMA, Docker, image and weights on every node."""
    s = svc(request)
    if not _exists(s, name):
        raise HTTPException(404)
    r = s.store.get(name)
    if not cluster.is_cluster(r):
        raise HTTPException(422, "this model has no cluster settings")
    r.image = image_to_use(s, r)
    p = plan_for(s, r)
    checks = await asyncio.to_thread(cluster.check, r, s.models_root,
                                     required_bytes=plan_memory_required(r, p))
    if not p.fits:
        checks.append(cluster.Check("head: model fits", False, p.reason))
    return cluster.report(checks)


@router.post("/models/{name}/start")
async def start(name: str, request: Request):
    """Start a model. When its image isn't on the box, fetch it first (a pull, or a build for a local image with no other
    option) and start the model by itself when that is done: answers 202 with the job to follow."""
    s = svc(request)
    if not _exists(s, name):
        raise HTTPException(404)
    if name in s.stopping or name in s.stop_failures:
        raise HTTPException(409, {"problems": ["finish stopping this model before starting it"]})
    if name in s.preparing:
        image = s.preparing[name]
        job = (await asyncio.to_thread(s.images.image_status, image))["job"]
        return JSONResponse(status_code=202, content={"preparing": {"image": image, **(job or {})}})
    if name in s.starting:
        raise HTTPException(409, {"problems": ["model is already starting"]})
    r = s.store.get(name)
    image = image_to_use(s, r)
    from .api_catalog import require_compatible, fingerprint
    from .catalog import model_id
    require_compatible(s, replace(r, image=image))
    selection = getattr(request.state, "catalog_selection", None)
    if selection and selection != (model_id(r, s.models_root), fingerprint(s.store.raw(name))):
        raise HTTPException(409, "Recipe changed. Refresh the selection.")
    cancelled = s.starting[name] = asyncio.Event()
    background = False
    try:
        if s.images.is_ready(image):
            return await _start_model(s, name, cancelled)
        plan_for(s, r)  # a model that can't be sized is refused before anything is downloaded
        status = await asyncio.to_thread(s.images.image_status, image)
        if cancelled.is_set():
            raise HTTPException(409, {"problems": ["start cancelled by Stop"]})
        if not (status["job"] and status["job"]["state"] == "running"):
            build = s.images.build_for(image)
            job = s.images.start_build(build) if build else s.images.start_pull_image(image)
            s.log("pull" if not build else "build", f"{image} for {name}")
        s.preparing[name] = image
        asyncio.create_task(_start_when_image_is_ready(s, name, image, cancelled))
        background = True
        return JSONResponse(status_code=202, content={"preparing": {"image": image, **(status["job"] or {})}})
    finally:
        if not background:
            s.starting.pop(name, None)


TEST_ORDER = _ALL.split(",")
BENCH_TESTS = {"decode", "complex", "hardcore", "conc", "prefill", "stall", "needle", "tools", "sanity"}


@router.post("/stats/reset")
async def reset_stats(request: Request, model: str | None = None):
    """Start the token and request totals (and per-request averages) of one model, or every running one, from zero.
    The model's own counters keep going; a restart of it or of this dashboard goes back to counting from its start."""
    s = svc(request)
    names = [model] if model else list(s.sampler.engines)
    if model and model not in s.sampler.engines:
        raise HTTPException(404, "that model isn't running")
    for n in names:
        reset = getattr(s.sampler.engines[n], "reset_stats", None)
        if reset:
            reset()
    s.log("reset stats", model or "all running models")
    return {"reset": names}


@router.get("/bench")
async def list_bench(request: Request, model: str | None = None):
    return await asyncio.to_thread(svc(request).bench.list, model)


@router.post("/models/{name}/bench", status_code=202)
async def run_bench(name: str, request: Request, body: dict | None = None):
    """Run tools/bench.py against a model that is up. Other busy models would spoil the numbers, so the script itself refuses then."""
    s = svc(request)
    if not _exists(s, name):
        raise HTTPException(404)
    c = (await asyncio.to_thread(s.runner.status)).get(name)
    live = s.sampler.latest["models"].get(name) or {}
    if not c or c["state"] != "running" or not live.get("up"):
        raise HTTPException(409, "the model has to be up and answering first")
    body = body or {}
    tests = [t for t in (body.get("tests") or sorted(BENCH_TESTS)) if t in BENCH_TESTS]
    if not tests:
        raise HTTPException(422, "no known tests picked")
    seqs = next((int(m.group(1)) for a in s.store.get(name).extra_args if (m := re.fullmatch(r"--max-num-seqs\s+(\d+)", a.strip()))), 2)
    try:
        run = s.bench.start(name, c["port"], ",".join(t for t in TEST_ORDER if t in tests), int(body.get("conc") or seqs),
                            context=await asyncio.to_thread(bench_context, s, name, c))
    except ValueError as e:
        raise HTTPException(409, str(e))
    s.log("bench", f"{name}: {run['tests']}")
    return run


def bench_context(s, name: str, c: dict) -> dict:
    """What the model runs on, saved with a benchmark run so a change in speed can be set against what changed."""
    from .app import app_version
    r = s.store.get(name)
    ctx = {"engine": r.engine, "image": r.image or s.images.image_for(r.engine), "quantization": r.quantization,
           "kv_cache_dtype": r.kv_cache_dtype, "max_context": (c.get("meta") or {}).get("context_tokens"),
           "draft_method": r.draft_method if (r.draft_repo or r.draft_path) else None,
           "speculative_tokens": r.num_speculative_tokens if (r.draft_repo or r.draft_path) else None, "dgxkit": app_version()}
    try:
        ctx["image_id"] = s.runner.docker.containers.get(c["id"]).image.id.split(":")[-1][:12]  # the build behind the tag
    except Exception:
        pass
    try:
        ctx["driver"] = (getattr(s.sampler.gpu, "versions", lambda: {})() or {}).get("driver")
    except Exception:
        pass
    return {k: v for k, v in ctx.items() if v is not None}


@router.get("/bench/history")
async def bench_history(model: str, request: Request):
    """Finished runs of a model over time, with the tracked numbers, what changed between runs and any regressions."""
    return await asyncio.to_thread(svc(request).bench.history, model)


@router.get("/bench/{run_id}")
async def get_bench(run_id: str, request: Request):
    run = await asyncio.to_thread(svc(request).bench.get, run_id)
    if run is None:
        raise HTTPException(404)
    return run


@router.post("/bench/{run_id}/stop")
async def stop_bench(run_id: str, request: Request):
    s = svc(request)
    if not await asyncio.to_thread(s.bench.stop, run_id):
        raise HTTPException(404, "not running")
    s.log("bench stop", run_id)
    return {"stopped": True}


_CLEAN: dict[str, bool] = {}


def shut_down_cleanly(s, name: str, container_id: str | None) -> bool:
    """Did the engine log "Application shutdown complete"? vLLM prints it when it is stopped properly, whoever
    stopped it. Remembered per container, since an exited container's log never changes."""
    if not container_id:
        return False
    if container_id not in _CLEAN:
        try:
            _CLEAN[container_id] = "Application shutdown complete" in s.runner.logs(name, tail=60)
        except Exception:
            return False
    return _CLEAN[container_id]


def _stopped_file(s) -> Path:
    return Path(s.state_dir) / "user-stopped.json"


def stopped_by_user(s) -> dict[str, str]:
    """{model: id of the container the dashboard stopped}. A stopped container is left behind and vLLM's exit
    code after a stop is 0 or 1, so the exit code can't say whether it crashed; knowing who stopped it can."""
    try:
        return json.loads(_stopped_file(s).read_text())
    except (OSError, ValueError):
        return {}


def remember_stop(s, name: str, container_id: str) -> None:
    d = stopped_by_user(s)
    d[name] = container_id
    _stopped_file(s).parent.mkdir(parents=True, exist_ok=True)
    _stopped_file(s).write_text(json.dumps(d))


class PublishBody(BaseModel):
    publish: bool


@router.post("/models/{name}/publish")
async def set_publish(name: str, body: PublishBody, request: Request):
    """List the model on the gateway while it runs, or stop listing it. It keeps running either way."""
    s = svc(request)
    if not _exists(s, name):
        raise HTTPException(404)
    r = s.store.get(name)
    from .api_catalog import organization
    current = s.runner.status().get(name, {})
    if current.get('id'):
        organization(s).publication(current['id'], clear=True)
    if r.publish != body.publish:
        r.publish = body.publish
        s.store.save(r)
        s.log("publish" if body.publish else "unpublish", name)
    await sync_gateway(s)  # LiteLLM gets the new list now; no restart of the model
    return {"publish": r.publish}


@router.post("/models/{name}/stop")
async def stop(name: str, request: Request):
    s = svc(request)
    live = s.sampler.latest["models"].get(name) or {}
    busy = (live.get("running") or 0) + (live.get("waiting") or 0)
    if busy and request.query_params.get("force") != "1":
        raise HTTPException(409, {"problems": [f"{int(busy)} requests running or waiting"], "force": "?force=1"})
    if name in s.stopping:
        raise HTTPException(409, {"problems": ["model is already stopping"]})
    s.stopping.add(name)
    if pending := s.starting.get(name):
        pending.set()
    s.preparing.pop(name, None)
    try:
        async with s.launch_lock:
            before = (await asyncio.to_thread(s.runner.status)).get(name)
            failures = await asyncio.to_thread(stop_model, s, name)
            after = (await asyncio.to_thread(s.runner.status)).get(name) if failures else None
        if not after or after["state"] not in ("running", "restarting", "created"):
            if before and before.get("id"):
                remember_stop(s, name, before["id"])
            s.quick_pending.discard(name)
            s.sampler.remove_engine(name)
        if failures:
            s.stop_failures[name] = failures
            s.log("stop incomplete", f"{name}: {', '.join(failures)}"[:300])
        else:
            s.stop_failures.pop(name, None)
            s.log("stop", name)
        await sync_gateway(s)
        if failures:
            raise HTTPException(503, {"stopped": False, "problems": failures})
        return {"stopped": True}
    finally:
        s.stopping.discard(name)


@router.get("/models/{name}/logs")
async def logs(name: str, request: Request, tail: int = 200, separate: bool = False):
    s = svc(request)
    tail = min(tail, 5000)
    head = await asyncio.to_thread(s.runner.logs, name, tail)
    ranks = await cluster_logs(s, name, tail)
    if separate:
        return {"streams": [
            {"id": "head", "label": "Head", "logs": head},
            *({"id": rank, "label": rank.replace("rank ", "Worker ", 1), "logs": log}
              for rank, log in ranks.items()),
        ]}
    return {"logs": head + "".join(f"\n--- {rank} ---\n{log}" for rank, log in ranks.items())}


async def cluster_logs(s, name: str, tail: int) -> dict[str, str]:
    if not _exists(s, name):
        return {}
    r = s.store.get(name)
    if cluster.is_cluster(r) and hasattr(s.runner, "worker_logs"):
        return await asyncio.to_thread(s.runner.worker_logs, r, tail)
    return {}


async def diagnose_model(s, name: str) -> dict | None:
    from .diagnose import diagnose
    r = s.store.get(name)
    head = diagnose(await asyncio.to_thread(s.runner.logs, name, 800), r)
    workers = await cluster_logs(s, name, 800)
    findings = [(rank, diagnose(log, r)) for rank, log in workers.items()]
    primary = next(((rank, d) for rank, d in findings if d and d["cause"] == "checkpoint_permission"), None)
    if primary is None and (not head or head["cause"] == "unknown"):
        primary = next(((rank, d) for rank, d in findings if d and d["cause"] != "unknown"), None)
    if primary:
        rank, diagnosis = primary
        return {**diagnosis, "detail": f"{rank}: {diagnosis['detail']}"}
    return head


@router.get("/models/{name}/diagnosis")
async def model_diagnosis(name: str, request: Request):
    """Why a model that isn't running stopped, from the end of its log, with fixes where one is known."""
    s = svc(request)
    if not _exists(s, name):
        raise HTTPException(404)
    d = await diagnose_model(s, name)
    return {"found": d is not None, **(d or {})}


class FixBody(BaseModel):
    index: int


@router.post("/models/{name}/diagnosis/fix")
async def apply_model_fix(name: str, body: FixBody, request: Request):
    """Apply one of the fixes the diagnosis offered, as a new version of the model's settings."""
    from .diagnose import apply_fix
    s = svc(request)
    if not _exists(s, name):
        raise HTTPException(404)
    r = s.store.get(name)
    d = await diagnose_model(s, name)
    if not d or not (0 <= body.index < len(d["fixes"])):
        raise HTTPException(404, "that fix isn't on offer any more")
    fix = d["fixes"][body.index]
    s.store.save(apply_fix(r, fix))
    s.log("fix", f"{name}: {fix['label']}")
    return {"saved": True, "label": fix["label"]}


@router.delete("/models/{name}")
async def delete(name: str, request: Request):
    """Forget a model. Its files on disk are never touched here; that is /library/delete, from Settings only."""
    s = svc(request)
    if not _exists(s, name):
        raise HTTPException(404)
    from .api_catalog import require_idle
    require_idle(s, name)
    if name in s.runner.status() or name in s.stop_failures or cluster.is_cluster(s.store.get(name)):
        await stop(name, request)
        s.sampler.remove_engine(name)
    s.store.delete(name)
    s.log("delete", name)
    return {"deleted": True}


def _under(parent: Path, child: str | Path) -> bool:
    c = Path(child).resolve()
    return c == parent or parent in c.parents


def _du(path: Path) -> int:
    total = 0
    for dirpath, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.lstat(os.path.join(dirpath, f)).st_size
            except OSError:
                pass
    return total


def _disk_delete_check(s, path: str) -> dict:
    """What deleting this folder would remove, or an HTTPException saying why it can't be done."""
    found = scan(s.settings.model_paths, s.settings.kinds)
    items = found["models"] + found["drafts"]
    item = next((i for i in items if i["path"] == path), None)
    if item is None:
        raise HTTPException(404, "that isn't a model folder DGX-kit found in your model folders")
    p = Path(path)
    if p.is_symlink():
        raise HTTPException(409, "that folder is a link; remove the link by hand if you mean to")
    real = p.resolve()
    roots = [Path(x).resolve() for x in [*s.settings.model_paths, s.models_root]]
    if not any(real != r and r in real.parents for r in roots):
        raise HTTPException(409, "that folder is not inside your model folders")
    live = {n for n, c in s.runner.status().items() if c["state"] in ("running", "restarting", "created")}
    for r in s.store.list():
        if r.name in live and any(x and _under(real, x) for x in (weights_path(r, s.models_root), r.draft_path)):
            raise HTTPException(409, f"{r.name} is running from it; stop it first")
    return {"path": path, "name": item["name"], "folder": p.name, "size_bytes": _du(real),
            "used_by": sorted(r.name for r in s.store.list() if any(x and _under(real, x) for x in (weights_path(r, s.models_root), r.draft_path))),
            "also_removes": sorted(i["name"] for i in items if i["path"] != path and _under(real, i["path"]))}


@router.get("/library/delete-preview")
async def disk_delete_preview(path: str, request: Request):
    return await asyncio.to_thread(_disk_delete_check, svc(request), path)


class DiskDelete(BaseModel):
    path: str
    confirm: str  # the folder's own name, typed


@router.post("/library/delete")
async def disk_delete(body: DiskDelete, request: Request):
    """Permanently delete a model folder from disk. The page only offers it in Settings, after four confirmations."""
    s = svc(request)
    info = await asyncio.to_thread(_disk_delete_check, s, body.path)
    if body.confirm != info["folder"]:
        raise HTTPException(422, "the confirmation doesn't match the folder name")
    await asyncio.to_thread(shutil.rmtree, body.path)
    s.log("delete from disk", f"{body.path} ({info['size_bytes']} bytes)")
    return {"deleted": True, "freed_bytes": info["size_bytes"]}


@router.post("/models/{name}/download")
async def download(name: str, request: Request):
    s = svc(request)
    r = s.store.get(name)
    jobs = []
    try:
        patterns = [r.gguf_file, "*.json", "*.txt", "*.model", "*.jinja"] if r.gguf_file else None
        jobs.append(await s.downloader.start(r.repo, r.weights_bytes, patterns, r.revision))
        if r.draft_repo:
            jobs.append(await s.downloader.start(r.draft_repo, r.draft_weights_bytes))
    except RuntimeError as e:
        raise HTTPException(409, {"problems": [str(e)]})
    s.log("download", name)
    return [j.progress() for j in jobs]


@router.get("/downloads")
async def downloads(request: Request):
    return [j.progress() for j in svc(request).downloader.jobs.values()]


@router.post("/downloads/{repo:path}/pause")
async def pause_download(repo: str, request: Request):
    if not svc(request).downloader.pause(repo):
        raise HTTPException(409, "that download isn't running")
    svc(request).log("pause", repo)
    return {"paused": True}


@router.post("/downloads/{repo:path}/resume")
async def resume_download(repo: str, request: Request):
    if not svc(request).downloader.resume(repo):
        raise HTTPException(409, "that download isn't paused")
    svc(request).log("resume", repo)
    return {"resumed": True}


@router.delete("/downloads/{repo:path}")
async def cancel_download(repo: str, request: Request):
    svc(request).downloader.cancel(repo)
    return {"cancelled": True}


@router.get("/images")
async def images(request: Request):
    # Docker calls block; keep them off the event loop so the rest of the page keeps answering.
    return await asyncio.to_thread(svc(request).images.list)


class GatewaySettings(BaseModel):
    url: str | None = None
    key: str | None = None
    clear_key: bool = False


def gateway_url(s, request: Request, port: int | None = None, host: str | None = None) -> str:
    """The configured address, else this box at the port the running LiteLLM actually listens on."""
    st = getattr(s, "settings", None)
    return (st.gateway_url if st else None) or f"http://{host or request.url.hostname or '127.0.0.1'}:{port or s.gateway.port}/v1"


def gateway_key(s) -> str | None:
    st = getattr(s, "settings", None)
    return (st.gateway_key if st else None) or s.gateway.master_key


async def probe_gateway(url: str, key: str | None) -> dict:
    """Ask the gateway itself: is it answering, and which models does it serve."""
    # LiteLLM treats an absent Authorization header as an authentication error.
    # Do not probe a configured remote gateway without its key: this is both
    # noisy (every dashboard poll becomes a 401) and indistinguishable from a
    # client making an unauthenticated model request in the gateway logs.
    if not key:
        return {"reachable": True, "auth": "missing", "served": [],
                "error": "gateway key is not configured"}
    import httpx
    headers = {"Authorization": f"Bearer {key}"}
    try:
        async with httpx.AsyncClient(timeout=2.0) as c:
            r = await c.get(f"{url}/models", headers=headers)
        if r.status_code in (401, 403):
            return {"reachable": True, "auth": "rejected", "served": []}
        r.raise_for_status()
        return {"reachable": True, "auth": "ok", "served": sorted(m.get("id", "") for m in r.json().get("data", []))}
    except Exception as e:
        return {"reachable": False, "auth": None, "served": [], "error": str(e)[:200]}


@router.get("/gateway")
async def gateway(request: Request):
    s = svc(request)
    st = await asyncio.to_thread(s.gateway.status)
    url = gateway_url(s, request, st.get("port"))
    # Probe over loopback when no address is set: the box may not route to its own LAN address.
    probe = await probe_gateway(gateway_url(s, request, st.get("port"), "127.0.0.1"), gateway_key(s))
    if probe["reachable"] and probe["auth"] not in ("missing", "rejected"):
        st["state"], st["problem"] = "running", None
    elif probe["auth"] == "missing":
        st["problem"] = "gateway key is not configured"
    return {**st, **probe, "url": url}


@router.get("/settings/gateway")
async def gateway_settings(request: Request):
    s = svc(request)
    key = gateway_key(s)
    st = await asyncio.to_thread(s.gateway.status)
    return {"url": s.settings.gateway_url, "url_default": f"http://{request.url.hostname or '127.0.0.1'}:{st.get('port') or s.gateway.port}/v1",
            "key_set": bool(key), "key_hint": f"…{key[-4:]}" if key and len(key) > 8 else None}


@router.put("/settings/gateway")
async def set_gateway_settings(body: GatewaySettings, request: Request):
    s = svc(request)
    try:
        s.settings.set_gateway(body.url, body.key, body.clear_key)
    except ValueError as e:
        raise HTTPException(422, str(e))
    s.log("gateway", "address or key changed")
    return await gateway_settings(request)


def hf_token(s) -> str | None:
    """The Settings token, else the one the service was started with (HF_TOKEN)."""
    return (s.settings.hf_token if getattr(s, "settings", None) else None) or s.hf_token


def _hf_status(s) -> dict:
    tok = hf_token(s)
    return {"set": bool(tok), "hint": f"…{tok[-4:]}" if tok and len(tok) > 8 else None,
            "source": "settings" if s.settings.hf_token else "environment" if s.hf_token else None}


class HfToken(BaseModel):
    token: str | None = None
    clear: bool = False


@router.get("/settings/hf")
async def hf_settings(request: Request):
    return _hf_status(svc(request))


@router.put("/settings/hf")
async def set_hf_settings(body: HfToken, request: Request):
    """Save (after Hugging Face accepts it) or remove the token that model lookups and downloads use."""
    s = svc(request)
    out: dict = {}
    if body.clear or not (body.token or "").strip():
        s.settings.set_hf_token(None)
    else:
        token = body.token.strip()
        try:
            from huggingface_hub import HfApi
            who = await asyncio.to_thread(lambda: HfApi().whoami(token=token))
            out = {"checked": True, "account": who.get("name")}
        except Exception as e:
            code = getattr(getattr(e, "response", None), "status_code", None)
            if code in (401, 403):
                raise HTTPException(422, "Hugging Face rejected that token")
            out = {"checked": False}  # offline or Hugging Face unreachable: keep it, say it wasn't verified
        s.settings.set_hf_token(token)
    s.downloader.token = hf_token(s)  # downloads already queued read it when they start
    s.log("hf token", "changed" if s.settings.hf_token else "removed")
    return {**_hf_status(s), **out}


@router.get("/settings/gateway/key")
async def reveal_gateway_key(request: Request):
    """The key itself, for copying into a client. Signed-in users only, like every other route."""
    return {"key": gateway_key(svc(request))}


class DefaultsBody(BaseModel):
    text: str
    apply: bool = False


@router.get("/gateway/defaults")
async def get_gateway_defaults(request: Request):
    """The defaults every published model gets (litellm/defaults.yaml): stream usage, timeouts and the like."""
    return await asyncio.to_thread(svc(request).gateway.defaults_state)


@router.put("/gateway/defaults")
async def put_gateway_defaults(body: DefaultsBody, request: Request):
    """Save the file; with apply, rewrite the gateway's config now (the gateway restarts for a moment)."""
    s = svc(request)
    if len(body.text) > 20000:
        raise HTTPException(413, "that is a lot for a list of defaults")
    from .gateway import DEFAULTS_FILE, parse_defaults
    _, _, problems = parse_defaults(body.text)
    if problems and any("YAML" in p or "mapping" in p for p in problems):
        raise HTTPException(422, "; ".join(problems))
    f = s.gateway.dir / DEFAULTS_FILE
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(body.text if body.text.endswith("\n") or not body.text else body.text + "\n")
    tmp.replace(f)
    s.log("litellm defaults", "applied" if body.apply else "saved")
    if body.apply:
        await sync_gateway(s)
    return await asyncio.to_thread(s.gateway.defaults_state)


class ExtraEnvBody(BaseModel):
    text: str
    apply: bool = False


@router.get("/gateway/extra")
async def get_gateway_extra(request: Request):
    """The gateway's own extra settings file (litellm/extra.env in the state folder) and whether it is live."""
    return await asyncio.to_thread(svc(request).gateway.extra_env_state)


@router.put("/gateway/extra")
async def put_gateway_extra(body: ExtraEnvBody, request: Request):
    """Save the file; with apply, make the gateway again now so the settings take effect (it restarts for a moment)."""
    s = svc(request)
    if len(body.text) > 20000:
        raise HTTPException(413, "that is a lot for a list of settings")
    from .gateway import EXTRA_ENV
    f = s.gateway.dir / EXTRA_ENV
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(body.text if body.text.endswith("\n") or not body.text else body.text + "\n")
    tmp.replace(f)
    s.log("litellm settings", "applied" if body.apply else "saved")
    if body.apply:
        await sync_gateway(s)
    return await asyncio.to_thread(s.gateway.extra_env_state)


@router.post("/gateway/sync")
async def gateway_sync(request: Request):
    s = svc(request)
    await sync_gateway(s)
    return await asyncio.to_thread(s.gateway.status)


def _engine(s, engine: str) -> None:
    if engine not in s.images.defaults:
        raise HTTPException(404, f"unknown engine {engine}")


class PullBody(BaseModel):
    image: str


@router.post("/images/pull", status_code=202)
async def pull_any_image(body: PullBody, request: Request):
    """Pull one tag, for a model that picked an image the box doesn't have yet. Poll /images/status to follow it."""
    s = svc(request)
    image = body.image.strip()
    if not image or any(c.isspace() for c in image):
        raise HTTPException(422, "that isn't an image name")
    job = s.images.start_pull_image(image)
    s.log("pull", image)
    return job.view()


@router.get("/images/status")
async def image_status(image: str, request: Request):
    """Whether a tag is on the box, and the progress of a pull of it."""
    return await asyncio.to_thread(svc(request).images.image_status, image)


@router.post("/images/{engine}/pull", status_code=202)
async def pull_image(engine: str, request: Request):
    s = svc(request)
    _engine(s, engine)
    job = s.images.start_pull(engine)
    s.log("pull", job.image)
    return job.view()


@router.post("/images/builds/{build}", status_code=202)
async def build_image(build: str, request: Request, make_default: bool = False):
    """Build a local image (llama.cpp for the GB10, or a patched vLLM); make_default switches its engine to it."""
    s = svc(request)
    job = s.images.start_build(build, make_default=make_default)
    s.log("build", job.image)
    return job.view()


@router.get("/images/choices/{engine}")
async def image_choices(engine: str, request: Request):
    """Images one model can be set to run on, for the model editor."""
    s = svc(request)
    _engine(s, engine)
    return {"default": s.images.image_for(engine), "choices": s.images.choices(engine)}


class ImageChoice(BaseModel):
    image: str | None = None


@router.put("/images/{engine}")
async def choose_image(engine: str, body: ImageChoice, request: Request):
    """Point an engine at another tag; null goes back to the pinned default. Applies on next start."""
    s = svc(request)
    _engine(s, engine)
    s.images.set_image(engine, body.image)
    s.log("image", f"{engine} uses {s.images.image_for(engine)}")
    if engine == "litellm":
        s.gateway.image = s.images.image_for(engine)
    return {"image": s.images.image_for(engine)}


@router.post("/images/clean")
async def clean_images(request: Request):
    s = svc(request)
    in_use = {r.image for r in s.store.list() if r.image}
    removed = await asyncio.to_thread(s.images.remove_unused, in_use)
    s.log("clean", ", ".join(removed) or "nothing to remove")
    return {"removed": removed}


@router.get("/log")
async def action_log(request: Request):
    return list(svc(request).actions)


def templates(request: Request) -> Templates:
    return Templates(svc(request).state_dir)


@router.get("/templates")
async def list_templates(request: Request):
    return templates(request).list()


class SaveTemplate(BaseModel):
    name: str
    about: str = ""


@router.post("/models/{name}/save-template", status_code=201)
async def save_template(name: str, body: SaveTemplate, request: Request):
    s = svc(request)
    if not _exists(s, name):
        raise HTTPException(404)
    t = templates(request).save_from(body.name, s.store.get(name), body.about)
    s.log("template", f"saved {body.name} from {name}")
    return t


@router.post("/models/{name}/apply-template/{template}")
async def apply_template(name: str, template: str, request: Request):
    """Apply a template's settings to a model; the old settings stay in its version history."""
    s = svc(request)
    if not _exists(s, name):
        raise HTTPException(404)
    from .api_catalog import preserve_publication
    preserve_publication(s, name)
    r = apply(s.store.get(name), templates(request).get(template))
    s.store.save(r)
    s.log("template", f"applied {template} to {name}")
    await sync_gateway(s)
    return {"recipe": r.to_dict(), "plan": asdict(plan_for(s, r)) if r.config else None,
            "applies_on_next_start": name in s.runner.status()}


@router.delete("/templates/{template}")
async def delete_template(template: str, request: Request):
    templates(request).delete(template)
    svc(request).log("template", f"deleted {template}")
    return {"deleted": True}


@router.get("/library")
async def library(request: Request):
    """Models and drafts found in the configured folders, whether or not DGX-kit set them up."""
    s = svc(request)
    found = await asyncio.to_thread(scan, s.settings.model_paths, s.settings.kinds)
    used = {r.path: r.name for r in s.store.list() if r.path}
    for item in found["models"] + found["drafts"]:
        item["used_by"] = used.get(item["path"])
    return found


class Paths(BaseModel):
    paths: list[str]


def use_local_image(s, engine: str, image: str | None, notes: list[str]) -> str | None:
    """An imported conf names the image of the machine it came from. When that isn't here, use the GB10 build of
    the same vLLM release, and say so; it may still need building in Settings -> Engine images."""
    from .images import BUILDS, build_for
    if engine != "vllm" or not image or s.images.is_ready(image):
        return image
    key = build_for(image)
    if key is None:
        return image
    tag = BUILDS[key]["tag"]
    notes.append(f"{image} isn't on this box; using {tag}" + ("" if s.images.is_ready(tag) else f" (build it in Settings, Engine images: {BUILDS[key]['about']})"))
    return tag


@router.get("/import/llmctl")
async def import_llmctl_preview(request: Request, folder: str = "~/llm-ctl/models"):
    """What each llmctl .conf in a folder would become. Reads only."""
    from .importer import read_confs
    s = svc(request)
    found = await asyncio.to_thread(scan, s.settings.model_paths, s.settings.kinds)
    items = await asyncio.to_thread(read_confs, folder, found["models"] + found["drafts"])
    for i in items:
        if "recipe" in i:
            i["recipe"]["image"] = use_local_image(s, i["recipe"]["engine"], i["recipe"]["image"], i.setdefault("notes", []))
    for i in items:
        if "recipe" in i:
            i["exists"] = s.store.exists(i["recipe"]["name"])
    return {"folder": expand_home(folder), "items": items}


class ImportConfs(BaseModel):
    files: list[str]


@router.post("/import/llmctl")
async def import_llmctl(body: ImportConfs, request: Request):
    """Save the chosen .conf files as DGX-kit models. Nothing starts, and llmctl's containers are left alone."""
    from .importer import parse_conf, recipe_from_conf, relocate
    s = svc(request)
    done, skipped = [], []
    found = await asyncio.to_thread(scan, s.settings.model_paths, s.settings.kinds)
    library = found["models"] + found["drafts"]
    for f in body.files:
        if not f.endswith(".conf"):
            skipped.append({"file": f, "why": "not a .conf file"})
            continue
        try:
            r, notes = recipe_from_conf(Path(f).stem, parse_conf(Path(f).read_text()))
            relocate(r, library, notes)
            r.image = use_local_image(s, r.engine, r.image, notes)
        except Exception as e:
            skipped.append({"file": f, "why": str(e)})
            continue
        if s.store.exists(r.name):
            c = (await asyncio.to_thread(s.runner.status)).get(r.name)
            if c and c["state"] == "running":
                skipped.append({"file": f, "why": f"{r.name} is running; stop it to import again"})
                continue
            # save() keeps the previous version, so replacing it can be undone from the model's history
        s.store.save(r)
        done.append(r.name)
    if done:
        s.log("import", "from llmctl: " + ", ".join(done))
    return {"imported": done, "skipped": skipped}


@router.post("/import/running/{name}")
async def import_running(name: str, request: Request):
    """Save a model started outside DGX-kit as a DGX-kit model, from its launch command. The container keeps running."""
    from .importer import recipe_from_container
    s = svc(request)
    if name not in s.external:
        raise HTTPException(404)
    r, notes = await asyncio.to_thread(lambda: recipe_from_container(s.runner.docker.containers.get(name)))
    if s.store.exists(r.name):
        raise HTTPException(409, f"a model called {r.name} exists")
    s.store.save(r)
    s.log("import", f"{r.name} from the running container {name}")
    return {"name": r.name, "notes": notes}


@router.get("/library/explain")
async def library_explain(path: str, request: Request):
    """Why one folder is or isn't listed (read-only)."""
    from .library import explain
    roots = [Path(r).resolve() for r in svc(request).settings.model_paths]
    if not any(Path(path).resolve().is_relative_to(r) for r in roots):
        raise HTTPException(422, f"{path} isn't inside a model folder")
    return await asyncio.to_thread(explain, path)


@router.get("/library/paths")
async def get_paths(request: Request):
    """The folders alone, without scanning them, so Settings shows them at once."""
    paths = svc(request).settings.model_paths
    return {"paths": paths, "missing": [p for p in paths if not os.path.isdir(p)]}


@router.put("/library/paths")
async def set_paths(body: Paths, request: Request):
    s = svc(request)
    paths = s.settings.set_model_paths(body.paths)
    s.log("library", "folders: " + ", ".join(paths))
    return {"paths": paths}


class Kind(BaseModel):
    path: str
    kind: str | None = None  # model | draft | None to go back to automatic


@router.put("/library/kind")
async def set_kind(body: Kind, request: Request):
    svc(request).settings.set_kind(body.path, body.kind)
    return {"path": body.path, "kind": body.kind}


class Setup(BaseModel):
    path: str
    draft_path: str | None = None
    name: str | None = None
    gguf_file: str | None = None


@router.post("/library/setup", status_code=201)
async def setup_from_library(body: Setup, request: Request):
    """Make a model entry that runs weights already on disk (plus an optional draft)."""
    s = svc(request)
    roots = [Path(p).resolve() for p in s.settings.model_paths]
    for p in filter(None, (body.path, body.draft_path)):
        if not any(Path(p).resolve().is_relative_to(root) for root in roots):
            raise HTTPException(422, f"{p} isn't inside a model folder")
    r = await asyncio.to_thread(recipe_from_folder, body.path, body.draft_path, body.gguf_file)
    if body.name:
        r.name = body.name
    if s.store.exists(r.name):
        raise HTTPException(409, "a model with that name exists")
    s.store.save(r)
    s.log("create", f"{r.name} from {body.path}")
    return {"recipe": r.to_dict(), "plan": asdict(plan_for(s, r)) if r.config else None}


async def refresh_external(s) -> None:
    """Match the sampler to the model servers DGX-kit didn't start that are running now."""
    try:
        found = await asyncio.to_thread(discover, s.runner.docker)
        if getattr(s.sampler, "name_process", None) is not None:
            s.sampler.name_process.set_containers(await asyncio.to_thread(container_models, s.runner.docker))
    except Exception:  # Docker down; keep what we had
        return
    now = {f["name"]: f for f in found}
    for name in [n for n in s.external if n not in now]:
        s.sampler.remove_engine(name)
    for name, f in now.items():
        if s.external.get(name, {}).get("port") == f["port"]:
            continue
        adapter = make_adapter(s, f["engine"], f["port"])
        adapter.static = {"port": f["port"], "external": True}
        if hasattr(adapter, "read_static"):
            try:
                await adapter.read_static()
                adapter.static.update(port=f["port"], external=True)
            except Exception:
                pass  # still loading; the stats loop shows it as down until it answers
        s.sampler.add_engine(name, adapter)
    s.external = now


async def watch_external(s) -> None:
    while True:
        await refresh_external(s)
        await asyncio.sleep(10)


@router.get("/running")
async def running_elsewhere(request: Request):
    """Model servers on this box that DGX-kit didn't start (view only)."""
    s = svc(request)
    live = s.sampler.latest["models"]
    return [{**f, "live": live.get(name)} for name, f in sorted(s.external.items())]


@router.get("/running/{name}/launch")
async def running_launch(name: str, request: Request):
    """How a model DGX-kit didn't start was launched (read-only)."""
    from .discover import launch
    s = svc(request)
    if name not in s.external:
        raise HTTPException(404)
    return await asyncio.to_thread(lambda: launch(s.runner.docker.containers.get(name)))


@router.get("/running/{name}/logs")
async def running_logs(name: str, request: Request, tail: int = 200):
    """Log tail of a model container DGX-kit didn't start (read-only)."""
    s = svc(request)
    if name not in s.external:
        raise HTTPException(404)
    def read():
        return s.runner.docker.containers.get(name).logs(tail=min(tail, 5000)).decode(errors="replace")
    return {"logs": await asyncio.to_thread(read)}


@router.get("/settings/slo")
async def get_slo(request: Request):
    return svc(request).settings.slo


@router.put("/settings/slo")
async def put_slo(body: dict, request: Request):
    s = svc(request)
    slo = s.settings.set_slo(body)
    for adapter in s.sampler.engines.values():  # applies from the next scrape
        adapter.slo = slo
    return slo


@router.get("/layout")
async def get_layout(request: Request):
    """The dashboard's tile layout, shared by every browser."""
    return {"layout": svc(request).settings.layout}


@router.put("/layout")
async def put_layout(body: dict, request: Request):
    layout = body.get("layout")
    if layout is not None and (not isinstance(layout, dict) or len(str(layout)) > 200_000):
        raise HTTPException(422, "layout must be an object under 200 KB")
    svc(request).settings.set_layout(layout)
    return {"saved": True}


def _updater(s):
    if s.updater is None:
        from .updater import Updater
        s.updater = Updater(state_dir=s.state_dir)  # Docker is only needed to update, so asking what is new works without it
    return s.updater


def _update_state(s, current: str) -> dict:
    from .updater import newer
    u = _updater(s)
    latest = u.cache or None
    return {"current": current, "latest": latest, "available": bool(latest and newer(latest.get("version"), current)),
            "job": u.job.view() if u.job else None, "frequency": s.settings.update_check}


@router.get("/system/update")
async def update_state(request: Request):
    """The running version, what GitHub has (checked at most once an hour here), and the progress of an update."""
    from .app import app_version
    s = svc(request)
    u = _updater(s)
    from .updater import due
    if not u.cache and due(s.settings.update_check, None):  # the very first look; after that the daily (or chosen) schedule rules
        await asyncio.to_thread(u.check)
    return _update_state(s, app_version())


class UpdateCheckBody(BaseModel):
    frequency: str


@router.put("/settings/updates")
async def set_update_check(body: UpdateCheckBody, request: Request):
    """How often DGX-kit looks on GitHub for a newer version by itself: hourly, daily, weekly or never."""
    s = svc(request)
    value = s.settings.set_update_check(body.frequency)
    s.log("settings", f"update check: {value}")
    return {"frequency": value}


class SlotsBody(BaseModel):
    enabled: bool | None = None
    quantum: float | None = None
    min_requests: int | None = None
    end_on_finish: bool | None = None
    min_slot: float | None = None
    mode: str | None = None


def queue_port(s) -> int | None:
    """The queue proxy's port while queue mode runs, else None."""
    sch = getattr(s, "slots", None)
    return sch.port if sch is not None and hasattr(sch, "turn") and sch.running else None


def _slots_view(s) -> dict:
    sch = s.slots
    on = bool(sch and sch.running)
    freeze = on and hasattr(sch, "freezer")
    return {**s.settings.slots, "active": on, "engaged": bool(on and sch.engaged), "owner": sch.owner if on else None,
            "backend": sch.freezer.backend if freeze else None, "error": sch.error if on else None,
            "queue_port": sch.port if on and not freeze else None}


async def apply_slots(s) -> None:
    """Start or stop the GPU slot scheduler so it matches Settings (at boot and after a change)."""
    from .slots import Freezer, SlotScheduler
    from . import turns
    if s.slots and s.slots.running:
        await s.slots.stop()
    conf = s.settings.slots
    if conf["enabled"] and os.environ.get("DGXKIT_READONLY") != "1":
        if conf["mode"] == "queue":
            s.slots = turns.QueueProxy(s, conf["quantum"], conf["min_requests"], port=turns.QUEUE_PORT,
                                       host=os.environ.get("DGXKIT_BIND", "0.0.0.0"))
        else:
            s.slots = SlotScheduler(s, conf["quantum"], conf["min_requests"], conf["end_on_finish"], conf["min_slot"])
        s.slots.start()
    if (not conf["enabled"] or conf["mode"] != "freeze") and os.environ.get("DGXKIT_READONLY") != "1":  # nothing may stay frozen
        try:
            stale = await asyncio.to_thread(Freezer(s.runner, s.root).thaw_stale)
            if stale:
                s.log("GPU slots", "thawed " + ", ".join(stale))
        except Exception:  # Docker down, or a test without it: nothing to thaw anyway
            pass


@router.get("/settings/slots")
async def slots_state(request: Request):
    """GPU time slots: the setting, and whether the scheduler runs and which model has the GPU now."""
    return _slots_view(svc(request))


@router.put("/settings/slots")
async def set_slots(body: SlotsBody, request: Request):
    s = svc(request)
    before = queue_port(s)
    conf = s.settings.set_slots(body.enabled, body.quantum, body.min_requests, body.end_on_finish, body.min_slot, body.mode)
    await apply_slots(s)
    s.log("settings", f"GPU slots {'on' if conf['enabled'] else 'off'} ({conf['mode']}), {conf['quantum']:g} s each from {conf['min_requests']} requests"
          + (f", ending when a request finishes (after {conf['min_slot']:g} s)" if conf["end_on_finish"] and conf["mode"] == "freeze" else ""))
    if queue_port(s) != before:  # LiteLLM must point at the queue, or back at the engines
        await sync_gateway(s)
    return _slots_view(s)


@router.post("/system/update/check")
async def update_check(request: Request):
    from .app import app_version
    s = svc(request)
    await asyncio.to_thread(_updater(s).check)
    return _update_state(s, app_version())


@router.post("/system/update", status_code=202)
async def update_now(request: Request):
    """Fetch the latest DGX-kit from GitHub, build it, and restart the dashboard on it. Models keep running."""
    from .app import app_version
    s = svc(request)
    u = _updater(s)
    if not u.cache:
        await asyncio.to_thread(u.check)
    try:
        job = u.start()
    except ValueError as e:
        raise HTTPException(409, str(e))
    s.log("update", f"from {app_version()} to {job.version or 'the latest'}")
    return _update_state(s, app_version())


@router.get("/system")
async def system_info_report(request: Request):
    """Versions of what the machine runs (firmware, kernel, driver…), the firmware fwupd knows of, and what changed."""
    from . import system_info
    s = svc(request)
    data = await asyncio.to_thread(system_info.refresh, s)
    return system_info.report(s, data)


@router.post("/system/firmware/check")
async def system_firmware_check(request: Request):
    """Ask fwupd for the firmware devices and the updates on offer (starts a short-lived container). Reports only; installs nothing."""
    from . import system_info
    s = svc(request)
    try:
        devices = await asyncio.to_thread(system_info.probe_firmware, s)
    except Exception as e:
        data = system_info.load(s.state_dir)
        data["firmware"] = {**(data.get("firmware") or {}), "error": str(e)[:300]}
        system_info.save(s.state_dir, data)
        s.log("firmware check", f"failed: {e}")
        return system_info.report(s, data)
    data = await asyncio.to_thread(system_info.refresh, s, devices)
    s.log("firmware check", f"{sum(1 for d in devices if d.get('updates'))} update(s) on offer")
    return system_info.report(s, data)
