"""Model catalog, recipe book, compatible launch selection and virtual folders."""

from __future__ import annotations

import asyncio
import hashlib
import json
from dataclasses import fields
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from . import capabilities
from .catalog import Catalog, model_id
from .control import check_start
from .engines import ADAPTERS
from .organization import Organization
from .recipes import Recipe
from .store import NAME
from .model_metadata import hydrate_recipe

router = APIRouter(prefix="/api")
ACTIVE = {"running", "restarting", "created", "paused"}


def services(request: Request):
    return request.app.state.services


def catalog(s) -> Catalog:
    if not getattr(s, "catalog", None):
        s.catalog = Catalog()
    return s.catalog


def organization(s) -> Organization:
    if not getattr(s, "organization", None):
        s.organization = Organization(s.state_dir)
    return s.organization


def fingerprint(data: dict) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def compatibility(s, recipe: Recipe) -> dict:
    hydrate_recipe(recipe, s.models_root)
    if recipe.gguf_file and not recipe.config:
        from .api_models import ensure_config

        try:
            ensure_config(s, recipe)
        except (ValueError, OSError):
            pass
    return capabilities.evaluate(
        recipe, recipe.image or s.images.image_for(recipe.engine)
    )


def require_compatible(s, recipe: Recipe) -> None:
    result = compatibility(s, recipe)
    if result["status"] != "supported":
        raise HTTPException(
            409, {"problems": [result["reason"]], "compatibility": result}
        )


def require_idle(s, name: str) -> None:
    current = s.runner.status().get(name, {})
    if (
        current.get("state") in ACTIVE
        or name in s.starting
        or name in s.stopping
        or name in s.preparing
        or name in s.stop_failures
        or name in s.sampler.engines
    ):
        raise HTTPException(
            409,
            "This recipe is active. Stop its instance before renaming or deleting it.",
        )


def preserve_publication(s, name: str) -> None:
    c = s.runner.status().get(name, {})
    if c.get("state") in ACTIVE and c.get("id"):
        organization(s).publication(c["id"], s.store.get(name).publish)


def find_model(s, model_key: str) -> dict:
    row = next((r for r in catalog(s).models(s) if r["id"] == model_key or model_key in r.get("legacy_ids", [])), None)
    if row is None:
        raise HTTPException(404, "Model no longer exists in the catalog.")
    return row


def prototype(s, model: dict, engine: str, name: str = "new-recipe") -> Recipe:
    if model["recipe_ids"]:
        existing = s.store.get(model["recipe_ids"][0])
        recipe = Recipe(name, existing.repo, engine=engine, path=existing.path,
                        revision=existing.revision, quantization=existing.quantization,
                        gguf_file=existing.gguf_file, config=existing.config or {},
                        weights_bytes=existing.weights_bytes)
    else:
        recipe = Recipe(name, model["repo"], engine=engine, path=model["path"],
                        revision=model["revision"], quantization=model["quantization"],
                        gguf_file=model["gguf_file"], weights_bytes=model["size_bytes"])
    hydrate_recipe(recipe, s.models_root)
    if not recipe.config and model["architecture"]:
        recipe.config = {"architectures": [model["architecture"]]}
    return recipe


async def readiness(s, r: Recipe) -> dict:
    return await asyncio.to_thread(_readiness, s, r)


def _readiness(s, r: Recipe) -> dict:
    hydrate_recipe(r, s.models_root)
    from .api_models import plan_for

    if not r.config and not r.gguf_file and r.engine != "flare":
        return {
            "ready": False,
            "problems": [
                "Model metadata is missing. Inspect or import the model configuration before launch."
            ],
            "peer_check_pending": bool((r.cluster or {}).get("workers")),
        }
    try:
        p = plan_for(s, r)
        checked = check_start(
            r,
            p,
            s.models_root,
            s.images.is_ready(r.image or s.images.image_for(r.engine)),
        )
        return {
            "ready": checked.ok,
            "problems": checked.problems,
            "peer_check_pending": bool((r.cluster or {}).get("workers")),
        }
    except (ValueError, KeyError, TypeError, OSError) as exc:
        return {
            "ready": False,
            "problems": [str(exc)],
            "peer_check_pending": bool((r.cluster or {}).get("workers")),
        }


@router.get("/catalog")
async def models(request: Request):
    s = services(request)
    rows = await asyncio.to_thread(catalog(s).models, s)
    tree = organization(s).view("models")
    status = await asyncio.to_thread(s.runner.status)
    workers = await asyncio.to_thread(s.runner.worker_status)
    for row in rows:
        row["folder_id"] = tree["items"].get(row["id"], next((tree["items"][key] for key in row.get("legacy_ids", []) if key in tree["items"]), None))
        row["instances"] = [
            {"recipe_id": name, **status[name]}
            for name in row["recipe_ids"]
            if name in status and status[name].get("state") in ACTIVE
        ]
        row["instances"].extend(
            worker for worker in workers if worker["recipe_id"] in row["recipe_ids"]
        )
    return rows


@router.get("/catalog/{model_key}/launch-options")
async def launch_options(model_key: str, request: Request, check_ready: bool = True):
    s = services(request)
    model = await asyncio.to_thread(find_model, s, model_key)
    recipes = []
    status = await asyncio.to_thread(s.runner.status)
    for name in model["recipe_ids"]:
        r = s.store.get(name)
        ready = await readiness(s, r) if check_ready else {"ready": False, "problems": ["Readiness is checked before Start."], "peer_check_pending": bool((r.cluster or {}).get("workers"))}
        active = (
            status.get(name, {}).get("state") in ACTIVE
            or name in s.starting
            or name in s.preparing
        )
        if active:
            ready = {
                **ready,
                "ready": False,
                "problems": [
                    *ready["problems"],
                    "This recipe already has an active instance.",
                ],
            }
        recipes.append(
            {
                "recipe_id": name,
                "engine": r.engine,
                "title": r.title or name,
                "image": r.image or s.images.image_for(r.engine),
                "draft": r.draft_repo or r.draft_path or r.draft_method,
                "draft_tokens": r.num_speculative_tokens,
                "context": r.max_context,
                "nodes": 1 + len((r.cluster or {}).get("workers") or []),
                "compatibility": compatibility(s, r),
                "readiness": ready,
                "fingerprint": fingerprint(s.store.raw(name)),
            }
        )
    engines = []
    for engine in ADAPTERS:
        matching = [r for r in recipes if r["engine"] == engine]
        results = [r["compatibility"] for r in matching]
        default = prototype(s, model, engine)
        default_result = compatibility(s, default)
        results.append(default_result)
        supported = next(
            (r for r in results if r["status"] == "supported"), default_result
        )
        engines.append(
            {
                "engine": engine,
                "compatibility": supported,
                "default_image": s.images.image_for(engine),
            }
        )
    return {
        "model": model,
        "engines": engines,
        "recipes": recipes,
        "last_used_recipe_id": organization(s).last_used(model_key),
    }


class Launch(BaseModel):
    recipe_id: str
    fingerprint: str


@router.post("/catalog/{model_key}/start")
async def launch(model_key: str, body: Launch, request: Request):
    from .api_models import start

    s = services(request)
    model = await asyncio.to_thread(find_model, s, model_key)
    if body.recipe_id not in model["recipe_ids"]:
        raise HTTPException(409, "Recipe does not target this model.")
    raw = s.store.raw(body.recipe_id)
    if fingerprint(raw) != body.fingerprint:
        raise HTTPException(409, "Recipe changed. Refresh the launch selection.")
    r = s.store.get(body.recipe_id)
    require_compatible(s, r)
    ready = await readiness(s, r)
    if not ready["ready"]:
        raise HTTPException(409, {"problems": ready["problems"]})
    request.state.catalog_selection = (model_key, body.fingerprint)
    response = await start(body.recipe_id, request)
    organization(s).last_used(model_key, body.recipe_id)
    return response


@router.get("/recipes")
async def recipes(request: Request):
    s = services(request)
    tree = organization(s).view("recipes")
    running = await asyncio.to_thread(s.runner.status)
    rows = []
    for r in s.store.list():
        verdict = compatibility(s, r)
        rows.append({**s.store.raw(r.name), "config": r.config,
            "id": r.name, "model_id": model_id(r, s.models_root),
            "folder_id": tree["items"].get(r.name), "compatibility": verdict,
            "active": running.get(r.name, {}).get("state") in ACTIVE or r.name in s.starting,
            "fingerprint": fingerprint(s.store.raw(r.name))})
    return rows


def validate_recipe(data: dict) -> Recipe:
    from .api_models import recipe_from

    r = recipe_from(data)
    if not isinstance(r.name, str) or not NAME.fullmatch(r.name):
        raise ValueError(
            "recipe names use lowercase letters, digits, dot, dash and underscore"
        )
    if not isinstance(r.repo, str) or not r.repo.strip():
        raise ValueError("model repo must be a nonempty string")
    for key in (
        "image",
        "path",
        "draft_path",
        "draft_repo",
        "draft_method",
        "revision",
        "quantization",
        "gguf_file",
    ):
        value = getattr(r, key)
        if value is not None and not isinstance(value, str):
            raise ValueError(f"{key} must be a string or null")
    if not isinstance(r.title, str) or not isinstance(r.notes, str):
        raise HTTPException(422, "title and notes must be strings")
    if type(r.publish) is not bool:
        raise ValueError("publish must be true or false")
    if not isinstance(r.engine, str):
        raise HTTPException(422, "engine must be a string")
    if r.engine not in ADAPTERS:
        raise ValueError("unknown engine")
    if not isinstance(r.extra_args, list) or not all(
        isinstance(a, str) for a in r.extra_args
    ):
        raise ValueError("extra_args must be a list of strings")
    if (
        not isinstance(r.config, dict)
        or not isinstance(r.cluster, dict)
        or not isinstance(r.env, dict)
        or not isinstance(r.docker, dict)
    ):
        raise HTTPException(422, "config, cluster, env and docker must be objects")
    if type(r.num_speculative_tokens) is not int or r.num_speculative_tokens < 0:
        raise ValueError("draft token count must be a nonnegative integer")
    workers = r.cluster.get("workers", [])
    if not isinstance(workers, list) or not all(isinstance(w, dict) for w in workers):
        raise ValueError("cluster workers must be a list of objects")
    return r


@router.post("/recipes", status_code=201)
async def create_recipe(body: dict, request: Request):
    s = services(request)
    model = await asyncio.to_thread(find_model, s, body.get("model_id", ""))
    base = prototype(s, model, body.get("engine", "vllm"), body.get("name", ""))
    data = {**base.to_dict(), **{k: v for k, v in body.items() if k != "model_id"}}
    r = validate_recipe(data)
    if model_id(r, s.models_root) != model["id"]:
        raise ValueError("recipe weights must match the selected model")
    if s.store.exists(r.name):
        raise HTTPException(409, "A recipe with that name exists.")
    s.store.save_raw(data)
    s.log("create recipe", r.name)
    return data


@router.put("/recipes/{name}")
async def edit_recipe(name: str, body: dict, request: Request):
    from .options import apply_text

    s = services(request)
    old = s.store.raw(name)
    if body.get("fingerprint") and body["fingerprint"] != fingerprint(old):
        raise HTTPException(
            409, "Recipe changed. Close and reopen the editor before saving."
        )
    allowed = {f.name for f in fields(Recipe)} | set(old)
    data = {**old, **{k: v for k, v in body.items() if k in allowed}, "name": name}
    r = validate_recipe(data)
    if body.get("options") is not None and r.engine == "vllm":
        r = apply_text(r, body["options"])
        data.update(r.to_dict())
    validate_recipe(data)
    if s.runner.status().get(name, {}).get("state") in ACTIVE and model_id(
        r, s.models_root
    ) != model_id(s.store.get(name), s.models_root):
        raise HTTPException(
            409, "Stop the instance before changing the recipe target weights."
        )
    preserve_publication(s, name)
    s.store.save_raw(data)
    s.log("edit recipe", name)
    return {"saved": True, "applies_on_next_start": True}


class RecipeName(BaseModel):
    name: str


@router.post("/recipes/{name}/duplicate", status_code=201)
async def duplicate(name: str, body: RecipeName, request: Request):
    s = services(request)
    data = {**s.store.raw(name), "name": body.name}
    validate_recipe(data)
    if s.store.exists(body.name):
        raise HTTPException(409, "A recipe with that name exists.")
    s.store.save_raw(data)
    organization(s).assign(
        "recipes", body.name, organization(s).view("recipes")["items"].get(name)
    )
    return data


@router.post("/recipes/{name}/rename")
async def rename(name: str, body: RecipeName, request: Request):
    s = services(request)
    require_idle(s, name)
    s.store.rename(name, body.name)
    organization(s).rename_item("recipes", name, body.name)
    return {"name": body.name}


@router.delete("/recipes/{name}")
async def delete_recipe(name: str, request: Request):
    s = services(request)
    require_idle(s, name)
    s.store.raw(name)
    s.store.delete(name)
    return {"deleted": True}


@router.get("/recipes/{name}/versions")
async def versions(name: str, request: Request):
    return services(request).store.versions(name)


@router.post("/recipes/{name}/restore/{version}")
async def restore(name: str, version: str, request: Request):
    s = services(request)
    preserve_publication(s, name)
    if s.runner.status().get(name, {}).get("state") in ACTIVE:
        import yaml

        if version not in s.store.versions(name):
            raise FileNotFoundError(version)
        data = yaml.safe_load((s.store.history / version).read_text())
        if model_id(validate_recipe(data), s.models_root) != model_id(
            s.store.get(name), s.models_root
        ):
            raise HTTPException(
                409, "Stop the instance before restoring different target weights."
            )
    s.store.restore(name, version)
    return s.store.raw(name)


class Folder(BaseModel):
    name: str
    parent_id: str | None = None


class Assignment(BaseModel):
    folder_id: str | None = None


@router.get("/organization/{kind}")
async def folders(kind: str, request: Request):
    return organization(services(request)).view(kind)


@router.put("/organization/{kind}/default-folder")
async def default_folder(kind: str, body: Assignment, request: Request):
    return organization(services(request)).set_default(kind, body.folder_id)


@router.post("/organization/{kind}/folders", status_code=201)
async def create_folder(kind: str, body: Folder, request: Request):
    return organization(services(request)).create(kind, body.name, body.parent_id)


@router.put("/organization/{kind}/folders/{folder_id}")
async def update_folder(kind: str, folder_id: str, body: Folder, request: Request):
    return organization(services(request)).update(
        kind, folder_id, body.name, body.parent_id
    )


@router.delete("/organization/{kind}/folders/{folder_id}")
async def delete_folder(kind: str, folder_id: str, request: Request):
    organization(services(request)).delete(kind, folder_id)
    return {"deleted": True}


@router.put("/organization/{kind}/items/{item_id}")
async def move_item(kind: str, item_id: str, body: Assignment, request: Request):
    s = services(request)
    if kind == "models":
        if item_id.startswith("service:"):
            from .api_services import SERVICES

            if item_id.removeprefix("service:") not in SERVICES:
                raise HTTPException(404, "no such service")
        else:
            await asyncio.to_thread(find_model, s, item_id)
    elif kind == "recipes":
        s.store.raw(item_id)
    else:
        raise ValueError("choose models or recipes")
    organization(s).assign(kind, item_id, body.folder_id)
    return {"saved": True}


@router.post("/kv/estimate")
async def estimate_kv(body: dict, request: Request):
    from copy import deepcopy
    from .api_models import ensure_config
    from .kv_estimate import estimate
    from .options import apply_text

    s = services(request)
    if body.get("recipe_id"):
        if not s.store.exists(body["recipe_id"]):
            raise HTTPException(404, "Recipe not found.")
        r = deepcopy(s.store.get(body["recipe_id"]))
    elif body.get("model_id"):
        import time
        cache = getattr(s, "kv_estimate_models", {})
        s.kv_estimate_models = cache
        key = (body["model_id"], body.get("engine", "vllm"))
        cached = cache.get(key)
        if cached and time.monotonic() - cached[0] < 300:
            r = deepcopy(cached[1])
        else:
            model = await asyncio.to_thread(find_model, s, body["model_id"])
            r = prototype(s, model, key[1])
            if len(cache) >= 128:
                cache.clear()
            cache[key] = (time.monotonic(), deepcopy(r))
    else:
        raise ValueError("Choose a model or recipe before estimating KV.")
    settings = body.get("settings", {})
    if not isinstance(settings, dict):
        raise ValueError("Settings must be an object.")
    data = {**r.to_dict(), **{k: v for k, v in settings.items() if k in {f.name for f in fields(Recipe)}}}
    r = validate_recipe(data)
    if body.get("options") is not None and r.engine == "vllm":
        if not isinstance(body["options"], str):
            raise ValueError("Engine options must be text.")
        r = apply_text(r, body["options"])
    await asyncio.to_thread(ensure_config, s, r)
    target = await asyncio.to_thread(estimate, r)
    from .memory_estimate import enrich
    return await asyncio.to_thread(enrich, s, r, target)
