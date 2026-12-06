"""Conservative per-node memory accounting without loading model weights."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import inspect
import json
from pathlib import Path
import shlex
import time
import threading
import os
import subprocess

from . import cluster
from .control import draft_path, weights_path
from .model_metadata import local_config
from .sizing import kv_bytes_per_token

GIB = 2**30
_STATE_LOCK = threading.Lock()


def conservative_config(config: dict) -> dict:
    out = deepcopy(config)
    text = out.get("transformer_layer_config") or out.get("text_config") or out.get("llm_config") or out
    if text is not out:
        out = text
    if isinstance(out.get("layer_types"), list):
        out["layer_types"] = ["full_attention" if layer == "sliding_attention" else layer for layer in out["layer_types"]]
    return out


def checkpoint_probe(paths: list[str], root: str = "/") -> dict:
    import hashlib
    import json
    from pathlib import Path
    memory = {}
    for line in (Path(root) / "proc/meminfo").read_text().splitlines():
        key, _, value = line.partition(":")
        if key in ("MemTotal", "MemAvailable"):
            memory[key] = int(value.split()[0]) * 1024
    checkpoints = {}
    for name in paths:
        path = Path(name)
        entry = {"present": False, "bytes": None, "signature": None}
        try:
            files = sorted((p.name, p.stat().st_size) for p in path.iterdir() if p.is_file() and p.suffix in (".safetensors", ".bin", ".pt", ".gguf"))
            config = (path / "config.json").read_bytes() if (path / "config.json").is_file() else b""
            complete = bool(files) and not (path / ".dgxkit-incomplete").exists()
            for index in path.glob("*.index.json"):
                shards = set(json.loads(index.read_text()).get("weight_map", {}).values())
                complete = complete and all((path / shard).is_file() for shard in shards)
            entry = {"present": complete, "bytes": sum(size for _, size in files) if files else None,
                     "signature": hashlib.sha256(config + json.dumps(files).encode()).hexdigest()}
        except (OSError, ValueError, TypeError):
            pass
        checkpoints[name] = entry
    return {"total_bytes": memory.get("MemTotal"), "available_bytes": memory.get("MemAvailable"), "checkpoints": checkpoints}


def draft_estimate(r, target: dict, models_root: str) -> dict:
    path = draft_path(r, models_root)
    if not path:
        if r.draft_method:
            return {"bytes_per_node": None, "tp": target["tp"], "reason": "Built-in speculative cache layout is not described by a standalone checkpoint."}
        return {"bytes_per_node": 0, "tp": target["tp"], "reason": None}
    config = conservative_config(local_config(path))
    dtp = (r.speculative_extra or {}).get("draft_tensor_parallel_size") or target["tp"]
    if type(dtp) is not int or dtp not in (1, target["tp"]):
        return {"bytes_per_node": None, "tp": target["tp"], "reason": "Draft TP must be one or match target TP."}
    try:
        per_token = kv_bytes_per_token(config, "bf16", tensor_parallel_size=dtp)
        if per_token <= 0:
            raise ValueError("Draft attention metadata is incomplete.")
        if (config.get("dtype") or config.get("torch_dtype")) in ("float32", "torch.float32"):
            per_token *= 2
        tokens = (target["context"] + max(0, r.num_speculative_tokens)) * target["requests"]
        import math
        size = math.ceil(tokens * per_token * 1.05 / 2**20) * 2**20
        return {"bytes_per_node": size, "tp": dtp, "reason": None, "dtype": "16-bit conservative (32-bit if declared)", "bytes_per_token": per_token}
    except (ValueError, KeyError, TypeError, ZeroDivisionError) as exc:
        return {"bytes_per_node": None, "tp": dtp, "reason": str(exc)}


def account(r, target: dict, draft: dict, snapshots: list[dict], target_path: str, draft_file: str | None) -> list[dict]:
    reserve = getattr(r, "memory_reserve_bytes", None)
    reserve = 8 * GIB if reserve is None else reserve
    if type(reserve) is not int or reserve < 0:
        raise ValueError("OS reserve must be a nonnegative byte count.")
    out = []
    reference = snapshots[0].get("checkpoints", {}) if snapshots else {}
    for snap in snapshots:
        reasons = []
        parts = snap.get("checkpoints", {})
        weights = parts.get(target_path, {})
        draft_weights = parts.get(draft_file, {}) if draft_file else {}
        if snap.get("pending"):
            reasons.append("Reading node memory and checkpoint metadata…")
        if not snap.get("pending") and not weights.get("present"):
            reasons.append("Target checkpoint is missing or incomplete on this node.")
        if not snap.get("pending") and draft_file and not draft_weights.get("present"):
            reasons.append("Draft checkpoint is missing or incomplete on this node.")
        for path in (target_path, draft_file):
            if path and parts.get(path, {}).get("signature") and reference.get(path, {}).get("signature") and parts[path]["signature"] != reference[path]["signature"]:
                reasons.append("Checkpoint metadata/shard sizes differ from the head.")
        if snap.get("error"):
            reasons.append(snap["error"])
        if len(snapshots) != target["tp"]:
            reasons.append("TP size does not match configured nodes; placement is not known.")
        if draft.get("reason"):
            reasons.append(draft["reason"])
        if r.fill_memory and not r.kv_cache_bytes:
            reasons.append("All-free-memory mode chooses the target pool at launch.")
        w = (weights.get("bytes") or 0) / target["tp"]
        dw = (draft_weights.get("bytes") or 0) / draft["tp"] if draft_file else 0
        import math
        w, dw = math.ceil(w), math.ceil(dw)
        runtime = math.ceil((w + dw) * 0.10) + 2 * GIB
        target_kv = r.kv_cache_bytes if r.kv_cache_bytes else target["bytes_per_node"]
        if type(target_kv) is not int or target_kv < 0:
            raise ValueError("Fixed KV pool must be a nonnegative integer byte count.")
        if target_kv < target["minimum_per_node"]:
            reasons.append("Fixed target pool cannot hold the requested full-length contexts.")
        needed = w + dw + target_kv + (draft["bytes_per_node"] or 0) + runtime + reserve
        available = snap.get("available_bytes")
        too_small = target_kv < target["minimum_per_node"]
        status = "does_not_fit" if too_small or available is not None and needed > available else "unknown" if reasons or available is None else "estimated_fit"
        budget_known = (weights.get("present") and (not draft_file or draft_weights.get("present"))
                        and draft["bytes_per_node"] is not None and len(snapshots) == target["tp"]
                        and not (r.fill_memory and not r.kv_cache_bytes)
                        and not any("differ from the head" in reason for reason in reasons))
        out.append({"rank": snap["rank"], "label": snap["label"], "target_weights": w if weights.get("present") else None,
                    "draft_weights": dw if not draft_file or draft_weights.get("present") else None,
                    "target_kv": target_kv, "draft_kv": draft["bytes_per_node"], "runtime_reserve": runtime,
                    "os_reserve": reserve, "required_bytes": needed if budget_known else None,
                    "known_required_bytes": needed, "available_bytes": available, "capacity_bytes": snap.get("total_bytes"),
                    "remaining_bytes": available - needed if available is not None and budget_known else None,
                    "status": status, "reasons": reasons, "sample_age_seconds": snap.get("age_seconds")})
    return out


def read_peer(host: str, script: str) -> tuple[int, str]:
    ssh = [*cluster.SSH, "-o", "StrictHostKeyChecking=yes", "-o", "UpdateHostKeys=no", "-o", "ControlMaster=no"]
    home = os.environ.get("DGXKIT_HOME")
    if home:
        folder = Path(home) / ".ssh"
        if (folder / "known_hosts").is_file():
            ssh += ["-o", "UserKnownHostsFile=" + str(folder / "known_hosts")]
        for key in sorted(folder.glob("id_*")):
            if key.is_file() and key.suffix != ".pub":
                ssh += ["-i", str(key)]
    try:
        process = subprocess.run([*ssh, "--", host, script], capture_output=True, text=True, timeout=4)
        return process.returncode, process.stdout
    except (OSError, subprocess.TimeoutExpired):
        return 255, ""


def enrich(s, r, target: dict) -> dict:
    if not target.get("available"):
        return target
    path, dp = weights_path(r, s.models_root), draft_path(r, s.models_root)
    paths = [path, *([dp] if dp else [])]
    draft = draft_estimate(r, target, s.models_root)
    with _STATE_LOCK:
        state = getattr(s, "kv_memory_background", None)
        if state is None:
            state = {"lock": threading.Lock(), "cache": {}, "pending": {}, "pool": ThreadPoolExecutor(max_workers=4, thread_name_prefix="kv-memory")}
            s.kv_memory_background = state
    peers = [(None, "Head · " + str((r.cluster or {}).get("head_ip") or "this node"))]
    peers += [(w.get("host"), "Worker · " + str(w.get("ip") or w.get("host") or "unknown")) for w in cluster.workers(r)]
    root = s.root
    def read_snapshot(rank, host):
        try:
            if rank == 0:
                return checkpoint_probe(paths, root)
            if not host:
                raise ValueError("Worker SSH host is not configured.")
            script = "import json,sys\n" + inspect.getsource(checkpoint_probe) + "\nprint(json.dumps(checkpoint_probe(json.loads(sys.argv[1]))))"
            rc, value = read_peer(host, "python3 -c " + shlex.quote(script) + " " + shlex.quote(json.dumps(paths)))
            if rc:
                raise ValueError("Peer memory/checkpoint metadata could not be read over SSH.")
            return json.loads(value)
        except (OSError, ValueError, TypeError) as exc:
            return {"available_bytes": None, "error": str(exc)}
    def load(rank, host):
        sampled_at = time.monotonic()
        data = read_snapshot(rank, host)
        return time.monotonic(), {**data, "_sampled_at": sampled_at}
    snapshots, pending = [], False
    with state["lock"]:
        for rank, (host, label) in enumerate(peers):
            key = (host, tuple(paths))
            future = state["pending"].get(key)
            if future is not None and future.done():
                try:
                    entry = future.result()
                except Exception:
                    entry = (time.monotonic(), {"available_bytes": None, "error": "Node metadata could not be read."})
                state["cache"][key] = entry
                del state["pending"][key]
            cached = state["cache"].get(key)
            age = time.monotonic() - cached[0] if cached else None
            if (cached is None or age >= 5) and key not in state["pending"]:
                state["pending"][key] = state["pool"].submit(load, rank, host)
            pending = pending or key in state["pending"]
            data = dict(cached[1]) if cached else {"available_bytes": None, "pending": True}
            sample_age = time.monotonic() - data["_sampled_at"] if "_sampled_at" in data else age
            if sample_age is not None and sample_age > 30:
                data.update(available_bytes=None, error="Memory sample expired; refreshing.")
            snapshots.append({**data, "rank": rank, "label": label, "age_seconds": sample_age})
        if len(state["cache"]) > 128:
            state["cache"] = {key: value for key, value in state["cache"].items() if key in state["pending"] or time.monotonic() - value[0] < 30}
    return {**target, "draft": draft, "memory_pending": pending, "nodes": account(r, target, draft, snapshots, path, dp),
            "memory_note": "Conservative estimate: sliding-window KV uses full context; draft KV uses at least 16-bit. Runtime allowance is 10% of weights plus 2 GiB, with a separate OS reserve. Available memory is current MemAvailable; running allocations are not reclaimed. A fit estimate is not a measured launch guarantee."}
