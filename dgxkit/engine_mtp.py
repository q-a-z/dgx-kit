"""Pinned native MTP launch contracts for SGLang and TensorRT-LLM."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile

from .recipes import Recipe
from .shared_runtime import IMAGE, REVIEWED_IMAGES, cache_path

QWEN35 = {
    "Qwen3_5ForCausalLM", "Qwen3_5MoeForCausalLM",
    "Qwen3_5ForConditionalGeneration", "Qwen3_5MoeForConditionalGeneration",
}
ARCHITECTURES = {
    "sglang": QWEN35 | {"Qwen4ExpForConditionalGeneration", "Qwen4MoeForConditionalGeneration"},
    "trtllm": QWEN35 | {"Qwen3NextForCausalLM", "Qwen4ExpForConditionalGeneration"},
}


def problem(r: Recipe) -> str | None:
    if r.image not in REVIEWED_IMAGES:
        return "Native MTP requires the reviewed pinned universal image."
    if r.draft_path or r.draft_repo:
        return "Native MTP uses the target checkpoint; remove the external draft checkpoint."
    archs = (r.config or {}).get("architectures") or []
    archs = [archs] if isinstance(archs, str) else archs
    allowed = ARCHITECTURES.get(r.engine, set())
    if r.engine == "trtllm" and r.image == IMAGE:
        allowed = allowed | {"Qwen4MoeForConditionalGeneration"}
    if not any(a in allowed for a in archs):
        return "This model architecture has no reviewed native MTP path for this engine."
    config = (r.config or {}).get("text_config") or r.config or {}
    mtp = config.get("mtp") or {}
    count = config.get("mtp_num_hidden_layers") or config.get("num_nextn_predict_layers") or (mtp.get("num_hidden_layers") if isinstance(mtp, dict) else None)
    if type(count) is not int or count < 1:
        return "Native MTP layer metadata is missing; config and head weights must be reviewed."
    minimum = 2 if r.engine == "sglang" else 1
    if type(r.num_speculative_tokens) is not int or r.num_speculative_tokens < minimum:
        return f"Native MTP requires num_speculative_tokens >= {minimum} for {r.engine}."
    if r.speculative_extra:
        return "Native MTP for this engine does not apply vLLM speculative_extra options."
    from .control import extra_tokens
    try:
        flags = {s.split("=", 1)[0] for s in extra_tokens(r.extra_args)}
    except ValueError as exc:
        return f"Invalid MTP extra_args: {exc}"
    forbidden = {"--config", "--extra_llm_api_options", "--speculative_config"} if r.engine == "trtllm" else {
        "--speculative-algorithm", "--speculative-draft-model-path", "--speculative-num-steps",
        "--speculative-eagle-topk", "--speculative-num-draft-tokens",
    }
    if flags & forbidden:
        return "Native MTP config is managed by DGX-kit; remove conflicting config/speculative arguments."
    return None


def validate(r: Recipe) -> None:
    if issue := problem(r):
        raise ValueError(issue)


def sglang_args(r: Recipe, target: str) -> list[str]:
    validate(r)
    return ["--speculative-algorithm", "NEXTN", "--speculative-draft-model-path", target,
            "--speculative-num-steps", str(r.num_speculative_tokens - 1),
            "--speculative-eagle-topk", "1", "--speculative-num-draft-tokens", str(r.num_speculative_tokens),
            "--speculative-draft-model-quantization", "unquant", "--speculative-draft-kv-cache-dtype", "bf16"]


def trt_kv_problem(r: Recipe) -> str | None:
    if r.kv_cache_dtype in (None, "auto"):
        return None
    if r.image not in REVIEWED_IMAGES:
        return "Explicit TensorRT KV dtype requires the reviewed pinned universal image."
    if r.kv_cache_dtype not in ("fp8", "bf16", "fp16"):
        return "This TensorRT adapter supports FP8, BF16 or FP16 KV cache."
    from .control import extra_tokens
    try:
        flags = {s.split("=", 1)[0] for s in extra_tokens(r.extra_args)}
    except ValueError as exc:
        return f"Invalid TensorRT extra_args: {exc}"
    if flags & {"--config", "--extra_llm_api_options", "--kv_cache_config"}:
        return "TensorRT KV config is managed by DGX-kit; remove conflicting config arguments."
    return None


def trt_options(r: Recipe) -> dict:
    if issue := trt_kv_problem(r):
        raise ValueError(issue)
    options = {}
    if r.draft_method == "mtp":
        validate(r)
        options["speculative_config"] = {"decoding_type": "MTP", "max_draft_len": r.num_speculative_tokens}
    if r.kv_cache_dtype not in (None, "auto"):
        options["kv_cache_config"] = {"dtype": {"bf16": "bfloat16", "fp16": "float16"}.get(r.kv_cache_dtype, r.kv_cache_dtype)}
        if r.max_context and not r.fill_memory and not r.kv_cache_bytes:
            options["kv_cache_config"]["max_tokens"] = int(r.max_context * r.min_concurrency * 1.05) + 1
    return options


def trt_options_path(r: Recipe) -> Path:
    payload = json.dumps(trt_options(r), sort_keys=True)
    key = hashlib.sha256(payload.encode()).hexdigest()
    return cache_path("trtllm") / "mtp-options" / f"{key}.json"


def trt_args(r: Recipe) -> list[str]:
    return ["--extra_llm_api_options", f"/cache/mtp-options/{trt_options_path(r).name}"]


def prepare_trt_options(r: Recipe) -> None:
    path = trt_options_path(r)
    payload = json.dumps(trt_options(r), sort_keys=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError("Refusing a symlink for generated MTP config.")
    if path.exists():
        if path.read_text() != payload:
            raise ValueError("Generated MTP config has unexpected contents.")
        return
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        os.fchmod(f.fileno(), 0o644)
        f.write(payload)
    try:
        try:
            os.link(temp, path)
        except FileExistsError:
            if path.is_symlink() or path.read_text() != payload:
                raise ValueError("Generated MTP config changed during preparation.")
    finally:
        temp.unlink(missing_ok=True)
