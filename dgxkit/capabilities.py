"""Image-specific launch paths; supported does not assert measured inference stability."""
from __future__ import annotations

from .recipes import Recipe
from .shared_runtime import IMAGE, PREVIOUS_IMAGES, REVIEWED_IMAGES
from .model_metadata import weight_quantization

VERSION = 5
VLLM_ARCHITECTURES = {
    "LlamaForCausalLM", "MistralForCausalLM", "Qwen2ForCausalLM",
    "Qwen3ForCausalLM", "Qwen3MoeForCausalLM",
    "Qwen3_5ForCausalLM", "Qwen3_5MoeForCausalLM",
    "Qwen3_5ForConditionalGeneration", "Qwen3_5MoeForConditionalGeneration",
    "Qwen4MoeForConditionalGeneration", "Qwen4ExpForConditionalGeneration",
    "Gemma3ForConditionalGeneration", "Gemma4ForConditionalGeneration",
    "GraniteForCausalLM", "GraniteMoeHybridForCausalLM", "LagunaForCausalLM",
    "MiniCPMV4_7ForConditionalGeneration", "NemotronHForCausalLM",
}
SGLANG_ARCHITECTURES = {
    "LlamaForCausalLM", "MistralForCausalLM", "Qwen2ForCausalLM",
    "Qwen3ForCausalLM", "Qwen3MoeForCausalLM",
    "Qwen3_5ForCausalLM", "Qwen3_5MoeForCausalLM",
    "Qwen3_5ForConditionalGeneration", "Qwen3_5MoeForConditionalGeneration",
    "Qwen4ExpForConditionalGeneration", "Gemma3ForConditionalGeneration",
    "Gemma4ForConditionalGeneration", "GraniteForCausalLM", "LagunaForCausalLM",
    "MiniCPMV4_7ForConditionalGeneration", "NemotronHForCausalLM",
}
TRT_ARCHITECTURES = {
    "LlamaForCausalLM", "MistralForCausalLM", "Qwen2ForCausalLM",
    "Qwen3ForCausalLM", "Qwen3MoeForCausalLM", "Qwen3NextForCausalLM",
    "Qwen3_5ForCausalLM", "Qwen3_5MoeForCausalLM",
    "Qwen3_5ForConditionalGeneration", "Qwen3_5MoeForConditionalGeneration",
    "Qwen4ExpForConditionalGeneration", "Gemma3ForConditionalGeneration",
    "Gemma4ForConditionalGeneration", "LagunaForCausalLM", "NemotronHForCausalLM",
}
SOURCES = {
    "vllm": "https://docs.vllm.ai/en/stable/models/supported_models/",
    "sglang": "https://github.com/sgl-project/sglang/tree/main/python/sglang/srt/models",
    "trtllm": "https://nvidia.github.io/TensorRT-LLM/models/supported-models.html",
    "velogb10": "https://github.com/sf-stav/veloGB10",
    "llamacpp": "https://github.com/ggml-org/llama.cpp",
}
RUNTIME_VERSIONS = {"vllm": "0.34.0", "sglang": "1.0.0", "trtllm": "1.3.0"}
HF_QUANTS = {None, "auto", "bf16", "fp16", "fp8", "nvfp4", "compressed-tensors", "modelopt", "awq", "gptq"}
# declarations were read from this exact image; adapter restrictions narrow runtime coverage.
MANIFEST = {IMAGE: {
    "vllm": {"architectures": VLLM_ARCHITECTURES, "quants": HF_QUANTS,
             "drafts": {None, "auto", "dflash", "dflash2", "dspark", "eagle3", "mtp", "draft_model"}, "max_nodes": 2},
    "sglang": {"architectures": SGLANG_ARCHITECTURES | {"Qwen4MoeForConditionalGeneration"}, "quants": HF_QUANTS,
               "drafts": {None, "dflash", "dflash2", "eagle3", "draft_model", "mtp"}, "max_nodes": 1},
    "trtllm": {"architectures": TRT_ARCHITECTURES,
               "quants": {None, "auto", "bf16", "fp16", "fp8", "nvfp4", "modelopt"}, "drafts": {None, "mtp"}, "max_nodes": 1},
    "velogb10": {"architectures": {"Qwen4ExpForConditionalGeneration", "Qwen3_5MoeForConditionalGeneration", "Qwen3_5ForConditionalGeneration"},
                 "quants": {"exl3"}, "drafts": {None, "mtp"}, "max_nodes": 2},
    "llamacpp": {"architectures": {"llama", "qwen2", "qwen3", "qwen3moe", "LlamaForCausalLM", "Qwen2ForCausalLM", "Qwen3ForCausalLM", "Qwen3MoeForCausalLM"},
                 "quants": {"gguf"}, "drafts": {None}, "max_nodes": 1},
}}
for image in ("vllm/vllm-openai:v0.30.0", "dgx-kit/vllm:0.30-gb10", "dgx-kit/vllm:0.29-gb10", "dgx-kit/vllm:nightly-gb10"):
    MANIFEST[image] = {"vllm": {**MANIFEST[IMAGE]["vllm"],
        "architectures": {"LlamaForCausalLM", "MistralForCausalLM", "Qwen2ForCausalLM", "Qwen3ForCausalLM", "Qwen3MoeForCausalLM"},
        "drafts": {None, "dflash", "dflash2", "eagle3", "mtp", "draft_model"}}}
MANIFEST["dgx-kit/velogb10:0.8.1"] = {"velogb10": MANIFEST[IMAGE]["velogb10"]}

from copy import deepcopy
for previous_image in PREVIOUS_IMAGES:
    MANIFEST[previous_image] = deepcopy(MANIFEST[IMAGE])
MANIFEST[IMAGE]["trtllm"]["architectures"] = TRT_ARCHITECTURES | {"Qwen4MoeForConditionalGeneration"}
MANIFEST["dgx-kit/inference@sha256:d8e78a949678588929a95bd89a4bd86c70489589d2ec62a24099bf005d2c673d"] = {
    "velogb10": deepcopy(MANIFEST[IMAGE]["velogb10"]),
}


def evaluate(r: Recipe, image: str) -> dict:
    def result(status, reason, code):
        return {"status": status, "reason": reason, "reason_code": code,
                "manifest_version": VERSION, "image": image, "source": SOURCES.get(r.engine),
                "runtime_version": RUNTIME_VERSIONS.get(r.engine) if image in REVIEWED_IMAGES else None}

    quant = weight_quantization(r.config, r.quantization)
    if r.engine in {"vllm", "sglang", "trtllm"} and quant in {"exl2", "exl3", "mlx"}:
        return result("unsupported", f"{r.engine} cannot load {quant.upper()} checkpoint packing through this launch path.", "weight-format")
    if r.gguf_file and r.engine not in {"llamacpp", "tensorfold"}:
        return result("unsupported", "This recipe requires an engine with GGUF support.", "weight-format")
    archs = (r.config or {}).get("architectures") or []
    archs = [archs] if isinstance(archs, str) else archs
    if archs and all("ForSequenceClassification" in a or "ForTokenClassification" in a for a in archs):
        return result("unsupported", "This checkpoint is a classifier; use its classification service rather than a text-generation recipe.", "task")
    rule = MANIFEST.get(image, {}).get(r.engine)
    if rule is None:
        return result("unknown", "No reviewed launch manifest for this engine and image. Select the pinned universal image or review this custom runtime.", "image-manifest")
    if 1 + len((r.cluster or {}).get("workers") or []) > rule["max_nodes"]:
        return result("unsupported", "This engine adapter has no supported launch path for that node count.", "topology")
    quant = "gguf" if r.gguf_file else quant
    qconfig = (r.config or {}).get("quantization_config") or {}
    if r.engine == "trtllm" and isinstance(qconfig, dict) and qconfig.get("quant_method") == "compressed-tensors":
        return result("unknown", "This TensorRT-LLM launch path requires a compatible ModelOpt checkpoint; compressed-tensors packing is not reviewed.", "weight-format")
    if r.engine == "trtllm" and r.kv_cache_dtype not in ("auto", None):
        from dataclasses import replace
        from .engine_mtp import trt_kv_problem
        if issue := trt_kv_problem(replace(r, image=image)):
            return result("unknown", issue, "adapter-options")
    if quant not in rule["quants"]:
        return result("unknown", f"Weight quantization {quant or 'unknown'} is not covered by this runtime manifest.", "quantization")
    if not archs or not any(a in rule["architectures"] for a in archs):
        return result("unknown", f"Model architecture {', '.join(archs) or 'missing'} is not covered by this runtime manifest.", "architecture")
    if r.draft_method == "mtp" and r.engine in {"sglang", "trtllm"}:
        from dataclasses import replace
        from .engine_mtp import problem
        if issue := problem(replace(r, image=image)):
            return result("unknown", issue, "mtp-launch")
    if r.draft_method not in (None, "mtp") and not (r.draft_repo or r.draft_path):
        return result("unknown", "This draft method requires a configured draft checkpoint.", "draft-checkpoint")
    if r.draft_method not in rule["drafts"]:
        return result("unknown", "This draft method is not applied by this engine adapter or is not covered by the selected runtime.", "draft-method")
    if (r.draft_repo or r.draft_path) and not r.draft_method:
        return result("unknown", "Choose an explicit draft method for this draft model.", "draft-method")
    return result("supported", "Architecture, weights, draft and topology match this runtime manifest. Memory, dependencies and inference performance are checked separately.", "supported")
