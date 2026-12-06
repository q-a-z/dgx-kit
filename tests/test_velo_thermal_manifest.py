from dgxkit.capabilities import evaluate
from dgxkit.recipes import Recipe
from dgxkit.shared_runtime import IMAGE, uses_shared_runtime

THERMAL_IMAGE = "dgx-kit/inference@sha256:d8e78a949678588929a95bd89a4bd86c70489589d2ec62a24099bf005d2c673d"


def test_thermal_candidate_accepts_the_existing_velo_mtp_tp2_launch():
    recipe = Recipe(
        "qwen38-flash-next-heretic-velo", "local/qwen", engine="velogb10",
        image=THERMAL_IMAGE, quantization="exl3", draft_method="mtp",
        num_speculative_tokens=7, config={"architectures": ["Qwen4ExpForConditionalGeneration"]},
        cluster={"workers": [{"host": "q@gx10-2", "ip": "192.168.100.11"}]},
    )
    assert uses_shared_runtime(THERMAL_IMAGE)
    assert evaluate(recipe, THERMAL_IMAGE)["status"] == "supported"


def test_thermal_review_does_not_change_default_or_review_other_engines():
    assert IMAGE != THERMAL_IMAGE
    recipe = Recipe("other", "local/other", engine="vllm", config={"architectures": ["Qwen3ForCausalLM"]})
    assert evaluate(recipe, THERMAL_IMAGE)["reason_code"] == "image-manifest"
