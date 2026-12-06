ARG BASE_IMAGE=dgx-kit/inference:trt-qwen4-alias-base-20261205
FROM ${BASE_IMAGE}
ARG SOURCE_DATE_EPOCH=1796428800
USER 0:0
COPY --chmod=0644 patch_runtime.py source-sha256.json qwen4_alias_config.py /opt/engines/tensorrt/patches/qwen4-moe-alias/
RUN /opt/runtime/bin/python /opt/engines/tensorrt/patches/qwen4-moe-alias/patch_runtime.py /opt/engines/tensorrt/overlay/tensorrt_llm
LABEL org.dgxkit.runtime.trt-qwen4-alias="config-registry-and-weight-mapper" org.dgxkit.runtime.qualification="gpu-inference-unqualified"
USER 1000:1000
