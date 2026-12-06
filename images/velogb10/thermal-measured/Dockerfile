ARG BASE_IMAGE=dgx-kit/inference@sha256:469f428c54bd2307705239d8856f5babfeaaa26f63bb432176a478817bada246
FROM ${BASE_IMAGE}
ARG SOURCE_DATE_EPOCH=1796428800
USER 0:0
COPY --chmod=0755 gb10_inference /opt/velogb10/gb10_inference
LABEL org.dgxkit.runtime.velo-thermal="measured-median-no-lookahead" \
      org.dgxkit.runtime.velo-source="c7f7f5d58f5c9ce0bd76ed3e24a71521b1c8aaf7+thermal-measured" \
      org.dgxkit.runtime.qualification="gpu-inference-unqualified"
USER 1000:1000
