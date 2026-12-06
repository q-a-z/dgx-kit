# TensorRT-LLM Qwen4-MoE alias layer

This adds Qwen4-MoE config, lazy-model registry and HF mapper aliases to the
reviewed universal runtime. It reuses Qwen4Exp and its native MTP implementation;
no weights are converted. The patch checks source hashes and preserves the
checkpoint's quantization, HC, RoPE and MTP metadata.

Build on each GX10 with the existing base already present:

```sh
docker tag dgx-kit/inference@sha256:2f24c29cdb01e0e8348cb9817ea0669fdf2063fa1352734d0ae575bef27927c8 dgx-kit/inference:trt-qwen4-alias-base-20261205
docker build --network=none --pull=false --provenance=false --build-arg SOURCE_DATE_EPOCH=1796428800 --output type=image,rewrite-timestamp=true,unpack=false -t dgx-kit/inference:trt-qwen4-alias-20261205 images/universal/trt-qwen4-alias
```

A local base tag avoids BuildKit attempting remote resolution of a local-only
repository digest. Timestamp rewriting plus unpack=false is required by this
Docker exporter for matching digests across hosts. Build inputs in the deployment
were packaged with fixed file modes, owners and timestamps; no dependencies were
resolved or installed.

Resulting image: `dgx-kit/inference@sha256:469f428c54bd2307705239d8856f5babfeaaa26f63bb432176a478817bada246`.
The deployment record is `docs/operations/trt-qwen4-alias-20261205/README.md`.

Packaging validation uses a copy of config.json, no model-weight mounts, zero
visible GPU devices, and checks that CUDA stays uninitialized. This does not
qualify GPU inference stability or speed. Keep the previous image while saved
recipes and running workloads still reference it.
