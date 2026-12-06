# Velo thermal control without lookahead

This optional build changes thermal control in VeloGB10 commit `c7f7f5d58f5c9ce0bd76ed3e24a71521b1c8aaf7` to use the hottest sensor reading after the existing three-sample median filter. It removes the additional forecast channel. Sampling frequency, soft/hard thresholds, pacing calculation and hold hysteresis are preserved.

`patch_thermal.py PATH_TO_SOURCE/src/thermal.rs` verifies the original module checksum before changing it. `check_thermal.py` compiles the actual thermal module with CPU-only option/logging stubs and runs its focused tests; it does not import CUDA or load a model. `--expect-original-failure` checks the regression against the unpatched module.

The build helpers target an ARM64 GB10 host with Rust, CUDA headers/libraries, the locked upstream dependencies and Docker. They download the pinned source archive and reuse its matching checked-in PTX through upstream's no-nvcc build path. `build_candidate.py` prepares a candidate on the existing locally distributed universal base; `.dockerignore` keeps source trees and caches out of the image context. `package_candidate.py` packages that compiled binary on another node. Fixed timestamps and the BuildKit timestamp-rewrite exporter produce matching image digests.

The helpers retain provenance and verification receipts beside the staged inputs. They do not change the default image, edit recipes or restart existing containers. The archive build reports an unknown Git working-tree identity; the exact upstream commit, source-archive checksum and new source build ID are recorded separately.

The prepared image reviewed by the Velo capability manifest is:

```
dgx-kit/inference@sha256:d8e78a949678588929a95bd89a4bd86c70489589d2ec62a24099bf005d2c673d
```

This image is locally distributed, not included in the controller release archive. Both TP ranks must use the same binary/source build. Image changes apply only on an explicit model restart. CPU and packaging checks do not qualify thermal overshoot, inference stability or speed under GPU load.
