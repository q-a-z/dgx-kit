"""Build a thermal-only Velo candidate without invoking any inference entrypoint."""

import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import time
import urllib.request
from pathlib import Path

from patch_thermal import patch

COMMIT = "c7f7f5d58f5c9ce0bd76ed3e24a71521b1c8aaf7"
BASE = "dgx-kit/inference@sha256:469f428c54bd2307705239d8856f5babfeaaa26f63bb432176a478817bada246"
TAG = "dgx-kit/inference:thermal-measured-candidate-20261205"
work = Path(__file__).resolve().parent
os.environ["PATH"] = str(Path.home() / ".cargo/bin") + os.pathsep + os.environ["PATH"]


def run(*args, **kwargs):
    return subprocess.check_output(args, text=True, **kwargs)


def models():
    names = run("docker", "ps", "-a", "--format", "{{.Names}}").splitlines()
    names = [
        name
        for name in names
        if name.startswith("dgxkit-qwen38-flash-next-heretic-velo")
    ]
    if not names:
        return {}
    return {
        c["Name"]: {
            "id": c["Id"],
            "image": c["Image"],
            "started": c["State"]["StartedAt"],
            "status": c["State"]["Status"],
            "restarts": c["RestartCount"],
        }
        for c in json.loads(run("docker", "inspect", *names))
    }


def hashes(directory):
    return {
        str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in directory.rglob("*")
        if p.is_file()
    }


before = models()
(work / "models-before.json").write_text(json.dumps(before, indent=2))
archive = work / "source.tar.gz"
if not archive.exists():
    with (
        urllib.request.urlopen(
            f"https://codeload.github.com/sf-stav/veloGB10/tar.gz/{COMMIT}", timeout=120
        ) as r,
        archive.with_suffix(".partial").open("wb") as output,
    ):
        shutil.copyfileobj(r, output)
    archive.with_suffix(".partial").rename(archive)
source = work / ("veloGB10-" + COMMIT)
if not source.exists():
    with tarfile.open(archive) as tar:
        tar.extractall(work, filter="data")
ptx_before = hashes(source / "src/ptx")
assert ptx_before, "the pinned archive must contain its matching prebuilt PTX"
thermal = source / "src/thermal.rs"
thermal.write_text(patch(thermal.read_text()))

# The upstream no-nvcc path embeds the unchanged, checked-in PTX instead of recompiling CUDA.
cuda = work / "cuda-headers-and-libs"
cuda.mkdir(exist_ok=True)
for name in ("include", "lib64"):
    target = cuda / name
    if not target.exists():
        target.symlink_to(Path("/usr/local/cuda") / name, target_is_directory=True)
env = dict(
    os.environ,
    CUDA_HOME=str(cuda),
    CARGO_BUILD_JOBS="1",
    RUSTFLAGS="-L native=/usr/local/cuda/lib64 -L native=/usr/local/cuda/lib64/stubs",
    LD_LIBRARY_PATH="/usr/local/cuda/lib64",
)
print(
    "Compiling the host runtime with the pinned, unchanged PTX; no GPU workload",
    flush=True,
)
subprocess.run(
    ["cargo", "build", "--locked", "--release", "--bin", "gb10_inference", "-j", "1"],
    cwd=source,
    env=env,
    check=True,
)
assert hashes(source / "src/ptx") == ptx_before, "PTX changed during host-only build"
binary = source / "target/release/gb10_inference"
shutil.copy2(binary, work / "gb10_inference")
os.utime(work / "gb10_inference", (1796428800, 1796428800))
version = run(str(binary), "--version", cwd=source, env=env).strip()
assert "kernel build 61635f46ca659a1f" in version, (
    "kernel identity differs from installed runtime"
)
assert "source build 04af59cf03d85913" not in version, (
    "thermal change missing from source stamp"
)
print(version, flush=True)
subprocess.run(
    ["docker", "tag", BASE, "dgx-kit/inference:thermal-measured-base-20261205"],
    check=True,
)
subprocess.run(
    [
        "docker",
        "build",
        "--network=none",
        "--pull=false",
        "--provenance=false",
        "--output",
        "type=image,rewrite-timestamp=true,unpack=false",
        "--build-arg",
        "SOURCE_DATE_EPOCH=1796428800",
        "--build-arg",
        "BASE_IMAGE=dgx-kit/inference:thermal-measured-base-20261205",
        "-t",
        TAG,
        str(work),
    ],
    check=True,
)
image = json.loads(run("docker", "image", "inspect", TAG))[0]
after = models()
assert before == after, "running model container changed"
result = {
    "upstream_commit": COMMIT,
    "source_archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
    "thermal_sha256": hashlib.sha256(thermal.read_bytes()).hexdigest(),
    "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
    "version": version,
    "base": BASE,
    "candidate_tag": TAG,
    "candidate_image_id": image["Id"],
    "ptx_files_unchanged": len(ptx_before),
    "model_containers_unchanged": after,
    "inference_tested": False,
    "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
}
(work / "verification.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2), flush=True)
