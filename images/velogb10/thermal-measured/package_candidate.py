"""Package the same compiled Velo candidate on each GX10; do not activate it."""

import hashlib
import json
import os
import subprocess
from pathlib import Path

BASE = "dgx-kit/inference@sha256:469f428c54bd2307705239d8856f5babfeaaa26f63bb432176a478817bada246"
TAG = "dgx-kit/inference:thermal-measured-candidate-20261205"
work = Path(__file__).resolve().parent
receipt = json.loads((work / "verification.json").read_text())
binary = work / "gb10_inference"
assert hashlib.sha256(binary.read_bytes()).hexdigest() == receipt["binary_sha256"]
binary.chmod(0o755)
os.utime(binary, (1796428800, 1796428800))


def run(*args):
    return subprocess.check_output(args, text=True)


def containers():
    ids = run("docker", "ps", "-aq").split()
    if not ids:
        return {}
    return {
        c["Name"]: {
            "id": c["Id"],
            "image": c["Image"],
            "started": c["State"]["StartedAt"],
            "status": c["State"]["Status"],
            "restarts": c["RestartCount"],
        }
        for c in json.loads(run("docker", "inspect", *ids))
    }


before = containers()
base = json.loads(run("docker", "image", "inspect", BASE))[0]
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
assert image["RootFS"]["Layers"][:-1] == base["RootFS"]["Layers"]
for key in ("Env", "Entrypoint", "Cmd", "User", "WorkingDir"):
    assert image["Config"].get(key) == base["Config"].get(key), key
after = containers()
assert before == after, "a running container changed during packaging"
result = {
    **receipt,
    "candidate_image_id": image["Id"],
    "base_layers_unchanged": len(base["RootFS"]["Layers"]),
    "containers_unchanged": len(after),
    "model_containers_unchanged": {
        k: v
        for k, v in after.items()
        if k.startswith("/dgxkit-qwen38-flash-next-heretic-velo")
    },
    "activated": False,
}
(work / "packaging-verification.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2), flush=True)
