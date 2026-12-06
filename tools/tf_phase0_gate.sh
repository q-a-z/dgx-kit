#!/usr/bin/env bash
# Phase 0 admission gate for the TensorFold experiment. Read-only against the checkpoints:
# mounts the model folder :ro, never writes to it, never touches the dashboard or its recipes.
#
#   tools/tf_phase0_gate.sh [MODEL_PATH] [PORT]
#
# Prints one of: G0_PASS, G0_FAIL, G1_PASS, G1_FAIL, G2_PASS, G2_FAIL, with the engine's own
# words for every failure. Exit 0 only when G1 (serve without drafts) passed.
set -uo pipefail

model=${1:?usage: tf_phase0_gate.sh MODEL_PATH [PORT]}
port=${2:-8355}
image=${DGXKIT_IMAGE_TENSORFOLD:-ghcr.io/ashhart/tensorfold:v1.3.7}
name=tf-phase0

say() { printf '\n===== %s\n' "$*"; }
run() { docker run --rm --gpus all -v /home/q/models/vllm:/models:ro "$image" "$@" 2>&1; }

wait_up() { # wait_up <seconds>
  local n=$(( $1 )); local i=0
  while [ $i -lt $n ]; do
    if curl -sf -m 2 "http://127.0.0.1:$port/v1/models" >/dev/null 2>&1; then return 0; fi
    sleep 2; i=$(( i + 2 ))
  done
  return 1
}

dump_and_stop() {
  echo "--- last 40 log lines"
  docker logs --tail 40 "$name" 2>&1 | cut -c1-300
  docker rm -f "$name" >/dev/null 2>&1 || true
}

say "G0: does the engine read this checkpoint? ($model)"
g0=$(run info "/models/$(basename "$model")")
echo "$g0" | head -30
if echo "$g0" | grep -qiE "error|refus|unknown|no native family|unsupported"; then
  echo "G0_FAIL $model"
else
  echo "G0_PASS $model"
fi

say "G1: serve without drafts"
docker rm -f "$name" >/dev/null 2>&1 || true
docker run -d --name "$name" --gpus all --network host --ipc=host \
  --ulimit memlock=-1 \
  -v /home/q/models/vllm:/models:ro \
  "$image" serve "/models/$(basename "$model")" \
  --host 0.0.0.0 --port "$port" --name phase0 --no-drafts >/dev/null

if wait_up 420; then
  echo "G1_PASS $model"
  curl -s -m 10 "http://127.0.0.1:$port/v1/models" | head -c 400; echo
  # one short generation: proves the graph runs, not just that the port is open
  curl -s -m 180 "http://127.0.0.1:$port/v1/chat/completions" \
    -H 'content-type: application/json' \
    -d '{"model":"phase0","messages":[{"role":"user","content":"Reply with the single word: ok"}],"max_tokens":8,"temperature":0}' \
    | head -c 600; echo
  docker rm -f "$name" >/dev/null 2>&1 || true

  say "G2: does it admit our draft folder?"
  docker run -d --name "$name" --gpus all --network host --ipc=host \
    --ulimit memlock=-1 \
    -v /home/q/models/vllm:/models:ro \
    "$image" serve "/models/$(basename "$model")" \
    --drafter "/models/$(basename "$model")/draft" \
    --host 0.0.0.0 --port "$port" --name phase0 >/dev/null

  if wait_up 420; then
    echo "G2_PASS $model"
    docker rm -f "$name" >/dev/null 2>&1 || true
  else
    echo "G2_FAIL $model  (served fine without the drafter; the draft folder was refused)"
    dump_and_stop
  fi
  exit 0
else
  echo "G1_FAIL $model"
  dump_and_stop
  exit 1
fi
